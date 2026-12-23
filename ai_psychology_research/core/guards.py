"""Safety guards: secret hygiene, endpoint proxy routing, dual-currency circuit breaker, peak-window block."""

from __future__ import annotations

import fcntl
import json
import os
import stat
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import yaml

from .schemas import utc_now_iso

# Hard-coded safety caps (cannot be exceeded via config or CLI arguments)
HARD_MAX_GEMINI_DAILY_USD = 1.00
HARD_MAX_GEMINI_SERVER_USD = 5.00
HARD_MAX_HUNYUAN_MONTHLY_PTS = 12_000.0
HARD_MAX_CONCURRENCY = 2

CST = timezone(timedelta(hours=8))

# Production peak windows on Tokyo shared account (UTC+8, inclusive minute bounds)
TOKYO_PEAK_WINDOWS_CST: tuple[tuple[int, int, int, int], ...] = (
    (8, 0, 8, 15),
    (9, 0, 9, 10),
    (18, 0, 18, 35),
)

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_CONFIG = PACKAGE_ROOT / "config" / "models.yaml"
DEFAULT_PRICING_CONFIG = PACKAGE_ROOT / "config" / "pricing.yaml"
DEFAULT_REPO_ENV = PACKAGE_ROOT / ".env"
DEFAULT_CLOUDBASE_ENV = Path.home() / ".config" / "cloudbase-ai.env"
DEFAULT_LEDGER_DIR = PACKAGE_ROOT / "output" / "ledger"


class BudgetExceededError(RuntimeError):
    """Raised before calling an LLM when daily USD or monthly points cap would be exceeded."""


class PeakWindowBlockedError(RuntimeError):
    """Raised when an AMD/NVIDIA call is attempted inside a reserved Tokyo production window."""


class DisabledProviderError(RuntimeError):
    """Raised when attempting to invoke a disabled provider (e.g. overdue Volcengine Ark)."""


def parse_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        values[key] = val
    return values


def check_env_permissions(path: Path) -> str | None:
    if not path.exists():
        return None
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        return f"{path.name} permissions are {oct(mode)}, expected 0o600"
    return None


@dataclass(frozen=True, slots=True)
class ProviderEndpoint:
    name: str
    family: str
    enabled: bool
    base_url: str
    api_key: str
    proxy_url: str | None
    trust_env: bool
    billing_currency: str  # usd | points | none
    check_peak_window: bool
    shared_pool: str | None = None
    disabled_reason: str = ""
    env_permission_warning: str | None = None

    def redacted_summary(self) -> dict[str, Any]:
        """Return safe summary without ever exposing plaintext keys or host paths."""
        return {
            "provider": self.name,
            "family": self.family,
            "enabled": self.enabled,
            "base_url_configured": bool(self.base_url),
            "api_key_configured": bool(self.api_key),
            "api_key_length": len(self.api_key) if self.api_key else 0,
            "proxy_url": self.proxy_url,
            "trust_env": self.trust_env,
            "billing_currency": self.billing_currency,
            "check_peak_window": self.check_peak_window,
            "shared_pool": self.shared_pool,
            "disabled_reason": self.disabled_reason,
            "env_permission_warning": self.env_permission_warning,
        }


@dataclass(frozen=True, slots=True)
class ModelSpec:
    model_id: str
    provider: str
    family: str
    short_name: str
    tier: str = "standard"
    study01_matrix: bool = False
    judge_capable: bool = False
    max_tokens: int = 512
    estimated_completion_multiplier: float = 1.0


def load_yaml(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_provider_registry(
    models_config_path: Path | None = None,
    repo_env_path: Path | None = None,
    cloudbase_env_path: Path | None = None,
) -> tuple[dict[str, ProviderEndpoint], dict[str, ModelSpec], dict[str, list[str]]]:
    """Load providers, model specs, and cross-family judge map without leaking credentials."""
    cfg = load_yaml(models_config_path or DEFAULT_MODELS_CONFIG)
    repo_path = Path(repo_env_path) if repo_env_path else DEFAULT_REPO_ENV
    cb_path = Path(cloudbase_env_path) if cloudbase_env_path else DEFAULT_CLOUDBASE_ENV

    repo_env = parse_dotenv(repo_path)
    cb_env = parse_dotenv(cb_path)
    repo_warn = check_env_permissions(repo_path)
    cb_warn = check_env_permissions(cb_path)

    providers: dict[str, ProviderEndpoint] = {}
    for name, pcfg in (cfg.get("providers") or {}).items():
        source = pcfg.get("env_source", "repo")
        if source == "cloudbase_pool2":
            env_map = cb_env
            perm_warn = cb_warn
        else:
            env_map = repo_env
            perm_warn = repo_warn

        base_url_key = pcfg.get("base_url_env", "")
        api_key_key = pcfg.get("api_key_env", "")
        # When an explicit env file path is passed (e.g. tests or custom env), prefer file values over ambient shell env.
        prefer_file = (
            (source == "cloudbase_pool2" and cloudbase_env_path is not None)
            or (source != "cloudbase_pool2" and repo_env_path is not None)
        )
        if prefer_file:
            base_url = (
                env_map.get(base_url_key)
                or pcfg.get("default_base_url", "")
                or ""
            ).strip().rstrip("/")
            api_key = (env_map.get(api_key_key) or "").strip()
        else:
            # Strict source isolation: cloudbase pool2 reads ~/.config/cloudbase-ai.env (or explicit env), never repo .env
            base_url = (
                os.environ.get(base_url_key)
                or env_map.get(base_url_key)
                or pcfg.get("default_base_url", "")
                or ""
            ).strip().rstrip("/")
            api_key = (os.environ.get(api_key_key) or env_map.get(api_key_key) or "").strip()

        providers[name] = ProviderEndpoint(
            name=name,
            family=str(pcfg["family"]),
            enabled=bool(pcfg.get("enabled", True)),
            base_url=base_url,
            api_key=api_key,
            proxy_url=pcfg.get("proxy_url"),
            trust_env=bool(pcfg.get("trust_env", False)),
            billing_currency=str(pcfg.get("billing_currency", "none")),
            check_peak_window=bool(pcfg.get("check_peak_window", False)),
            shared_pool=pcfg.get("shared_pool"),
            disabled_reason=str(pcfg.get("disabled_reason", "")),
            env_permission_warning=perm_warn,
        )

    models: dict[str, ModelSpec] = {}
    for model_id, mcfg in (cfg.get("models") or {}).items():
        models[model_id] = ModelSpec(
            model_id=model_id,
            provider=str(mcfg["provider"]),
            family=str(mcfg["family"]),
            short_name=str(mcfg.get("short_name", model_id)),
            tier=str(mcfg.get("tier", "standard")),
            study01_matrix=bool(mcfg.get("study01_matrix", False)),
            judge_capable=bool(mcfg.get("judge_capable", False)),
            max_tokens=int(mcfg.get("max_tokens", 512)),
            estimated_completion_multiplier=float(mcfg.get("estimated_completion_multiplier", 1.0)),
        )

    judges_map = {
        str(fam): [str(m) for m in jlist]
        for fam, jlist in (cfg.get("cross_family_judges") or {}).items()
    }
    return providers, models, judges_map


def current_cst_now(now_fn: Callable[[], datetime] | None = None) -> datetime:
    dt = now_fn() if now_fn is not None else datetime.now(CST)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=CST)
    return dt.astimezone(CST)


class PeakWindowGuard:
    """Blocks or waits out Tokyo shared-account production windows (UTC+8)."""

    def __init__(
        self,
        windows: tuple[tuple[int, int, int, int], ...] = TOKYO_PEAK_WINDOWS_CST,
        now_fn: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.windows = windows
        self.now_fn = now_fn
        self.sleep_fn = sleep_fn

    def active_window(self, now_cst: datetime | None = None) -> tuple[int, int, int, int] | None:
        dt = now_cst if now_cst is not None else current_cst_now(self.now_fn)
        minute_of_day = dt.hour * 60 + dt.minute
        for h1, m1, h2, m2 in self.windows:
            if (h1 * 60 + m1) <= minute_of_day <= (h2 * 60 + m2):
                return (h1, m1, h2, m2)
        return None

    def check_or_wait(self, *, wait_offpeak: bool = False, provider_name: str = "") -> None:
        while True:
            dt = current_cst_now(self.now_fn)
            win = self.active_window(dt)
            if win is None:
                return
            h1, m1, h2, m2 = win
            window_label = f"{h1:02d}:{m1:02d}-{h2:02d}:{m2:02d} UTC+8"
            if not wait_offpeak:
                raise PeakWindowBlockedError(
                    f"Blocked {provider_name or 'shared-account'} call at "
                    f"{dt.strftime('%H:%M:%S')} UTC+8 inside reserved Tokyo peak window {window_label}"
                )
            end_dt = dt.replace(hour=h2, minute=m2, second=59, microsecond=0) + timedelta(seconds=2)
            wait_sec = max(1.0, (end_dt - dt).total_seconds())
            self.sleep_fn(wait_sec)


class CostGuard:
    """Atomic fcntl-locked dual-currency budget guard: Gemini <= $1/day, Hunyuan Pool 2 <= 12,000 pts/month."""

    def __init__(
        self,
        ledger_dir: Path | None = None,
        pricing_path: Path | None = None,
        max_gemini_daily_usd: float = HARD_MAX_GEMINI_DAILY_USD,
        max_hunyuan_monthly_pts: float = HARD_MAX_HUNYUAN_MONTHLY_PTS,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.ledger_dir = Path(ledger_dir or DEFAULT_LEDGER_DIR)
        self.ledger_path = self.ledger_dir / "usage_ledger.jsonl"
        self.lock_path = self.ledger_dir / ".ledger.lock"
        self.pricing = load_yaml(pricing_path or DEFAULT_PRICING_CONFIG)
        # Never allow caller or YAML to raise above hard-coded safety caps
        self.max_gemini_daily_usd = min(float(max_gemini_daily_usd), HARD_MAX_GEMINI_DAILY_USD)
        self.max_hunyuan_monthly_pts = min(float(max_hunyuan_monthly_pts), HARD_MAX_HUNYUAN_MONTHLY_PTS)
        self.now_fn = now_fn

    def _usd_rates(self, model_id: str) -> tuple[float, float]:
        section = self.pricing.get("usd_per_1m_tokens") or {}
        models = section.get("models") or {}
        fallback = section.get("default_fallback") or {"input": 1.50, "output": 6.00}
        entry = models.get(model_id) or models.get(model_id.split("/")[-1]) or fallback
        return float(entry["input"]), float(entry["output"])

    def _points_rates(self, model_id: str) -> tuple[float, float]:
        section = self.pricing.get("points_per_1m_tokens") or {}
        models = section.get("models") or {}
        fallback = section.get("default_fallback") or {"input": 3000.0, "output": 9000.0}
        entry = models.get(model_id) or models.get(model_id.split("/")[-1]) or fallback
        return float(entry["input"]), float(entry["output"])

    def estimate_usd(self, model_id: str, prompt_tokens: int, completion_tokens: int) -> float:
        in_rate, out_rate = self._usd_rates(model_id)
        return round((prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0, 6)

    def estimate_points(self, model_id: str, prompt_tokens: int, completion_tokens: int) -> float:
        in_rate, out_rate = self._points_rates(model_id)
        return round((prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0, 4)

    def _iter_entries(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows

    def get_gemini_daily_spend_usd(self, cst_date: str | None = None) -> float:
        day = cst_date or current_cst_now(self.now_fn).strftime("%Y-%m-%d")
        total = sum(
            float(r.get("cost_usd", 0.0))
            for r in self._iter_entries()
            if r.get("cst_date") == day and r.get("billing_currency") == "usd"
        )
        return round(total, 6)

    def get_hunyuan_monthly_points(self, cst_month: str | None = None) -> float:
        month = cst_month or current_cst_now(self.now_fn).strftime("%Y-%m")
        total = sum(
            float(r.get("cost_points", 0.0))
            for r in self._iter_entries()
            if r.get("cst_month") == month and r.get("billing_currency") == "points"
        )
        return round(total, 4)

    def check_pre_flight(
        self,
        *,
        billing_currency: str,
        model_id: str,
        estimated_prompt_tokens: int = 800,
        estimated_completion_tokens: int = 400,
    ) -> dict[str, Any]:
        dt = current_cst_now(self.now_fn)
        if billing_currency == "usd":
            day = dt.strftime("%Y-%m-%d")
            spent = self.get_gemini_daily_spend_usd(day)
            est = self.estimate_usd(model_id, estimated_prompt_tokens, estimated_completion_tokens)
            if spent >= self.max_gemini_daily_usd or (spent + est) > self.max_gemini_daily_usd:
                raise BudgetExceededError(
                    f"Gemini daily USD circuit breaker tripped ({day} UTC+8): "
                    f"spent=${spent:.4f} + est=${est:.4f} > cap=${self.max_gemini_daily_usd:.2f}"
                )
            return {
                "currency": "usd",
                "period": day,
                "spent": spent,
                "estimated": est,
                "remaining": round(self.max_gemini_daily_usd - spent, 6),
            }

        if billing_currency == "points":
            month = dt.strftime("%Y-%m")
            spent = self.get_hunyuan_monthly_points(month)
            est = self.estimate_points(model_id, estimated_prompt_tokens, estimated_completion_tokens)
            if spent >= self.max_hunyuan_monthly_pts or (spent + est) > self.max_hunyuan_monthly_pts:
                raise BudgetExceededError(
                    f"Hunyuan Pool 2 monthly points circuit breaker tripped ({month} UTC+8): "
                    f"spent={spent:.2f} + est={est:.2f} > cap={self.max_hunyuan_monthly_pts:.0f} pts"
                )
            return {
                "currency": "points",
                "period": month,
                "spent": spent,
                "estimated": est,
                "remaining": round(self.max_hunyuan_monthly_pts - spent, 4),
            }

        return {"currency": "none", "period": dt.strftime("%Y-%m-%d"), "spent": 0.0, "estimated": 0.0}

    def record_usage(
        self,
        *,
        run_id: str,
        record_key: str,
        provider: str,
        family: str,
        model_id: str,
        billing_currency: str,
        prompt_tokens: int,
        completion_tokens: int,
        reasoning_tokens: int = 0,
    ) -> tuple[float, float]:
        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        dt = current_cst_now(self.now_fn)
        billable_completion = max(int(completion_tokens), int(reasoning_tokens))
        cost_usd = (
            self.estimate_usd(model_id, int(prompt_tokens), billable_completion)
            if billing_currency == "usd"
            else 0.0
        )
        cost_points = (
            self.estimate_points(model_id, int(prompt_tokens), billable_completion)
            if billing_currency == "points"
            else 0.0
        )
        entry = {
            "recorded_at_utc": utc_now_iso(),
            "cst_date": dt.strftime("%Y-%m-%d"),
            "cst_month": dt.strftime("%Y-%m"),
            "run_id": run_id,
            "record_key": record_key,
            "provider": provider,
            "family": family,
            "model_id": model_id,
            "billing_currency": billing_currency,
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "reasoning_tokens": int(reasoning_tokens),
            "cost_usd": cost_usd,
            "cost_points": cost_points,
        }
        with self.lock_path.open("a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                with self.ledger_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")
                    fh.flush()
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        return cost_usd, cost_points


class ConcurrencyGuard:
    """Per-pool concurrency limiter hard-capped at HARD_MAX_CONCURRENCY (<= 2)."""

    def __init__(self, max_concurrency: int = HARD_MAX_CONCURRENCY) -> None:
        self.limit = max(1, min(int(max_concurrency), HARD_MAX_CONCURRENCY))
        self._semaphores: dict[str, threading.BoundedSemaphore] = {}
        self._lock = threading.Lock()

    def semaphore(self, pool_name: str = "default") -> threading.BoundedSemaphore:
        with self._lock:
            if pool_name not in self._semaphores:
                self._semaphores[pool_name] = threading.BoundedSemaphore(self.limit)
            return self._semaphores[pool_name]
