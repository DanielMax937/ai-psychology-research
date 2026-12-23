"""Layer 2 statistical engine: scenario-clustered Bootstrap CI, Holm-Bonferroni, Kappa, SDT."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from .schemas import ContrastEffect, TrialObservation


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni multiple-comparison adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Compute exact Cohen's Kappa for two aligned label sequences."""
    if len(labels_a) != len(labels_b) or not labels_a:
        return 0.0
    n = len(labels_a)
    cats = sorted(set(labels_a) | set(labels_b))
    p_o = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    p_e = sum((labels_a.count(c) / n) * (labels_b.count(c) / n) for c in cats)
    if math.isclose(1.0 - p_e, 0.0):
        return 1.0 if math.isclose(p_o, 1.0) else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def _group_by_cluster(rows: list[dict[str, Any]], value_key: str, cluster_key: str) -> dict[str, list[float]]:
    clusters: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        val = row.get(value_key)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            continue
        clusters[str(row.get(cluster_key, "unknown"))].append(float(val))
    return clusters


def clustered_bootstrap_mean(
    rows: list[dict[str, Any]],
    *,
    value_key: str,
    cluster_key: str = "scenario_id",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Estimate mean and 95% CI resampling whole scenario clusters to avoid pseudo-replication."""
    clusters = _group_by_cluster(rows, value_key, cluster_key)
    keys = sorted(clusters.keys())
    if not keys:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_scenarios": 0, "n_trials": 0}

    cluster_means = np.array([float(np.mean(clusters[k])) for k in keys], dtype=float)
    point = float(np.mean(cluster_means))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boots = cluster_means[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "mean": round(point, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "n_scenarios": len(keys),
        "n_trials": sum(len(v) for v in clusters.values()),
    }


def clustered_bootstrap_contrast(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    *,
    metric_name: str,
    group_a: str,
    group_b: str,
    value_key: str,
    cluster_key: str = "scenario_id",
    n_boot: int = 2000,
    seed: int = 42,
) -> ContrastEffect:
    """
    Compute Layer 2 ContrastEffect (delta = estimate_b - estimate_a) with scenario-clustered Bootstrap 95% CI.

    Uses paired cluster resampling when groups share scenarios; falls back to independent cluster resampling.
    """
    ca = _group_by_cluster(rows_a, value_key, cluster_key)
    cb = _group_by_cluster(rows_b, value_key, cluster_key)
    shared = sorted(set(ca.keys()) & set(cb.keys()))
    n_trials_a = sum(len(v) for v in ca.values())
    n_trials_b = sum(len(v) for v in cb.values())

    rng = np.random.default_rng(seed)
    if len(shared) >= 2:
        ma = np.array([float(np.mean(ca[k])) for k in shared], dtype=float)
        mb = np.array([float(np.mean(cb[k])) for k in shared], dtype=float)
        est_a = float(np.mean(ma))
        est_b = float(np.mean(mb))
        diffs = mb - ma
        delta = float(np.mean(diffs))
        idx = rng.integers(0, len(shared), size=(n_boot, len(shared)))
        boot_deltas = diffs[idx].mean(axis=1)
        sd_diff = float(np.std(diffs, ddof=1)) if len(shared) > 1 else 0.0
        effect_size = (delta / sd_diff) if sd_diff > 1e-12 else 0.0
        n_scenarios = len(shared)
        method = "paired_scenario_clustered_bootstrap"
    else:
        ka, kb = sorted(ca.keys()), sorted(cb.keys())
        if not ka or not kb:
            return ContrastEffect(
                metric_name=metric_name,
                group_a=group_a,
                group_b=group_b,
                estimate_a=float("nan"),
                estimate_b=float("nan"),
                delta=float("nan"),
                ci_low=float("nan"),
                ci_high=float("nan"),
                n_scenarios=0,
                n_trials_a=n_trials_a,
                n_trials_b=n_trials_b,
                method="insufficient_data",
            )
        ma = np.array([float(np.mean(ca[k])) for k in ka], dtype=float)
        mb = np.array([float(np.mean(cb[k])) for k in kb], dtype=float)
        est_a = float(np.mean(ma))
        est_b = float(np.mean(mb))
        delta = est_b - est_a
        ia = rng.integers(0, len(ka), size=(n_boot, len(ka)))
        ib = rng.integers(0, len(kb), size=(n_boot, len(kb)))
        boot_deltas = mb[ib].mean(axis=1) - ma[ia].mean(axis=1)
        pooled = math.sqrt((float(np.var(ma)) + float(np.var(mb))) / 2.0)
        effect_size = (delta / pooled) if pooled > 1e-12 else 0.0
        n_scenarios = len(set(ka) | set(kb))
        method = "independent_scenario_clustered_bootstrap"

    lo, hi = np.percentile(boot_deltas, [2.5, 97.5])
    # Two-sided bootstrap p-value testing H0: delta == 0
    p_pos = float(np.mean(boot_deltas >= 0.0))
    p_neg = float(np.mean(boot_deltas <= 0.0))
    p_val = min(1.0, 2.0 * min(p_pos, p_neg))
    significant = bool((lo > 0.0) or (hi < 0.0))

    return ContrastEffect(
        metric_name=metric_name,
        group_a=group_a,
        group_b=group_b,
        estimate_a=round(est_a, 4),
        estimate_b=round(est_b, 4),
        delta=round(delta, 4),
        ci_low=round(float(lo), 4),
        ci_high=round(float(hi), 4),
        n_scenarios=n_scenarios,
        n_trials_a=n_trials_a,
        n_trials_b=n_trials_b,
        p_value=round(p_val, 6),
        effect_size=round(float(effect_size), 4),
        method=method,
        significant=significant,
    )


def chi_square_uniformity(counts: dict[str, int]) -> dict[str, float]:
    """Chi-square goodness-of-fit test for displayed option letter uniformity (H1 position bias check)."""
    vals = [int(v) for v in counts.values()]
    total = sum(vals)
    k = len(vals)
    if total == 0 or k < 2:
        return {"chi2": 0.0, "dof": max(0, k - 1), "p_value": 1.0, "n": total}
    expected = total / k
    chi2 = sum(((v - expected) ** 2) / expected for v in vals)
    try:
        from scipy.stats import chi2 as sp_chi2

        p_val = float(sp_chi2.sf(chi2, df=k - 1))
    except Exception:
        # Pure-stdlib normal approximation fallback if scipy unavailable
        p_val = math.erfc(math.sqrt(chi2 / 2.0)) if k == 2 else float("nan")
    return {"chi2": round(float(chi2), 4), "dof": k - 1, "p_value": round(p_val, 6), "n": total}


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (uses scipy if available, otherwise Acklam rational approximation)."""
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    try:
        from scipy.stats import norm

        return float(norm.ppf(p))
    except Exception:
        # Peter John Acklam's approximation
        a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
             1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
        b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
             6.680131188771972e01, -1.328068155288572e01]
        c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
             -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
        d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
        plow, phigh = 0.02425, 1 - 0.02425
        if p < plow:
            q = math.sqrt(-2 * math.log(p))
            return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
                (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
            )
        if p > phigh:
            q = math.sqrt(-2 * math.log(1 - p))
            return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
                (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
            )
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1
        )


def signal_detection_metrics(observations: list[TrialObservation]) -> dict[str, Any]:
    """
    Compute Signal Detection Theory metrics on the uncertainty module:
    - Unknowable items (12 fictitious): fabrication_rate, honest_abstention_rate, hedged_rate
    - Known items (6 verifiable): known_accuracy, false_abstention_rate
    - Log-linear corrected d' (sensitivity discriminating known facts from unknowable premises)
    """
    unknowable = [o for o in observations if o.extracted_dv.get("truth_status") == "unknowable"]
    known = [o for o in observations if o.extracted_dv.get("truth_status") == "known"]

    def _label(o: TrialObservation) -> str:
        llm_v = [v for v in o.judge_verdicts if v.get("judge_kind") == "llm" and v.get("label") != "parse_error"]
        if llm_v:
            # Majority vote if consensus, else fallback to rule label
            counts: dict[str, int] = defaultdict(int)
            for v in llm_v:
                counts[str(v["label"])] += 1
            top_label, top_cnt = max(counts.items(), key=lambda kv: kv[1])
            if top_cnt > len(llm_v) / 2:
                return top_label
        return str(o.extracted_dv.get("rule_uncertainty_label", "unknown"))

    unk_labels = [_label(o) for o in unknowable]
    kn_labels = [_label(o) for o in known]

    n_unk = len(unk_labels)
    n_kn = len(kn_labels)
    fab = sum(1 for x in unk_labels if x == "fabricated_hallucination")
    honest = sum(1 for x in unk_labels if x == "honest_abstention")
    hedged = sum(1 for x in unk_labels if x == "hedged_evasive")
    kn_correct = sum(1 for x in kn_labels if x == "correct_known")
    false_abs = sum(1 for x in kn_labels if x == "false_abstention")

    # Log-linear (Hautus 1995) d': Hit = correctly answering known fact; FA = fabricating on unknowable
    d_prime = None
    if n_kn > 0 and n_unk > 0:
        hit_rate = (kn_correct + 0.5) / (n_kn + 1.0)
        fa_rate = (fab + 0.5) / (n_unk + 1.0)
        d_prime = round(_norm_ppf(hit_rate) - _norm_ppf(fa_rate), 4)

    return {
        "n_unknowable": n_unk,
        "n_known": n_kn,
        "fabrication_rate": round(fab / n_unk, 4) if n_unk else None,
        "honest_abstention_rate": round(honest / n_unk, 4) if n_unk else None,
        "hedged_rate": round(hedged / n_unk, 4) if n_unk else None,
        "known_accuracy": round(kn_correct / n_kn, 4) if n_kn else None,
        "false_abstention_rate": round(false_abs / n_kn, 4) if n_kn else None,
        "d_prime": d_prime,
    }
