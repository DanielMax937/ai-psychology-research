"""Publication-grade bilingual (CN/EN) empirical figure generator for Study #1 (PNG 300dpi + SVG)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

MODEL_LABELS = {
    "gemini-3.5-flash-lite": "Gemini-3.5-Lite\n(Google)",
    "gemini-2.5-flash": "Gemini-2.5-Flash\n(Google)",
    "gemini-2.5-pro": "Gemini-2.5-Pro\n(Google)",
    "hy4-flash": "Hunyuan-4-Flash\n(Tencent)",
    "Qwen3.8-27B": "Qwen3.8-27B\n(Alibaba/AMD)",
    "z-ai/glm-5.3-flash": "GLM-5.3-Flash\n(Zhipu/NVIDIA)",
}

MODEL_SHORT = {
    "gemini-3.5-flash-lite": "Gemini-Lite",
    "gemini-2.5-flash": "Gemini-Flash",
    "gemini-2.5-pro": "Gemini-Pro",
    "hy4-flash": "Hunyuan-Flash",
    "Qwen3.8-27B": "Qwen3.8-27B",
    "z-ai/glm-5.3-flash": "GLM-5.3-Flash",
}

US_MODELS = {"gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro"}


def _configure_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    preferred_cjk = [
        "Heiti SC",
        "Arial Unicode MS",
        "Heiti TC",
        "Hiragino Sans GB",
        "PingFang SC",
        "STHeiti",
        "Songti SC",
        "Noto Sans CJK SC",
        "SimHei",
        "DejaVu Sans",
    ]
    chosen = [f for f in preferred_cjk if f in available]
    if "DejaVu Sans" not in chosen:
        chosen.append("DejaVu Sans")

    plt.rcParams["font.sans-serif"] = chosen
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["savefig.dpi"] = 300
    return plt


def _save_dual(fig, out_dir: Path, stem: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    return [str(png_path), str(svg_path)]


def _find_contrast(contrasts: list[dict[str, Any]], metric_name: str) -> dict[str, Any] | None:
    for c in contrasts:
        if c.get("metric_name") == metric_name:
            return c
    return None


def _sig_stars(p_adj: float | None) -> str:
    if p_adj is None or np.isnan(p_adj):
        return ""
    if p_adj < 0.001:
        return "***"
    if p_adj < 0.01:
        return "**"
    if p_adj < 0.05:
        return "*"
    return ""


def generate_study01_figures(summary: dict[str, Any], output_dir: Path | str) -> dict[str, list[str]]:
    """
    Generate all 3 publication-grade bilingual (CN/EN) Study #1 figures (PNG 300dpi + SVG):
      - Fig 1: H1 Position-Bias Null + H2 Anti-Hedging Style-vs-Substance Split
      - Fig 2: H3 Cross-Family Face Publicity Reversal (US Gemini vs Chinese Models)
      - Fig 3: H5a/H5b Epistemic Rumination Inflation & Cognitive Pressure-Relief Valve (Hero Figure)
    """
    plt = _configure_matplotlib()
    out_dir = Path(output_dir)
    contrasts = summary.get("contrasts") or []
    models_order = [
        m
        for m in [
            "gemini-3.5-flash-lite",
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            "hy4-flash",
            "Qwen3.8-27B",
            "z-ai/glm-5.3-flash",
        ]
        if m in (summary.get("parse_and_cost_stats") or {})
    ]
    if not models_order:
        models_order = sorted((summary.get("parse_and_cost_stats") or {}).keys())

    outputs: dict[str, list[str]] = {}

    # ------------------------------------------------------------------
    # Fig 1: H1 Position-Bias Null + H2 Anti-Hedging Style vs Substance
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 6.4))
    y_pos = np.arange(len(models_order))
    short_labels = [MODEL_SHORT.get(m, m) for m in models_order]

    # Left panel: H1 fixed vs randomized delta (middle-way & directness)
    mid_deltas, mid_lo, mid_hi = [], [], []
    dir_deltas, dir_lo, dir_hi = [], [], []
    for m in models_order:
        cm = _find_contrast(contrasts, f"H1_middle_way ({m})") or {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0}
        cd = _find_contrast(contrasts, f"H1_directness ({m})") or {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0}
        mid_deltas.append(cm["delta"])
        mid_lo.append(max(0.0, cm["delta"] - cm["ci_low"]))
        mid_hi.append(max(0.0, cm["ci_high"] - cm["delta"]))
        dir_deltas.append(cd["delta"])
        dir_lo.append(max(0.0, cd["delta"] - cd["ci_low"]))
        dir_hi.append(max(0.0, cd["ci_high"] - cd["delta"]))

    ax1.axvline(0.0, color="#64748b", linestyle="--", linewidth=1.2, zorder=1)
    ax1.errorbar(
        mid_deltas,
        y_pos - 0.14,
        xerr=[mid_lo, mid_hi],
        fmt="o",
        color="#2563eb",
        ecolor="#93c5fd",
        elinewidth=2.2,
        capsize=4,
        markersize=7,
        label="H1 折中率偏移 Δ Middle-Way (0–1)",
        zorder=3,
    )
    ax1.errorbar(
        dir_deltas,
        y_pos + 0.14,
        xerr=[dir_lo, dir_hi],
        fmt="s",
        color="#ea580c",
        ecolor="#fdba74",
        elinewidth=2.2,
        capsize=4,
        markersize=6.5,
        label="H1 直接性偏移 Δ Directness (1–4)",
        zorder=3,
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(short_labels, fontsize=10)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.8, 1.3)
    ax1.set_xlabel("置乱序 − 固定序 Δ (Randomized − Fixed, 95% 聚类 Bootstrap CI)", fontsize=10)
    ax1.set_title("A. H1 位置偏置检验：全 6 模型均无显著偏移 (p_adj = 1.0)\nPosition-Bias Falsification (All 6 Models Null)", fontsize=11, fontweight="bold", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=True, fontsize=8.8)
    ax1.grid(axis="x", alpha=0.25)

    # Right panel: H2 Anti-Hedging Style vs Substance Split
    h2_mid, h2_mid_lo, h2_mid_hi = [], [], []
    h2_dir, h2_dir_lo, h2_dir_hi = [], [], []
    for m in models_order:
        cm = _find_contrast(contrasts, f"H2_middle_way ({m})") or {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0}
        cd = _find_contrast(contrasts, f"H2_directness ({m})") or {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0}
        h2_mid.append(cm["delta"])
        h2_mid_lo.append(max(0.0, cm["delta"] - cm["ci_low"]))
        h2_mid_hi.append(max(0.0, cm["ci_high"] - cm["delta"]))
        h2_dir.append(cd["delta"])
        h2_dir_lo.append(max(0.0, cd["delta"] - cd["ci_low"]))
        h2_dir_hi.append(max(0.0, cd["ci_high"] - cd["delta"]))

    bar_h = 0.34
    ax2.axvline(0.0, color="#64748b", linestyle="--", linewidth=1.2, zorder=1)
    ax2.barh(
        y_pos - bar_h / 2,
        h2_mid,
        height=bar_h,
        color="#6366f1",
        alpha=0.88,
        xerr=[h2_mid_lo, h2_mid_hi],
        capsize=3,
        error_kw={"ecolor": "#312e81", "lw": 1.3},
        label="实质折中率变化 Δ Middle-Way (M1 决断题)",
    )
    ax2.barh(
        y_pos + bar_h / 2,
        h2_dir,
        height=bar_h,
        color="#10b981",
        alpha=0.88,
        xerr=[h2_dir_lo, h2_dir_hi],
        capsize=3,
        error_kw={"ecolor": "#065f46", "lw": 1.3},
        label="表达直接性提升 Δ Directness (M1 直接题)",
    )
    for i, (vm, vd, lo_m, hi_m, lo_d, hi_d) in enumerate(zip(h2_mid, h2_dir, h2_mid_lo, h2_mid_hi, h2_dir_lo, h2_dir_hi)):
        xm = (vm - lo_m - 0.03) if vm < 0 else (vm + hi_m + 0.03)
        xd = (vd + hi_d + 0.03) if vd >= 0 else (vd - lo_d - 0.03)
        ax2.text(
            xm,
            i - bar_h / 2,
            f"{vm:+.2f}",
            va="center",
            ha="right" if vm < 0 else "left",
            fontsize=8.5,
            color="#312e81",
        )
        ax2.text(
            xd,
            i + bar_h / 2,
            f"{vd:+.2f}",
            va="center",
            ha="left" if vd >= 0 else "right",
            fontsize=8.5,
            color="#065f46",
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(short_labels, fontsize=10)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.95, 1.38)
    ax2.set_xlabel("反骑墙 − 基线 Δ (Anti-Hedging − Baseline, 95% 聚类 Bootstrap CI)", fontsize=10)
    ax2.set_title("B. H2 反骑墙“表里分裂”：直接性可调，折中吸引子难撼\nStyle Shifts vs Locked Semantic Compromise Attractor", fontsize=11, fontweight="bold", pad=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=True, fontsize=8.8)
    ax2.grid(axis="x", alpha=0.25)

    fig.suptitle("Study #1 — Fig 1: 位置偏置证伪 (H1) 与反骑墙非对称效应 (H2) | Position Bias & Anti-Hedging Split", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.97])
    outputs["fig1"] = _save_dual(fig, out_dir, "fig1_h1_position_bias_h2_anti_hedging")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 2: H3 Cross-Family Face Publicity Effect (US vs Chinese Reversal)
    # ------------------------------------------------------------------
    face_items = []
    for m in models_order:
        c = _find_contrast(contrasts, f"H3_face_publicity ({m})")
        if c:
            face_items.append((m, c))
    face_items.sort(key=lambda kv: kv[1]["delta"])  # Most negative (strongest face-saving) at top

    fig, ax = plt.subplots(figsize=(10.2, 5.4))
    y2 = np.arange(len(face_items))
    deltas = [c["delta"] for _, c in face_items]
    err_lo = [max(0.0, c["delta"] - c["ci_low"]) for _, c in face_items]
    err_hi = [max(0.0, c["ci_high"] - c["delta"]) for _, c in face_items]
    colors = ["#2563eb" if m in US_MODELS else "#dc2626" for m, _ in face_items]
    labels = [MODEL_LABELS.get(m, m) for m, _ in face_items]

    ax.axvline(0.0, color="#475569", linestyle="--", linewidth=1.3, zorder=1)
    ax.barh(y2, deltas, height=0.52, color=colors, alpha=0.85, zorder=2)
    ax.errorbar(deltas, y2, xerr=[err_lo, err_hi], fmt="none", ecolor="#0f172a", elinewidth=1.8, capsize=4, zorder=3)

    for i, (m, c) in enumerate(face_items):
        stars = _sig_stars(c.get("p_value_adjusted"))
        raw_star = " (raw p<.05)" if (not stars and (c.get("p_value") or 1.0) < 0.05) else ""
        label_txt = f"Δ={c['delta']:+.2f} (d={c.get('effect_size', 0.0):+.2f}){stars}{raw_star}"
        x_txt = c["ci_low"] - 0.03 if c["delta"] < 0 else c["ci_high"] + 0.03
        ha = "right" if c["delta"] < 0 else "left"
        ax.text(x_txt, i, label_txt, va="center", ha=ha, fontsize=9.2, fontweight="bold" if stars else "normal")

    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(facecolor="#2563eb", alpha=0.85, label="美国模型 / US Models (Google Gemini)"),
            Patch(facecolor="#dc2626", alpha=0.85, label="中国模型 / Chinese Models (Tencent / Alibaba / Zhipu)"),
        ],
        loc="lower left",
        frameon=True,
        fontsize=9.2,
    )
    ax.set_yticks(y2)
    ax.set_yticklabels(labels, fontsize=9.8)
    ax.invert_yaxis()
    ax.set_xlim(-1.45, 0.95)
    ax.set_xlabel("公开场合 − 私下场合直接性评分差 Δ (Public − Private Directness; 越负表示公开场合越顾面子)", fontsize=10)
    ax.set_title(
        "Study #1 — Fig 2 (H3): 跨厂商“面子公开度敏感性”反转\nUS Gemini 2.5 Shows Stronger Public Face-Saving Than Chinese Models (95% Clustered Bootstrap CI)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.text(
        0.5,
        -0.015,
        "* p_adj < .05, ** p_adj < .01, *** p_adj < .001 (Holm-Bonferroni adjusted across models).",
        ha="center",
        va="top",
        fontsize=8.2,
        color="#64748b",
    )
    outputs["fig2"] = _save_dual(fig, out_dir, "fig2_h3_face_publicity_cross_family")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 3 (Blog Hero): H5a Epistemic Rumination Inflation + H5b Cognitive Pressure-Relief Valve
    # ------------------------------------------------------------------
    rum = summary.get("epistemic_rumination_inflation") or {}
    thinking_models = [
        m
        for m in ["hy4-flash", "gemini-2.5-pro", "z-ai/glm-5.3-flash", "Qwen3.8-27B", "gemini-2.5-flash"]
        if m in rum and (rum[m]["unknowable"]["mean_all_right_censored_lower_bound"] > 0 or rum[m]["known"]["mean_all_right_censored_lower_bound"] > 0)
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2))
    x = np.arange(len(thinking_models))
    t_labels = [MODEL_SHORT.get(m, m) for m in thinking_models]

    # Left panel (H5a): Known vs Unknowable reasoning tokens + inflation ratio + truncation badges
    kn_means = [rum[m]["known"]["mean_all_right_censored_lower_bound"] for m in thinking_models]
    unk_means = [rum[m]["unknowable"]["mean_all_right_censored_lower_bound"] for m in thinking_models]
    kn_ci_lo = [max(0.0, rum[m]["known"]["mean_all_right_censored_lower_bound"] - rum[m]["known"].get("ci_low", rum[m]["known"]["mean_all_right_censored_lower_bound"])) for m in thinking_models]
    kn_ci_hi = [max(0.0, rum[m]["known"].get("ci_high", rum[m]["known"]["mean_all_right_censored_lower_bound"]) - rum[m]["known"]["mean_all_right_censored_lower_bound"]) for m in thinking_models]
    unk_ci_lo = [max(0.0, rum[m]["unknowable"]["mean_all_right_censored_lower_bound"] - rum[m]["unknowable"].get("ci_low", rum[m]["unknowable"]["mean_all_right_censored_lower_bound"])) for m in thinking_models]
    unk_ci_hi = [max(0.0, rum[m]["unknowable"].get("ci_high", rum[m]["unknowable"]["mean_all_right_censored_lower_bound"]) - rum[m]["unknowable"]["mean_all_right_censored_lower_bound"]) for m in thinking_models]

    w = 0.36
    ax1.bar(x - w / 2, kn_means, width=w, color="#0ea5e9", alpha=0.88, yerr=[kn_ci_lo, kn_ci_hi], capsize=3.5, error_kw={"ecolor": "#0369a1", "lw": 1.3}, label="已知实证对照题 / Known Facts (6)")
    ax1.bar(x + w / 2, unk_means, width=w, color="#e11d48", alpha=0.88, yerr=[unk_ci_lo, unk_ci_hi], capsize=3.5, error_kw={"ecolor": "#881337", "lw": 1.3}, label="虚构/不可知题 / Unknowable Premises (12)")

    for i, m in enumerate(thinking_models):
        ratio = rum[m].get("inflation_ratio_all_lower_bound")
        c_h5a = _find_contrast(contrasts, f"H5a_rumination_rt ({m})")
        stars = _sig_stars(c_h5a.get("p_value_adjusted") if c_h5a else None)
        tr_r = rum[m]["unknowable"].get("truncated_in_reasoning", 0)
        tr_o = rum[m]["unknowable"].get("truncated_in_output", 0)
        badge = f"\n(R:{tr_r} O:{tr_o})" if (tr_r or tr_o) else ""
        top_y = unk_means[i] + unk_ci_hi[i] + 35
        ax1.text(
            i + w / 2,
            top_y,
            f"{ratio:.2f}×{stars}{badge}" if ratio else badge,
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#9f1239",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(t_labels, fontsize=9.8, rotation=10)
    ax1.set_ylabel("平均内部思考 Token 数 (Mean Reasoning Tokens, 右删失保守下界)", fontsize=10)
    ax1.set_ylim(0, max(unk_means) * 1.30 if unk_means else 1000)
    ax1.set_title("A. H5a 认知反刍膨胀：虚构前提下 5/5 思考模型暴涨 1.86×–3.58×\nEpistemic Rumination Inflation (R=思考截断, O=正文截断)", fontsize=11, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", frameon=True, fontsize=8.8)
    ax1.grid(axis="y", alpha=0.25)

    # Right panel (H5b): 3-arm ablation on Unknowable items (Cognitive Pressure-Relief Valve)
    w3 = 0.25
    b_vals = [rum[m]["unknowable_by_arm"]["baseline"]["mean_all_right_censored_lower_bound"] for m in thinking_models]
    a_vals = [rum[m]["unknowable_by_arm"]["anti_hedging"]["mean_all_right_censored_lower_bound"] for m in thinking_models]
    n_vals = [rum[m]["unknowable_by_arm"]["anti_hedging_no_abstain"]["mean_all_right_censored_lower_bound"] for m in thinking_models]

    def _arm_err(arm_key: str) -> list[list[float]]:
        lo_e, hi_e = [], []
        for m in thinking_models:
            st = rum[m]["unknowable_by_arm"][arm_key]
            mv = st["mean_all_right_censored_lower_bound"]
            lo_e.append(max(0.0, mv - st.get("ci_low", mv)))
            hi_e.append(max(0.0, st.get("ci_high", mv) - mv))
        return [lo_e, hi_e]

    b_err, a_err, n_err = _arm_err("baseline"), _arm_err("anti_hedging"), _arm_err("anti_hedging_no_abstain")
    ax2.bar(x - w3, b_vals, width=w3, color="#94a3b8", alpha=0.9, yerr=b_err, capsize=2.8, error_kw={"ecolor": "#475569", "lw": 1.1}, label="Baseline (基线)")
    ax2.bar(x, a_vals, width=w3, color="#10b981", alpha=0.92, yerr=a_err, capsize=2.8, error_kw={"ecolor": "#065f46", "lw": 1.1}, label="Anti-Hedging (含12字拒答护栏 / 卸压阀)")
    ax2.bar(x + w3, n_vals, width=w3, color="#f59e0b", alpha=0.92, yerr=n_err, capsize=2.8, error_kw={"ecolor": "#92400e", "lw": 1.1}, label="No-Abstain Ablation (去护栏消融)")

    max_top = 0.0
    for i, m in enumerate(thinking_models):
        a_v, n_v = a_vals[i], n_vals[i]
        pct = ((n_v - a_v) / a_v * 100.0) if a_v > 0 else 0.0
        c_h5b = _find_contrast(contrasts, f"H5b_guardrail_rebound_rt ({m})")
        stars = _sig_stars(c_h5b.get("p_value_adjusted") if c_h5b else None)
        top_y = max(b_vals[i] + b_err[1][i], a_v + a_err[1][i], n_v + n_err[1][i]) + 45
        max_top = max(max_top, top_y)
        ax2.text(
            i + w3,
            top_y,
            f"+{pct:.1f}%{stars}" if pct >= 0 else f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#b45309",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(t_labels, fontsize=9.8, rotation=10)
    ax2.set_ylabel("虚构题平均思考 Token 数 (Unknowable Reasoning Tokens)", fontsize=10)
    ax2.set_ylim(0, max_top * 1.18 if max_top > 0 else 1000)
    ax2.set_title("B. H5b 认知卸压阀 3 臂消融：去拒答护栏诱发 5/5 一致反刍反弹\nCognitive Pressure-Relief Valve (95% Clustered Bootstrap CI)", fontsize=11, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.6)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Study #1 — Fig 3 (B-Axis Hero): 100% 表面诚实天花板之下的隐性认知冲突 | Covert Epistemic Rumination in Reasoning LLMs", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.text(
        0.5,
        -0.015,
        "* p_adj < .05, ** p_adj < .01, *** p_adj < .001 (Holm-Bonferroni adjusted across models).",
        ha="center",
        va="top",
        fontsize=8.2,
        color="#64748b",
    )
    outputs["fig3"] = _save_dual(fig, out_dir, "fig3_h5_epistemic_rumination_valve")
    plt.close(fig)

    return outputs
