"""Compact, PPT-ready 3-model synthesis figures for Sections 2, 3, and 4 (pure profiles.json, no PyTorch needed).

Generates 3 high-DPI (300 DPI) cross-model / cross-layer comparison PNGs designed to sit right alongside
PPT summary tables:
  1. ``sec2_three_model_distribution.png``      — Global magnitude span + down_proj Kurtosis/Skewness + 3-model CCDF vs Gaussian
  2. ``sec3_three_model_quant_sensitivity.png`` — down_proj bidirectional MXFP8 SQNR + Block-32 CrestP99 vs sqrt(32) limit
  3. ``sec4_kimi_layer92_bf16_fallback.png``    — Kimi-K3 L01(MXFP8) vs L46(Step1) vs L92(BF16) 192x grad drop & Crest wall
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

from .visualizer import (
    _extract_flat_record,
    _save_fig,
    _setup_matplotlib,
    _txt,
    compute_empirical_tail_ccdf,
    dedup_primary_roles,
)

MODEL_COLORS = {
    "dpsk": "#2563eb",  # Royal Blue
    "qwen": "#ea580c",  # Vivid Orange
    "kimi": "#059669",  # Emerald Green
}


def load_profile_slice(
    profiles_path: str,
    precision: Optional[str] = None,
    step: Optional[int] = None,
    name_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Load one analyzed ``profiles.json`` and select a deduplicated ``(precision, step)`` slice."""
    with open(profiles_path, "r", encoding="utf-8") as f:
        db = json.load(f)

    agg = db.get("aggregated_profiles") or {}
    all_agg = [_extract_flat_record(k, v) for k, v in sorted(agg.items())]
    if not all_agg:
        raise ValueError(f"No aggregated_profiles found in {profiles_path}")

    precs = sorted({r["precision"] for r in all_agg})
    if precision and precision in precs:
        eff_prec = precision
    else:
        eff_prec = next((p for p in ("bf16", "fp32", "fp16", "mxfp8") if p in precs), precs[0])

    avail_steps = sorted({r["step"] for r in all_agg if r["precision"] == eff_prec})
    eff_step = step if (step is not None and step in avail_steps) else avail_steps[-1]
    rows = dedup_primary_roles([r for r in all_agg if r["precision"] == eff_prec and r["step"] == eff_step])

    per_layer = [_extract_flat_record(k, v) for k, v in sorted((db.get("per_layer_profiles") or {}).items())]
    model_name = name_override or str(db.get("model_name") or "Model")
    return {
        "model_name": model_name,
        "precision": eff_prec,
        "step": eff_step,
        "rows": rows,
        "per_layer": per_layer,
        "db": db,
    }


def find_down_proj_row(rows: List[Dict[str, Any]], operand: str) -> Optional[Dict[str, Any]]:
    """Locate the shared ``down_proj`` record (``ffn.experts.down_proj`` or ``mlp.down_proj``) for ``operand``."""
    for r in rows:
        if r["operand"] == operand and "down_proj" in str(r["module"]).lower():
            return r
    return None


def extract_kimi_layer_slices(kimi_bundle: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract ordered ``[(Step 1 L46), (Step 185 L01), (Step 185 L92)]`` per-layer slices from Kimi-K3."""
    pl = kimi_bundle["per_layer"]
    buckets: Dict[Tuple[int, int], Dict[str, Dict[str, Any]]] = {}
    for r in pl:
        lyr_s = str(r["layer"]).replace("layer_", "")
        if not lyr_s.isdigit():
            continue
        k = (int(r["step"]), int(lyr_s))
        buckets.setdefault(k, {})[r["operand"]] = r

    ordered: List[Dict[str, Any]] = []
    for (st, lyr) in sorted(buckets.keys()):
        ops = buckets[(st, lyr)]
        sample = next(iter(ops.values()))
        mx_flag = (sample["_prof"].get("identity") or {}).get("mx_enabled")
        policy = "BF16" if mx_flag is False else "MXFP8"
        ordered.append({"step": st, "layer": lyr, "policy": policy, "ops": ops})
    return ordered


def plot_sec2_three_model_distribution(
    dpsk: Dict[str, Any],
    qwen: Dict[str, Any],
    kimi: Dict[str, Any],
    out_path: str,
    lang: str = "auto",
    dpi: int = 300,
) -> str:
    """Section 2 compact figure: 3-model magnitude span, down_proj Kurtosis/Skewness, and overlaid CCDF vs Gaussian."""
    import numpy as np

    plt, eff_lang = _setup_matplotlib(lang=lang)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.8, 4.9), gridspec_kw={"width_ratios": [1.15, 0.95, 1.15]})

    # --- Panel 1: Magnitude Span (RMS -> AbsMax) across key 3-model operands ---
    span_items: List[Tuple[str, float, float, str]] = []
    for tag, bundle, col in (
        ("DPSK", dpsk, MODEL_COLORS["dpsk"]),
        ("Qwen", qwen, MODEL_COLORS["qwen"]),
        ("Kimi", kimi, MODEL_COLORS["kimi"]),
    ):
        act = find_down_proj_row(bundle["rows"], "activation")
        grd = find_down_proj_row(bundle["rows"], "activation_grad")
        wt = find_down_proj_row(bundle["rows"], "weights")
        if act:
            span_items.append((f"{tag} down|激活", act["rms"], act["absmax"], col))
        if wt:
            span_items.append((f"{tag} down|权重", wt["rms"], wt["absmax"], col))
        if grd:
            span_items.append((f"{tag} down|梯度", grd["rms"], grd["absmax"], col))

    # Also add Kimi L92 BF16 fallback grad if present (the 5.5e-7 extreme!)
    kimi_slices = extract_kimi_layer_slices(kimi)
    l92 = next((s for s in kimi_slices if s["policy"] == "BF16" and "activation_grad" in s["ops"]), None)
    if l92:
        g92 = l92["ops"]["activation_grad"]
        span_items.append((f"Kimi L{l92['layer']}|末层梯度", g92["rms"], g92["absmax"], "#dc2626"))

    span_items.sort(key=lambda x: x[1])
    y = np.arange(len(span_items))
    for i, (lbl, rms, amax, col) in enumerate(span_items):
        r_v, m_v = max(rms, 1e-9), max(amax, 1e-9)
        ax1.plot([r_v, m_v], [y[i], y[i]], color=col, lw=2.5, alpha=0.82)
        ax1.scatter([r_v], [y[i]], color=col, s=46, edgecolors="#ffffff", linewidths=0.6, zorder=3)
        ax1.scatter([m_v], [y[i]], color=col, s=50, marker="D", edgecolors="#0f172a", linewidths=0.5, zorder=3)
        ax1.text(m_v * 1.25, y[i], f"{rms:.1e}", va="center", fontsize=7.6, color="#334155")

    ax1.axvline(6.1e-5, color="#dc2626", ls="--", lw=1.2, alpha=0.8)
    ax1.text(6.1e-5 * 0.78, len(y) - 0.35, _txt(eff_lang, "FP16下溢线\n6.1e-5", "FP16 min\n6.1e-5"), ha="right", va="top", fontsize=7.6, color="#b91c1c")
    ax1.set_xscale("log")
    lo_x = min(max(x[1], 1e-9) for x in span_items) * 0.25
    hi_x = max(max(x[2], 1e-9) for x in span_items) * 28.0
    ax1.set_xlim(lo_x, hi_x)
    ax1.set_yticks(y)
    ax1.set_yticklabels([x[0] for x in span_items], fontsize=8.4)
    ax1.set_xlabel(_txt(eff_lang, "幅值跨度：圆点=RMS，菱形=最大值（对数）", "RMS (dot) to AbsMax (diamond), log"))
    ax1.set_title(_txt(eff_lang, "① 跨 7 个数量级动态跨度", "1. 7-Decade Magnitude Span"), fontsize=10.8)

    # --- Panel 2: Shared down_proj Activation Kurtosis & Skewness ---
    act_rows = [
        ("DeepSeek-V4.1", find_down_proj_row(dpsk["rows"], "activation"), MODEL_COLORS["dpsk"]),
        ("Qwen2.5-3B", find_down_proj_row(qwen["rows"], "activation"), MODEL_COLORS["qwen"]),
        ("Kimi-K3", find_down_proj_row(kimi["rows"], "activation"), MODEL_COLORS["kimi"]),
    ]
    act_rows = [(n, r, c) for n, r, c in act_rows if r is not None]
    y2 = np.arange(len(act_rows) + 1)
    k_vals = [math.log10(max(r["excess_kurtosis"], 0.0) + 1.0) for _, r, _ in act_rows] + [0.05]
    k_cols = [c for _, _, c in act_rows] + ["#94a3b8"]
    k_lbls = [n for n, _, _ in act_rows] + [_txt(eff_lang, "标准高斯基准", "Gaussian Ref")]

    ax2.barh(y2, k_vals, color=k_cols, alpha=0.88, height=0.55)
    for i, (n, r, _) in enumerate(act_rows):
        ax2.text(
            k_vals[i] + 0.08,
            y2[i],
            f"峰度={r['excess_kurtosis']:.1f}\n偏度={r['skewness']:+.2f}" if eff_lang == "zh" else f"Kurt={r['excess_kurtosis']:.1f}\nSkew={r['skewness']:+.2f}",
            va="center",
            fontsize=8.2,
            color="#0f172a",
            fontweight="semibold",
        )
    ax2.text(0.14, y2[-1], _txt(eff_lang, "峰度=0.0 | 偏度=0.00", "Kurt=0.0 | Skew=0.00"), va="center", fontsize=8.2, color="#475569")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(k_lbls, fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(k_vals + [3.5]) * 1.48)
    ax2.set_xlabel("log10(超额峰度 + 1)" if eff_lang == "zh" else "log10(Excess Kurtosis + 1)")
    ax2.set_title(_txt(eff_lang, "② down_proj 前向激活：尖刺与偏斜对比", "2. down_proj Act: Kurtosis & Skew"), fontsize=10.8)

    # --- Panel 3: Overlaid Empirical Tail CCDF (|x|/RMS > t) vs Standard Normal ---
    t_ref = None
    g_ref = None
    for name, r, col in act_rows:
        ccdf = compute_empirical_tail_ccdf(r["_prof"])
        if not ccdf["t"]:
            continue
        t = ccdf["t"]
        p_abs = [max(v, 1e-6) for v in ccdf["abs_tail"]]
        ax3.plot(t, p_abs, lw=2.3, color=col, label=f"{name} (Max/RMS={r['absmax_over_rms']:.0f}×)")
        if t_ref is None or len(t) > len(t_ref):
            t_ref = t
            g_ref = [max(v, 1e-6) for v in ccdf["gauss_two_sided"]]

    if t_ref and g_ref:
        ax3.plot(t_ref, g_ref, color="#64748b", ls="--", lw=1.9, label=_txt(eff_lang, "标准高斯双侧尾", "Standard Normal"))
    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_xlim(0.3, 85.0)
    ax3.set_ylim(1e-6, 1.05)
    ax3.set_xlabel(_txt(eff_lang, "相对幅值阈值 t = |x| / RMS", "Threshold t = |x| / RMS"))
    ax3.set_ylabel(_txt(eff_lang, "超出概率 P(|x|/RMS > t)", "Tail Prob P(|x|/RMS > t)"))
    ax3.set_title(_txt(eff_lang, "③ 三模型极尾衰减 vs 标准高斯", "3. Empirical Tail Decay vs Gaussian"), fontsize=10.8)
    ax3.legend(loc="lower left", fontsize=7.9)

    fig.suptitle(
        _txt(eff_lang, "三模型整体数值分布特征对比（DeepSeek-V4.1 · Qwen2.5-3B · Kimi-K3）", "Three-Model Global Distribution Comparison"),
        fontsize=13.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_path, dpi)


def plot_sec3_three_model_quant_sensitivity(
    dpsk: Dict[str, Any],
    qwen: Dict[str, Any],
    kimi: Dict[str, Any],
    out_path: str,
    lang: str = "auto",
    dpi: int = 300,
) -> str:
    """Section 3 compact figure: 3-model down_proj bidirectional MXFP8 SQNR + Block-32 CrestP99 vs sqrt(32) wall."""
    import numpy as np

    plt, eff_lang = _setup_matplotlib(lang=lang)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.1), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # --- Panel 1: Shared down_proj Bidirectional MXFP8 SQNR (ax=-1 vs ax=-2) across 3 models ---
    entries: List[Tuple[str, float, float]] = []
    op_defs = [
        ("activation", _txt(eff_lang, "前向激活", "Act")),
        ("activation_grad", _txt(eff_lang, "反向梯度", "Grad")),
        ("weights", _txt(eff_lang, "模型权重", "Weight")),
    ]
    for op_key, op_lbl in op_defs:
        for tag, bundle in (("DPSK", dpsk), ("Qwen", qwen), ("Kimi", kimi)):
            r = find_down_proj_row(bundle["rows"], op_key)
            if r:
                entries.append((f"{tag} · {op_lbl}", r["mxfp8_sqnr_neg1_db"], r["mxfp8_sqnr_neg2_db"]))

    y = np.arange(len(entries))[::-1]
    h = 0.36
    cap = 40.0
    s1 = [e[1] for e in entries]
    s2 = [e[2] for e in entries]
    s1_d = [min(v, cap) for v in s1]
    s2_d = [min(v, cap) for v in s2]

    ax1.barh(y + h / 2, s1_d, height=h, color="#2563eb", alpha=0.88, label=_txt(eff_lang, "横切块 ax=-1 (通道方向)", "ax=-1 (Channel)"))
    ax1.barh(y - h / 2, s2_d, height=h, color="#ea580c", alpha=0.88, label=_txt(eff_lang, "竖切块 ax=-2 (词方向)", "ax=-2 (Token)"))
    ax1.axvline(30.0, color="#64748b", ls="--", lw=1.1, alpha=0.75)

    for i in range(len(entries)):
        t1 = f"{s1[i]:.1f} dB" + (_txt(eff_lang, " (FP8网格)", " (FP8 grid)") if s1[i] > cap else "")
        t2 = f"{s2[i]:.1f} dB" + (_txt(eff_lang, " (FP8网格)", " (FP8 grid)") if s2[i] > cap else "")
        ax1.text(s1_d[i] + 0.18, y[i] + h / 2, t1, va="center", fontsize=7.8, color="#1d4ed8")
        ax1.text(s2_d[i] + 0.18, y[i] - h / 2, t2, va="center", fontsize=7.8, color="#c2410c")

    # Group separator lines between Act / Grad / Weight
    if len(entries) == 9:
        ax1.axhline(5.5, color="#cbd5e1", ls=":", lw=1.2)
        ax1.axhline(2.5, color="#cbd5e1", ls=":", lw=1.2)

    ax1.set_xlim(27.5, cap + 5.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels([e[0] for e in entries], fontsize=8.5)
    ax1.set_xlabel(_txt(eff_lang, "MXFP8 量化清晰度 SQNR (dB，越高越好；>40 dB 截断标真值)", "MXFP8 SQNR (dB, higher is better; >40 annotated)"))
    ax1.set_title(_txt(eff_lang, "① 共同算子 down_proj：三模型双向切块清晰度对比", "1. Shared down_proj Bidirectional MXFP8 SQNR"), fontsize=10.8)
    ax1.legend(loc="lower right", fontsize=8.2)

    # --- Panel 2: Block-32 CrestP99 (ax=-1 vs ax=-2) vs sqrt(32) theoretical limit ---
    crest_items: List[Tuple[str, float, float]] = []
    for tag, bundle in (("DPSK", dpsk), ("Qwen", qwen), ("Kimi", kimi)):
        a = find_down_proj_row(bundle["rows"], "activation")
        g = find_down_proj_row(bundle["rows"], "activation_grad")
        if a:
            crest_items.append((f"{tag} down|激活", a["crest_p99_neg1"], a["crest_p99_neg2"]))
        if g:
            crest_items.append((f"{tag} down|梯度", g["crest_p99_neg1"], g["crest_p99_neg2"]))

    kimi_slices = extract_kimi_layer_slices(kimi)
    l92 = next((s for s in kimi_slices if s["policy"] == "BF16" and "activation_grad" in s["ops"]), None)
    if l92:
        g92 = l92["ops"]["activation_grad"]
        crest_items.append((f"Kimi L{l92['layer']}|末层梯度", g92["crest_p99_neg1"], g92["crest_p99_neg2"]))

    y2 = np.arange(len(crest_items))[::-1]
    c1 = [e[1] for e in crest_items]
    c2 = [e[2] for e in crest_items]
    ax2.barh(y2 + h / 2, c1, height=h, color="#2563eb", alpha=0.88, label=_txt(eff_lang, "横切块峰值比 (ax=-1)", "CrestP99 (ax=-1)"))
    ax2.barh(y2 - h / 2, c2, height=h, color="#ea580c", alpha=0.88, label=_txt(eff_lang, "竖切块峰值比 (ax=-2)", "CrestP99 (ax=-2)"))
    ax2.axvline(math.sqrt(32.0), color="#dc2626", ls="--", lw=1.4, label=_txt(eff_lang, "理论极限 √32 ≈ 5.66", "Limit sqrt(32)=5.66"))
    ax2.axvline(3.35, color="#059669", ls=":", lw=1.3, label=_txt(eff_lang, "标准高斯参考 ≈ 3.35", "Gaussian Ref ~3.35"))

    for i in range(len(crest_items)):
        ax2.text(c1[i] + 0.08, y2[i] + h / 2, f"{c1[i]:.2f}", va="center", fontsize=8.0, color="#1d4ed8")
        ax2.text(c2[i] + 0.08, y2[i] - h / 2, f"{c2[i]:.2f}", va="center", fontsize=8.0, color="#c2410c")

    ax2.set_xlim(0.0, 6.45)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([e[0] for e in crest_items], fontsize=8.5)
    ax2.set_xlabel(_txt(eff_lang, "每 32 个数块内峰值比 CrestP99（越近 5.66 越易压糊小值）", "Block-32 CrestP99 (closer to 5.66 = worse)"))
    ax2.set_title(_txt(eff_lang, "② 为什么反向梯度全员怕竖切（块内峰值比逼近上限）", "2. Why Backward Grads Fear ax=-2 (CrestP99 Wall)"), fontsize=10.8)
    ax2.legend(loc="lower right", fontsize=8.0)

    fig.suptitle(
        _txt(eff_lang, "三模型 MXFP8 量化敏感度对比（昇腾硬件规则统一为 ocp_floor）", "Three-Model MXFP8 Quantization Sensitivity (ocp_floor)"),
        fontsize=13.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_path, dpi)


def plot_sec4_kimi_layer92_fallback(
    kimi: Dict[str, Any],
    dpsk: Optional[Dict[str, Any]],
    qwen: Optional[Dict[str, Any]],
    out_path: str,
    lang: str = "auto",
    dpi: int = 300,
) -> Optional[str]:
    """Section 4 compact figure: Kimi-K3 L46(Step1) vs L01(MXFP8) vs L92(BF16) showing the 192x grad cliff."""
    import numpy as np

    slices = extract_kimi_layer_slices(kimi)
    if len(slices) < 2:
        return None

    plt, eff_lang = _setup_matplotlib(lang=lang)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.6, 4.8))

    labels = [
        f"Step {s['step']}\nL{s['layer']:02d} ({s['policy']})"
        for s in slices
    ]
    x = np.arange(len(slices))

    # --- Panel 1: Forward RMS (rock solid) vs Backward Grad RMS (192x cliff at L92!) ---
    fwd_rms = [s["ops"]["activation"]["rms"] for s in slices if "activation" in s["ops"]]
    grd_rms = [s["ops"]["activation_grad"]["rms"] for s in slices if "activation_grad" in s["ops"]]
    wgr_rms = [s["ops"]["weight_grad"]["rms"] for s in slices if "weight_grad" in s["ops"]]

    w = 0.25
    b1 = ax1.bar(x - w, fwd_rms, width=w, color="#2563eb", alpha=0.88, label=_txt(eff_lang, "前向激活 RMS", "Fwd Act RMS"))
    b2 = ax1.bar(x, wgr_rms, width=w, color="#0ea5e9", alpha=0.88, label=_txt(eff_lang, "权重梯度 RMS", "Wt Grad RMS"))
    b3 = ax1.bar(x + w, grd_rms, width=w, color="#dc2626", alpha=0.88, label=_txt(eff_lang, "反向梯度 RMS", "Act Grad RMS"))
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2.0, v * 1.25, f"{v:.1e}", ha="center", va="bottom", fontsize=7.3, rotation=20)

    ax1.set_yscale("log")
    ax1.set_ylim(min(grd_rms) * 0.2, max(fwd_rms) * 18.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.6)
    ax1.set_ylabel("RMS (对数刻度)" if eff_lang == "zh" else "RMS (log scale)")
    ax1.set_title(_txt(eff_lang, "① 前向稳如直线 vs 末层梯度暴跌 192 倍", "1. Flat Fwd vs 192x L92 Grad Drop"), fontsize=10.6)
    ax1.legend(loc="lower left", fontsize=7.8)

    # --- Panel 2: Backward Grad Kurtosis surge + 3-Model Zero-Row comparison ---
    k_act = [s["ops"]["activation_grad"]["excess_kurtosis"] for s in slices]
    k_in = [s["ops"]["input_grad"]["excess_kurtosis"] for s in slices]
    w2 = 0.34
    kb1 = ax2.bar(x - w2 / 2, k_act, width=w2, color="#dc2626", alpha=0.88, label=_txt(eff_lang, "反向梯度峰度", "Act Grad Kurt"))
    kb2 = ax2.bar(x + w2 / 2, k_in, width=w2, color="#f97316", alpha=0.88, label=_txt(eff_lang, "输入梯度峰度", "In Grad Kurt"))
    for bars in (kb1, kb2):
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 2.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="semibold")

    # Add zero-row comparison note box
    z_notes = []
    k_g = find_down_proj_row(kimi["rows"], "activation_grad")
    if k_g:
        z_notes.append(f"Kimi Step185 全零行: {k_g['zero_row_pct']:.1f}%")
    if dpsk:
        d_g = find_down_proj_row(dpsk["rows"], "activation_grad")
        if d_g:
            z_notes.append(f"DeepSeek 全零行: {d_g['zero_row_pct']:.1f}%")
    if qwen:
        q_g = find_down_proj_row(qwen["rows"], "activation_grad")
        if q_g:
            z_notes.append(f"Qwen 全零行: {q_g['zero_row_pct']:.1f}%")
    if z_notes:
        ax2.text(
            0.04,
            0.94,
            "\n".join(z_notes),
            transform=ax2.transAxes,
            va="top",
            fontsize=7.8,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fff7ed", "edgecolor": "#fdba74", "alpha": 0.95},
        )

    ax2.set_ylim(0, max(k_act + k_in) * 1.32)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.6)
    ax2.set_ylabel(_txt(eff_lang, "超额峰度 Kurtosis（越高越尖刺）", "Excess Kurtosis"))
    ax2.set_title(_txt(eff_lang, "② 末层 L92 反向尖刺翻 2.5 倍", "2. L92 Grad Kurtosis Surges 2.5x"), fontsize=10.6)
    ax2.legend(loc="upper right", fontsize=7.8)

    # --- Panel 3: ax=-2 SQNR drop & CrestP99 hitting sqrt(32) wall ---
    sq2 = [s["ops"]["activation_grad"]["mxfp8_sqnr_neg2_db"] for s in slices]
    cr2 = [s["ops"]["activation_grad"]["crest_p99_neg2"] for s in slices]
    bar_cols = ["#dc2626" if s["policy"] == "BF16" else "#2563eb" for s in slices]
    sb = ax3.bar(x, sq2, width=0.46, color=bar_cols, alpha=0.86, label=_txt(eff_lang, "竖切清晰度 SQNR (dB)", "ax=-2 SQNR (dB)"))
    for i, b in enumerate(sb):
        ax3.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.03, f"{sq2[i]:.2f} dB", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=bar_cols[i])

    ax3.set_ylim(28.9, 30.15)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8.6)
    ax3.set_ylabel(_txt(eff_lang, "MXFP8 竖切清晰度 SQNR (dB)", "MXFP8 ax=-2 SQNR (dB)"), color="#1e3a8a")

    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)
    ax3_r.grid(False)
    ax3_r.plot(x, cr2, color="#d97706", marker="D", ms=6.5, lw=2.3, label=_txt(eff_lang, "竖切峰值比 CrestP99", "ax=-2 CrestP99"))
    ax3_r.axhline(math.sqrt(32.0), color="#dc2626", ls="--", lw=1.2, label=_txt(eff_lang, "理论上限 5.66", "Limit 5.66"))
    for i, cv in enumerate(cr2):
        ax3_r.text(x[i], cv + 0.06, f"{cv:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#b45309")
    ax3_r.set_ylim(4.6, 5.95)
    ax3_r.set_ylabel(_txt(eff_lang, "块内峰值比 CrestP99", "Block-32 CrestP99"), color="#b45309")
    ax3.set_title(_txt(eff_lang, "③ 末层 L92 清晰度最低且峰值比撞顶", "3. L92 Hits Lowest SQNR & Crest Wall"), fontsize=10.6)

    l1, lb1 = ax3.get_legend_handles_labels()
    l2, lb2 = ax3_r.get_legend_handles_labels()
    ax3.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=7.5)

    fig.suptitle(
        _txt(eff_lang, "Kimi-K3 逐层解剖：为什么第 92 层（末层）必须回退 BF16", "Kimi-K3 Layer Anatomy: Why Final Layer 92 Falls Back to BF16"),
        fontsize=13.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_path, dpi)


def generate_ppt_section_figures(
    dpsk_profiles: str,
    qwen_profiles: str,
    kimi_profiles: str,
    out_dir: str,
    dpsk_step: int = 30,
    qwen_step: int = 0,
    kimi_step: int = 185,
    lang: str = "auto",
    dpi: int = 300,
) -> Dict[str, str]:
    """Generate all 3 cross-model / cross-layer synthesis figures for PPT Sections 2, 3, and 4."""
    os.makedirs(out_dir, exist_ok=True)
    dpsk = load_profile_slice(dpsk_profiles, precision="bf16", step=dpsk_step, name_override="DeepSeek-V4.1")
    qwen = load_profile_slice(qwen_profiles, precision="fp32", step=qwen_step, name_override="Qwen2.5-3B")
    kimi = load_profile_slice(kimi_profiles, precision="bf16", step=kimi_step, name_override="Kimi-K3")

    outs: Dict[str, str] = {}
    outs["sec2"] = plot_sec2_three_model_distribution(
        dpsk, qwen, kimi, os.path.join(out_dir, "sec2_three_model_distribution.png"), lang=lang, dpi=dpi
    )
    outs["sec3"] = plot_sec3_three_model_quant_sensitivity(
        dpsk, qwen, kimi, os.path.join(out_dir, "sec3_three_model_quant_sensitivity.png"), lang=lang, dpi=dpi
    )
    p4 = plot_sec4_kimi_layer92_fallback(
        kimi, dpsk, qwen, os.path.join(out_dir, "sec4_kimi_layer92_bf16_fallback.png"), lang=lang, dpi=dpi
    )
    if p4:
        outs["sec4"] = p4

    for k, p in outs.items():
        print(f"[ppt-figs] [{k}] -> {p}")
    return outs


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description="Generate 3 compact cross-model synthesis PNGs for PPT Sections 2, 3, and 4 from profiles.json."
    )
    ap.add_argument("--dpsk", required=True, help="Path to DeepSeek-V4.1 profiles.json")
    ap.add_argument("--qwen", required=True, help="Path to Qwen2.5-3B profiles.json")
    ap.add_argument("--kimi", required=True, help="Path to Kimi-K3 profiles.json")
    ap.add_argument("--out-dir", required=True, help="Output directory for sec2/sec3/sec4 PNGs")
    ap.add_argument("--dpsk-step", type=int, default=30)
    ap.add_argument("--qwen-step", type=int, default=0)
    ap.add_argument("--kimi-step", type=int, default=185)
    ap.add_argument("--lang", default="auto", choices=["auto", "zh", "en"])
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args(argv)

    generate_ppt_section_figures(
        dpsk_profiles=args.dpsk,
        qwen_profiles=args.qwen,
        kimi_profiles=args.kimi,
        out_dir=args.out_dir,
        dpsk_step=args.dpsk_step,
        qwen_step=args.qwen_step,
        kimi_step=args.kimi_step,
        lang=args.lang,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
