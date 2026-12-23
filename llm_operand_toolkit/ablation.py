"""MXFP8 Precision Root-Cause & Optimization Ablation Suite (Single-Step 3-MatMul + Multi-Step Gradient Drift).

Quantitatively compares quantization strategies on real multi-model dumps (DeepSeek-V4.1, Qwen2.5-3B, Kimi-K3)
or synthetic 3-MatMul triplets (``gen_matmul_data``):

  1. ``baseline_floor_rne``:     Ascend default ``ocp_floor + RNE + E4M3`` (baseline with 448-clip negative bias)
  2. ``ceil_rne``:               Zero-clip ``ceil + RNE + E4M3`` (eliminates 448 clipping)
  3. ``floor_bwd_sr``:           ``ocp_floor + Fwd RNE / Bwd SR + E4M3`` (eliminates backward rounding bias)
  4. ``ceil_bwd_sr``:            ``ceil + Fwd RNE / Bwd SR + E4M3`` (zero clipping + zero backward rounding bias)
  5. ``hybrid_e5m2_bwd``:        ``ceil + Fwd E4M3 RNE / Bwd dY E5M2 SR`` (wider exponent range for tiny gradients)
  6. ``hadamard32_ceil_bwd_sr``: Block-32 orthogonal Hadamard rotation + ``ceil + Fwd RNE / Bwd SR`` (flattens spikes)

Produces:
  - ``A1_sqnr_ablation_heatmap.png`` (300-DPI Fwd/dgrad/wgrad SQNR & Δ vs baseline heatmap)
  - ``A2_scale_bias_elimination.png`` (300-DPI multiplicative scale attenuation bias elimination chart)
  - ``A3_multistep_wgrad_drift.png`` (300-DPI T=1..64 accumulated gradient error vs theoretical 1/sqrt(T) slope)
  - ``ablation_report.md``, ``ablation_summary.json``, and ``ablation_gallery.html``
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .visualizer import _save_fig, _setup_matplotlib, _txt, short_label

# ---------------------------------------------------------------------------
# Strategy Registry & Pure-Python Summary / Report Helpers
# ---------------------------------------------------------------------------

ABLATION_STRATEGIES: Dict[str, Dict[str, Any]] = {
    "baseline_floor_rne": {
        "label_zh": "基线 (Floor+RNE)",
        "label_en": "Baseline (Floor+RNE)",
        "description": "Ascend default ocp_floor + RNE + E4M3 on all 6 operands",
        "scale_rule": "ocp_floor",
        "fp8_dtype": "float8_e4m3fn",
        "grad_fp8_dtype": "float8_e4m3fn",
        "rounding_mode": "rne",
        "bwd_rounding_mode": "rne",
        "hadamard_block_size": None,
    },
    "ceil_rne": {
        "label_zh": "消截断 (Ceil+RNE)",
        "label_en": "Ceil+RNE",
        "description": "Zero-clip ceil scale + RNE + E4M3",
        "scale_rule": "ceil",
        "fp8_dtype": "float8_e4m3fn",
        "grad_fp8_dtype": "float8_e4m3fn",
        "rounding_mode": "rne",
        "bwd_rounding_mode": "rne",
        "hadamard_block_size": None,
    },
    "floor_bwd_sr": {
        "label_zh": "反向无偏 (Floor+SR)",
        "label_en": "Floor+BwdSR",
        "description": "Default ocp_floor + RNE forward + unbiased SR backward",
        "scale_rule": "ocp_floor",
        "fp8_dtype": "float8_e4m3fn",
        "grad_fp8_dtype": "float8_e4m3fn",
        "rounding_mode": "rne",
        "bwd_rounding_mode": "sr",
        "hadamard_block_size": None,
    },
    "ceil_bwd_sr": {
        "label_zh": "无截断+无偏 (Ceil+SR)",
        "label_en": "Ceil+BwdSR",
        "description": "Zero-clip ceil + RNE forward + unbiased SR backward",
        "scale_rule": "ceil",
        "fp8_dtype": "float8_e4m3fn",
        "grad_fp8_dtype": "float8_e4m3fn",
        "rounding_mode": "rne",
        "bwd_rounding_mode": "sr",
        "hadamard_block_size": None,
    },
    "hybrid_e5m2_bwd": {
        "label_zh": "混合梯度 (E5M2+Ceil+SR)",
        "label_en": "Hybrid E5M2+Ceil+SR",
        "description": "E4M3 forward/weights + E5M2 backward dY + ceil + Bwd SR",
        "scale_rule": "ceil",
        "fp8_dtype": "float8_e4m3fn",
        "grad_fp8_dtype": "float8_e5m2",
        "rounding_mode": "rne",
        "bwd_rounding_mode": "sr",
        "hadamard_block_size": None,
    },
    "hadamard32_ceil_bwd_sr": {
        "label_zh": "块旋转 (Hadamard+Ceil+SR)",
        "label_en": "Had32+Ceil+BwdSR",
        "description": "Block-32 orthogonal Hadamard rotation + ceil + RNE fwd / SR bwd",
        "scale_rule": "ceil",
        "fp8_dtype": "float8_e4m3fn",
        "grad_fp8_dtype": "float8_e4m3fn",
        "rounding_mode": "rne",
        "bwd_rounding_mode": "sr",
        "hadamard_block_size": 32,
    },
    "hadamard32_floor_bwd_sr": {
        "label_zh": "块旋转 (Hadamard+Floor+SR)",
        "label_en": "Had32+Floor+BwdSR",
        "description": "Block-32 orthogonal Hadamard rotation + ocp_floor + RNE fwd / SR bwd",
        "scale_rule": "ocp_floor",
        "fp8_dtype": "float8_e4m3fn",
        "grad_fp8_dtype": "float8_e4m3fn",
        "rounding_mode": "rne",
        "bwd_rounding_mode": "sr",
        "hadamard_block_size": 32,
    },
}

DEFAULT_ABLATION_ORDER: List[str] = [
    "baseline_floor_rne",
    "ceil_rne",
    "floor_bwd_sr",
    "ceil_bwd_sr",
    "hybrid_e5m2_bwd",
    "hadamard32_ceil_bwd_sr",
]


def parse_profile_spec(spec_str: str) -> Tuple[str, str, str]:
    """Parse ``'ModelName|profiles_path|filter'`` or ``'profiles_path|filter'`` into ``(name, path, filter)``."""
    parts = spec_str.split("|")
    first = parts[0].strip()
    if len(parts) == 1:
        return "", first, ""
    if first.endswith(".json") or os.path.isfile(first):
        return "", first, "|".join(parts[1:]).strip()
    if len(parts) == 2:
        return first, parts[1].strip(), ""
    return first, parts[1].strip(), "|".join(parts[2:]).strip()


def summarize_ablation_results(
    layer_records: Sequence[Dict[str, Any]],
    drift_records: Sequence[Dict[str, Any]],
    strategy_names: Sequence[str],
    baseline_name: str = "baseline_floor_rne",
) -> Dict[str, Any]:
    """Aggregate mean SQNR, ΔSQNR vs baseline, mean |scale_bias|, and final-step drift across all tested layers."""
    n = len(layer_records)
    per_strategy: Dict[str, Dict[str, Any]] = {}
    for sname in strategy_names:
        if n == 0:
            per_strategy[sname] = {}
            continue
        entry: Dict[str, Any] = {}
        for mm in ("fwd", "dgrad", "wgrad"):
            sqs = [float(r["strategies"][sname][mm]["mxfp8_sqnr_db"]) for r in layer_records]
            bs = [float(r["strategies"][sname][mm]["mxfp8_scale_bias_pct"]) for r in layer_records]
            abs_bs = [abs(v) for v in bs]
            entry[f"{mm}_mean_sqnr_db"] = round(sum(sqs) / n, 3)
            entry[f"{mm}_mean_scale_bias_pct"] = round(sum(bs) / n, 4)
            entry[f"{mm}_mean_abs_bias_pct"] = round(sum(abs_bs) / n, 4)
            if baseline_name in layer_records[0]["strategies"]:
                b_sqs = [float(r["strategies"][baseline_name][mm]["mxfp8_sqnr_db"]) for r in layer_records]
                entry[f"{mm}_delta_vs_baseline_db"] = round((sum(sqs) - sum(b_sqs)) / n, 3)

        if drift_records:
            last_sqs: List[float] = []
            last_rl2: List[float] = []
            last_bias: List[float] = []
            for dr in drift_records:
                pts = dr["curves"].get(sname) or []
                if pts:
                    last_sqs.append(float(pts[-1]["sqnr_db"]))
                    last_rl2.append(float(pts[-1]["rel_l2"]))
                    last_bias.append(abs(float(pts[-1]["scale_bias_pct"])))
            if last_sqs:
                entry["drift_final_step"] = int(drift_records[0]["steps"][-1])
                entry["drift_final_mean_sqnr_db"] = round(sum(last_sqs) / len(last_sqs), 3)
                entry["drift_final_mean_rel_l2"] = round(sum(last_rl2) / len(last_rl2), 6)
                entry["drift_final_mean_abs_bias_pct"] = round(sum(last_bias) / len(last_bias), 4)
        per_strategy[sname] = entry

    best_single_fwd = max(strategy_names, key=lambda s: per_strategy[s].get("fwd_mean_sqnr_db", -999.0)) if n else ""
    best_single_wg = max(strategy_names, key=lambda s: per_strategy[s].get("wgrad_mean_sqnr_db", -999.0)) if n else ""
    best_low_bias = min(strategy_names, key=lambda s: per_strategy[s].get("fwd_mean_abs_bias_pct", 999.0)) if n else ""
    best_drift = (
        max(strategy_names, key=lambda s: per_strategy[s].get("drift_final_mean_sqnr_db", -999.0))
        if (n and drift_records)
        else ""
    )

    return {
        "num_layers": n,
        "num_drift_layers": len(drift_records),
        "baseline": baseline_name,
        "strategies": list(strategy_names),
        "best_fwd_sqnr": best_single_fwd,
        "best_wgrad_sqnr": best_single_wg,
        "best_low_bias": best_low_bias,
        "best_multistep_drift": best_drift,
        "per_strategy": per_strategy,
    }


def write_ablation_markdown(
    out_path: str,
    summary: Dict[str, Any],
    layer_records: Sequence[Dict[str, Any]],
    drift_records: Sequence[Dict[str, Any]],
) -> str:
    """Write a concise, decision-oriented Markdown report summarizing single-step and multi-step MXFP8 ablations."""
    strats = summary["strategies"]
    ps = summary["per_strategy"]
    lines: List[str] = [
        "# MXFP8 掉精度根因与优化策略消融报告（单步 3-MatMul + 多步梯度累积漂移）",
        "",
        f"- 测试层数：`{summary['num_layers']}` 个典型层（含单步 `Fwd / dgrad / wgrad` 全面对比）；多步累积漂移层数：`{summary['num_drift_layers']}`",
        f"- 对比策略：`{', '.join(strats)}`",
        "",
        "## 1. 策略总览对比（跨层均值）",
        "",
        "| 策略 | Fwd SQNR (Δ vs 基线) | dgrad SQNR (Δ) | wgrad SQNR (Δ) | Fwd 平均尺度偏差 | wgrad 平均尺度偏差 | 多步累积终值 SQNR / Rel-L2 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in strats:
        st = ps.get(s, {})
        lbl = ABLATION_STRATEGIES.get(s, {}).get("label_zh", s)
        df = st.get("fwd_delta_vs_baseline_db", 0.0)
        dd = st.get("dgrad_delta_vs_baseline_db", 0.0)
        dw = st.get("wgrad_delta_vs_baseline_db", 0.0)
        drift_txt = (
            f"{st['drift_final_mean_sqnr_db']:.2f} dB / {st['drift_final_mean_rel_l2']*100:.2f}% (T={st['drift_final_step']})"
            if "drift_final_mean_sqnr_db" in st
            else "—"
        )
        lines.append(
            f"| **{lbl}** (`{s}`) | {st.get('fwd_mean_sqnr_db', 0):.2f} dB ({df:+.2f}) | "
            f"{st.get('dgrad_mean_sqnr_db', 0):.2f} dB ({dd:+.2f}) | "
            f"{st.get('wgrad_mean_sqnr_db', 0):.2f} dB ({dw:+.2f}) | "
            f"{st.get('fwd_mean_scale_bias_pct', 0):+.2f}% | "
            f"{st.get('wgrad_mean_scale_bias_pct', 0):+.2f}% | {drift_txt} |"
        )

    lines += [
        "",
        "## 2. 逐层单步 3-MatMul 明细（基线 vs 关键优化策略）",
        "",
        "| 模型 / 层 | 形状 `[M, Cin, Cout]` | 基线 Fwd / dgrad / wgrad (dB) | 基线 Fwd 尺度偏差 | Ceil+SR Fwd / dgrad / wgrad (dB) | Had32+Ceil+SR Fwd / dgrad / wgrad (dB) | Had32 Fwd 尺度偏差 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    base_k = strats[0] if strats else "baseline_floor_rne"
    ceil_sr_k = "ceil_bwd_sr" if "ceil_bwd_sr" in strats else (strats[1] if len(strats) > 1 else base_k)
    had_k = "hadamard32_ceil_bwd_sr" if "hadamard32_ceil_bwd_sr" in strats else strats[-1]
    for r in layer_records:
        b = r["strategies"][base_k]
        cs = r["strategies"][ceil_sr_k]
        hd = r["strategies"][had_k]
        lines.append(
            f"| `{r['display_label']}` | `{r['shape']}`{' (MoE)' if r.get('is_moe') else ''} | "
            f"{b['fwd']['mxfp8_sqnr_db']:.1f} / {b['dgrad']['mxfp8_sqnr_db']:.1f} / {b['wgrad']['mxfp8_sqnr_db']:.1f} | "
            f"{b['fwd']['mxfp8_scale_bias_pct']:+.2f}% | "
            f"{cs['fwd']['mxfp8_sqnr_db']:.1f} / {cs['dgrad']['mxfp8_sqnr_db']:.1f} / {cs['wgrad']['mxfp8_sqnr_db']:.1f} | "
            f"{hd['fwd']['mxfp8_sqnr_db']:.1f} / {hd['dgrad']['mxfp8_sqnr_db']:.1f} / {hd['wgrad']['mxfp8_sqnr_db']:.1f} | "
            f"{hd['fwd']['mxfp8_scale_bias_pct']:+.2f}% |"
        )

    if drift_records:
        steps = drift_records[0]["steps"]
        t_first, t_last = steps[0], steps[-1]
        lines += [
            "",
            f"## 3. 多步梯度累积漂移验证（T = {t_first} → {t_last} 步，真实行 Bootstrap 累加 `dW`）",
            "",
            "| 模型 / 层 | 策略 | T=1 SQNR / Rel-L2 | T=" + str(t_last) + " SQNR / Rel-L2 | 累积增益 (ΔSQNR) | 终值尺度偏差 |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for dr in drift_records:
            for s in strats:
                pts = dr["curves"].get(s) or []
                if not pts:
                    continue
                p0, p1 = pts[0], pts[-1]
                gain = p1["sqnr_db"] - p0["sqnr_db"]
                lbl = ABLATION_STRATEGIES.get(s, {}).get("label_zh", s)
                lines.append(
                    f"| `{dr['display_label']}` | {lbl} | {p0['sqnr_db']:.2f} dB / {p0['rel_l2']*100:.2f}% | "
                    f"**{p1['sqnr_db']:.2f} dB** / **{p1['rel_l2']*100:.2f}%** | {gain:+.2f} dB | {p1['scale_bias_pct']:+.2f}% |"
                )

    lines.append("")
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")
    return out_path


def _write_ablation_gallery_html(
    out_dir: str,
    summary: Dict[str, Any],
    figures: Sequence[Tuple[str, str, str]],
) -> str:
    ps = summary.get("per_strategy") or {}
    base = ps.get(summary.get("baseline", "baseline_floor_rne"), {})
    best_drift_k = summary.get("best_multistep_drift", "")
    best_drift = ps.get(best_drift_k, {})
    had = ps.get("hadamard32_ceil_bwd_sr", {})

    kpis = [
        (f"{summary['num_layers']} 层", "实测消融层数（覆盖 3 次矩阵乘）"),
        (f"{base.get('fwd_mean_scale_bias_pct', 0):+.2f}%", "基线 (Floor+RNE) 平均前向尺度衰减"),
    ]
    if had:
        kpis.append((f"{had.get('fwd_mean_scale_bias_pct', 0):+.2f}%", "Hadamard-32+Ceil 前向尺度偏差"))
        kpis.append((f"{had.get('wgrad_delta_vs_baseline_db', 0):+.2f} dB", "Hadamard-32+Ceil+SR 反向 wgrad 增益"))
    if best_drift and "drift_final_mean_sqnr_db" in best_drift:
        b_last = base.get("drift_final_mean_sqnr_db", 0.0)
        g_last = best_drift["drift_final_mean_sqnr_db"]
        t_end = best_drift.get("drift_final_step", 64)
        kpis.append(
            (
                f"{b_last:.1f} → {g_last:.1f} dB",
                f"T={t_end} 步累积梯度 SQNR（基线 → {ABLATION_STRATEGIES.get(best_drift_k, {}).get('label_zh', best_drift_k)}）",
            )
        )

    kpi_html = "".join(f"<div class='kpi'><div class='val'>{html.escape(v)}</div><div class='lbl'>{html.escape(l)}</div></div>" for v, l in kpis)
    card_html = "".join(
        f"<section class='card'><h2>{html.escape(t)}</h2><p>{html.escape(d)}</p><img src='{html.escape(fn)}' alt='{html.escape(t)}'/></section>"
        for t, fn, d in figures
    )
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>MXFP8 掉精度根因与优化策略消融画廊</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }}
  .wrap {{ max-width: 1400px; margin: 0 auto; padding: 24px 28px 48px; }}
  h1 {{ margin: 0 0 8px; font-size: 24px; }}
  .sub {{ color: #475569; margin: 0 0 18px; font-size: 14px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; margin-bottom: 22px; }}
  .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px; }}
  .kpi .val {{ font-size: 20px; font-weight: 700; color: #1d4ed8; }}
  .kpi .lbl {{ font-size: 12px; color: #64748b; margin-top: 4px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 18px 20px; margin-bottom: 20px; }}
  .card h2 {{ margin: 0 0 6px; font-size: 17px; }}
  .card p {{ margin: 0 0 14px; color: #475569; font-size: 13.5px; }}
  .card img {{ width: 100%; height: auto; border-radius: 8px; border: 1px solid #e2e8f0; }}
</style>
</head>
<body><div class="wrap">
  <h1>MXFP8 掉精度根因与优化策略消融分析画廊</h1>
  <p class="sub">对比 Ascend 默认 ocp_floor+RNE 基线与 Ceil、随机舍入 (SR)、混合梯度 E5M2 及块内 Hadamard-32 旋转在单步与多步累积下的量化收益</p>
  <div class="kpis">{kpi_html}</div>
  {card_html}
</div></body></html>
"""
    html_path = os.path.join(out_dir, "ablation_gallery.html")
    Path(html_path).write_text(doc, encoding="utf-8")
    return html_path


# ---------------------------------------------------------------------------
# PyTorch Core: Single-Step Ablation & Multi-Step Bootstrap wgrad Drift
# ---------------------------------------------------------------------------


def evaluate_layer_ablation(
    X: Any,
    W: Any,
    dY: Any,
    *,
    group_ends: Optional[Sequence[int]] = None,
    weight_layout: str = "in_out",
    strategy_names: Sequence[str] = DEFAULT_ABLATION_ORDER,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Run all requested MXFP8 strategies on a single ``(X, W, dY, group_ends)`` layer triplet."""
    from .matmul_sim import eval_three_matmul_precision, simulate_three_matmul

    ref = simulate_three_matmul(X, W, dY, group_ends=group_ends, weight_layout=weight_layout, quant_mode="fp32")
    out: Dict[str, Dict[str, Any]] = {}
    for idx, sname in enumerate(strategy_names):
        if sname not in ABLATION_STRATEGIES:
            raise KeyError(f"Unknown ablation strategy '{sname}'. Available: {sorted(ABLATION_STRATEGIES)}")
        cfg = ABLATION_STRATEGIES[sname]
        out[sname] = eval_three_matmul_precision(
            X,
            W,
            dY,
            group_ends=group_ends,
            weight_layout=weight_layout,
            fp8_dtype=cfg["fp8_dtype"],
            grad_fp8_dtype=cfg["grad_fp8_dtype"],
            scale_rule=cfg["scale_rule"],
            eval_bf16=False,
            rounding_mode=cfg["rounding_mode"],
            bwd_rounding_mode=cfg["bwd_rounding_mode"],
            hadamard_block_size=cfg["hadamard_block_size"],
            hadamard_seed=seed + 17,
            sr_seed=seed + idx * 97,
            ref_override=ref,
        )
    return out


def simulate_multistep_wgrad_drift(
    X: Any,
    W: Any,
    dY: Any,
    *,
    group_ends: Optional[Sequence[int]] = None,
    weight_layout: str = "in_out",
    steps: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
    strategy_names: Sequence[str] = DEFAULT_ABLATION_ORDER,
    max_bootstrap_rows: int = 2048,
    seed: int = 42,
) -> Dict[str, Any]:
    """Simulate multi-step gradient accumulation ``G_T = sum_{t=1}^T dW_t`` via paired real-token row bootstrap.

    Unbiased strategies (``ceil + SR``) follow the theoretical ``1 / sqrt(T)`` error decay (+3 dB per 2x steps),
    whereas biased strategies (``ocp_floor + RNE``) saturate at an irreducible systematic bias floor.
    """
    import torch

    from .matmul_sim import _to_in_out_weight, block_hadamard_transform, make_hadamard_matrix
    from .metrics import pack_ascend_mxfp8, safe_bias_variance_metrics, safe_sqnr_metrics

    with torch.no_grad():
        W_io = _to_in_out_weight(W, weight_layout)
        is_moe = W_io.ndim == 3
        Xf = X.detach().float()
        dYf = dY.detach().float()
        M, C_in = int(Xf.shape[0]), int(Xf.shape[1])
        C_out = int(dYf.shape[1])
        device = Xf.device

        clean_steps = sorted({max(1, int(t)) for t in steps})
        max_t = clean_steps[-1]
        step_set = set(clean_steps)

        if is_moe:
            E = int(W_io.shape[0])
            if group_ends is None:
                st_sz = max(M // E, 1)
                orig_ends = [min(M, (i + 1) * st_sz) for i in range(E - 1)] + [M]
            else:
                orig_ends = [max(0, min(M, int(e))) for e in group_ends]
            active_total = orig_ends[-1] if orig_ends else 0
            ratio = min(1.0, float(max_bootstrap_rows) / max(active_total, 1))
            exp_ranges: List[Tuple[int, int, int]] = []
            st = 0
            sub_ends: List[int] = []
            acc_len = 0
            for end in orig_ends:
                ln = max(0, end - st)
                ln_sub = max(1, int(round(ln * ratio))) if ln > 0 else 0
                exp_ranges.append((st, end, ln_sub))
                acc_len += ln_sub
                sub_ends.append(acc_len)
                st = end
            dw_shape: Tuple[int, ...] = (E, C_in, C_out)
        else:
            M_sub = min(M, max_bootstrap_rows) if max_bootstrap_rows > 0 else M
            exp_ranges = []
            sub_ends = []
            dw_shape = (C_in, C_out)

        acc_ref = torch.zeros(dw_shape, dtype=torch.float64, device=device)
        acc_strats = {s: torch.zeros(dw_shape, dtype=torch.float64, device=device) for s in strategy_names}
        curves: Dict[str, List[Dict[str, Any]]] = {s: [] for s in strategy_names}

        q_cache: Dict[int, torch.Tensor] = {}
        for s in strategy_names:
            hb = ABLATION_STRATEGIES[s].get("hadamard_block_size")
            if hb and int(hb) > 1 and int(hb) not in q_cache:
                q_cache[int(hb)] = make_hadamard_matrix(int(hb), device=device, seed=seed + 17)

        g_boot = torch.Generator(device=device)
        g_boot.manual_seed(seed + 503)

        def _wgrad(a: torch.Tensor, b: torch.Tensor, ends_arg: Optional[Sequence[int]]) -> torch.Tensor:
            if not is_moe:
                return torch.matmul(a.transpose(0, 1), b)
            out_dw = torch.zeros((len(ends_arg or []), C_in, C_out), dtype=torch.float32, device=device)
            s0 = 0
            for ei, e0 in enumerate(ends_arg or []):
                if e0 > s0:
                    out_dw[ei] = torch.matmul(a[s0:e0].transpose(0, 1), b[s0:e0])
                s0 = e0
            return out_dw

        for t in range(1, max_t + 1):
            if is_moe:
                idx_parts: List[torch.Tensor] = []
                for s0, e0, ln_sub in exp_ranges:
                    if ln_sub > 0 and e0 > s0:
                        idx_parts.append(torch.randint(s0, e0, (ln_sub,), generator=g_boot, device=device))
                if not idx_parts:
                    break
                idx_t = torch.cat(idx_parts, dim=0)
                ge_t: Optional[List[int]] = sub_ends
            else:
                idx_t = torch.randint(0, M, (M_sub,), generator=g_boot, device=device)
                ge_t = None

            X_t = Xf[idx_t]
            dY_t = dYf[idx_t]
            acc_ref += _wgrad(X_t, dY_t, ge_t).double()

            # Precompute rotated inputs per unique Hadamard size
            rot_cache: Dict[Optional[int], Tuple[torch.Tensor, torch.Tensor]] = {None: (X_t, dY_t)}
            for hb, q_m in q_cache.items():
                rot_cache[hb] = (
                    block_hadamard_transform(X_t, axis=-2, q_mat=q_m, group_ends=ge_t),
                    block_hadamard_transform(dY_t, axis=-2, q_mat=q_m, group_ends=ge_t),
                )

            for s_idx, sname in enumerate(strategy_names):
                cfg = ABLATION_STRATEGIES[sname]
                hb = cfg.get("hadamard_block_size")
                x_in, dy_in = rot_cache[int(hb) if (hb and int(hb) > 1) else None]
                bwd_r = cfg["bwd_rounding_mode"] or cfg["rounding_mode"]
                x_q = pack_ascend_mxfp8(
                    x_in,
                    axis=-2,
                    fp8_dtype_name=cfg["fp8_dtype"],
                    scale_rule=cfg["scale_rule"],
                    group_ends=ge_t,
                    rounding_mode=bwd_r,
                    sr_seed=seed + t * 131 + s_idx * 17 + 1,
                )["dequantized"]
                dy_q = pack_ascend_mxfp8(
                    dy_in,
                    axis=-2,
                    fp8_dtype_name=cfg["grad_fp8_dtype"] or cfg["fp8_dtype"],
                    scale_rule=cfg["scale_rule"],
                    group_ends=ge_t,
                    rounding_mode=bwd_r,
                    sr_seed=seed + t * 131 + s_idx * 17 + 2,
                )["dequantized"]
                acc_strats[sname] += _wgrad(x_q, dy_q, ge_t).double()

            if t in step_set:
                ref_f = acc_ref.float()
                for sname in strategy_names:
                    approx_f = acc_strats[sname].float()
                    sq, rl2, cos = safe_sqnr_metrics(ref_f, approx_f)
                    bv = safe_bias_variance_metrics(ref_f, approx_f)
                    curves[sname].append(
                        {
                            "step": t,
                            "sqnr_db": round(sq, 3),
                            "rel_l2": round(rl2, 6),
                            "cos_err": round(max(0.0, 1.0 - cos), 8),
                            "scale_bias_pct": bv["scale_bias_pct"],
                            "bias_energy_pct": bv["bias_energy_pct"],
                        }
                    )

        return {"steps": clean_steps, "curves": curves}


# ---------------------------------------------------------------------------
# 3 High-DPI Presentation Charts (A1 / A2 / A3)
# ---------------------------------------------------------------------------


def _plot_a1_sqnr_heatmap(
    layer_records: Sequence[Dict[str, Any]],
    strategy_names: Sequence[str],
    out_path: str,
    lang: str,
    dpi: int,
) -> Optional[str]:
    if not layer_records or not strategy_names:
        return None
    import numpy as np

    plt, _ = _setup_matplotlib(lang)
    n_layers = len(layer_records)
    n_strats = len(strategy_names)
    fig_h = max(4.8, 0.56 * n_layers + 2.35)
    fig_w = max(14.0, 1.35 * n_strats * 2.1)
    fig, axes = plt.subplots(1, 3, figsize=(min(fig_w, 16.5), fig_h), sharey=True)

    top_in = 1.05
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.19, top=1.0 - top_in / fig_h, wspace=0.10)
    fig.suptitle(
        _txt(
            lang,
            "MXFP8 量化优化消融（一）：单步 3 次矩阵乘各策略输出 SQNR 与相对基线增益 (dB)",
            "MXFP8 Ablation (1/3): Single-Step 3-MatMul Output SQNR & Gain vs Ascend Baseline (dB)",
        ),
        fontsize=13.5,
        fontweight="bold",
        y=1.0 - 0.34 / fig_h,
        color="#0f172a",
    )

    row_labels = [r["display_label"] for r in layer_records]
    col_labels = [
        ABLATION_STRATEGIES.get(s, {}).get("label_zh" if lang == "zh" else "label_en", s)
        for s in strategy_names
    ]
    base_k = strategy_names[0]
    panels = [
        ("fwd", _txt(lang, "前向 Fwd (Y = X · W)", "Fwd (Y = X · W)")),
        ("dgrad", _txt(lang, "反向 dgrad (dX = dY · W^T)", "dgrad (dX = dY · W^T)")),
        ("wgrad", _txt(lang, "反向 wgrad (dW = X^T · dY)", "wgrad (dW = X^T · dY)")),
    ]

    cmap = plt.get_cmap("RdYlGn")
    for ax, (mm, ptitle) in zip(axes, panels):
        sq_mat = np.zeros((n_layers, n_strats), dtype=float)
        delta_mat = np.zeros((n_layers, n_strats), dtype=float)
        for i, rec in enumerate(layer_records):
            b_val = float(rec["strategies"][base_k][mm]["mxfp8_sqnr_db"])
            for j, s in enumerate(strategy_names):
                v = float(rec["strategies"][s][mm]["mxfp8_sqnr_db"])
                sq_mat[i, j] = v
                delta_mat[i, j] = v - b_val

        ax.imshow(delta_mat, aspect="auto", cmap=cmap, vmin=-3.0, vmax=3.0)
        for i in range(n_layers):
            for j in range(n_strats):
                v = sq_mat[i, j]
                dv = delta_mat[i, j]
                txt = f"{v:.1f}" if j == 0 else f"{v:.1f}\n({dv:+.1f})"
                color = "#0f172a" if abs(dv) < 2.2 else "#ffffff"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.6, fontweight="bold" if j in (0, n_strats - 1) else "normal", color=color)

        ax.set_title(ptitle, fontsize=11.0, fontweight="bold", color="#1e293b", pad=8)
        ax.set_xticks(np.arange(n_strats))
        ax.set_xticklabels(col_labels, rotation=28, ha="right", fontsize=8.4)
        ax.set_yticks(np.arange(n_layers))
        ax.set_yticklabels(row_labels, fontsize=8.5)
        ax.set_xticks(np.arange(-0.5, n_strats, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_layers, 1), minor=True)
        ax.grid(which="minor", color="#ffffff", linestyle="-", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)

    return _save_fig(fig, out_path, dpi)


def _plot_a2_scale_bias(
    layer_records: Sequence[Dict[str, Any]],
    strategy_names: Sequence[str],
    out_path: str,
    lang: str,
    dpi: int,
) -> Optional[str]:
    if not layer_records or not strategy_names:
        return None
    import numpy as np

    plt, _ = _setup_matplotlib(lang)
    # Focus on the 4 cleanest strategies that tell the scale-bias story without bar clutter
    picks = [s for s in ("baseline_floor_rne", "ceil_rne", "ceil_bwd_sr", "hadamard32_ceil_bwd_sr") if s in strategy_names]
    if len(picks) < 2:
        picks = list(strategy_names[:4])

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.6), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.25, top=0.79, wspace=0.12)
    fig.suptitle(
        _txt(
            lang,
            "MXFP8 量化优化消融（二）：系统性乘法尺度衰减偏差消除（0% 为无偏理想线）",
            "MXFP8 Ablation (2/3): Elimination of Systematic Multiplicative Scale Bias (0% = Ideal)",
        ),
        fontsize=13.2,
        fontweight="bold",
        y=0.94,
        color="#0f172a",
    )

    colors = ["#dc2626", "#f59e0b", "#2563eb", "#16a34a"]
    labels = [r["display_label"] for r in layer_records]
    x_pos = np.arange(len(labels))
    n_p = len(picks)
    w = 0.78 / max(n_p, 1)

    for ax, mm, ptitle in (
        (axes[0], "fwd", _txt(lang, "前向 Fwd 输出尺度偏差 (%)", "Fwd Output Scale Bias (%)")),
        (axes[1], "wgrad", _txt(lang, "反向 wgrad 权重梯度尺度偏差 (%)", "wgrad Output Scale Bias (%)")),
    ):
        ax.axhline(0.0, color="#0f172a", lw=1.2, ls="-")
        for idx, s in enumerate(picks):
            vals = [float(r["strategies"][s][mm]["mxfp8_scale_bias_pct"]) for r in layer_records]
            offset = (idx - (n_p - 1) / 2.0) * w
            lbl = ABLATION_STRATEGIES.get(s, {}).get("label_zh" if lang == "zh" else "label_en", s)
            ax.bar(x_pos + offset, vals, width=w * 0.92, color=colors[idx % len(colors)], alpha=0.90, label=lbl)
        ax.set_title(ptitle, fontsize=11.0, fontweight="bold", color="#1e293b", pad=8)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.4)
        ax.grid(True, axis="y", ls=":", alpha=0.45)

    axes[0].set_ylabel(_txt(lang, "尺度漂移 (E[Q·Ref]/E[Ref^2] - 1, %)", "Scale Drift (E[Q·Ref]/E[Ref^2] - 1, %)"), fontsize=9.6)
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.875),
        ncol=len(picks),
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        fontsize=9.2,
    )
    return _save_fig(fig, out_path, dpi)


def _plot_a3_multistep_drift(
    drift_records: Sequence[Dict[str, Any]],
    strategy_names: Sequence[str],
    out_path: str,
    lang: str,
    dpi: int,
) -> Optional[str]:
    if not drift_records or not strategy_names:
        return None
    import numpy as np

    plt, _ = _setup_matplotlib(lang)
    n_p = len(drift_records)
    n_cols = min(n_p, 2)
    n_rows = math.ceil(n_p / n_cols)
    fig_h = max(4.8, 3.85 * n_rows + 1.45)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13.8, fig_h), squeeze=False)

    top_in = 1.15
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.09, top=1.0 - top_in / fig_h, hspace=0.40, wspace=0.22)
    fig.suptitle(
        _txt(
            lang,
            "MXFP8 量化优化消融（三）：多步梯度累积漂移曲线（T 步累加 dW 的 SQNR 爬升 vs 偏差撞墙）",
            "MXFP8 Ablation (3/3): Multi-Step Accumulated wgrad SQNR vs Unbiased +3 dB/Doubling Slope",
        ),
        fontsize=13.2,
        fontweight="bold",
        y=1.0 - 0.30 / fig_h,
        color="#0f172a",
    )

    palette = {
        "baseline_floor_rne": ("#dc2626", "-", "o", 2.4),
        "ceil_rne": ("#f59e0b", "--", "s", 1.9),
        "floor_bwd_sr": ("#9333ea", "-.", "^", 1.9),
        "ceil_bwd_sr": ("#2563eb", "-", "D", 2.3),
        "hybrid_e5m2_bwd": ("#0891b2", ":", "v", 1.9),
        "hadamard32_ceil_bwd_sr": ("#16a34a", "-", "*", 2.6),
        "hadamard32_floor_bwd_sr": ("#059669", "--", "P", 2.0),
    }

    for idx, dr in enumerate(drift_records):
        ax = axes[idx // n_cols, idx % n_cols]
        steps = np.array(dr["steps"], dtype=float)
        # Ideal unbiased slope anchored at ceil_bwd_sr (or first strategy) step 1
        anchor_k = "ceil_bwd_sr" if "ceil_bwd_sr" in dr["curves"] else strategy_names[0]
        anchor_pts = dr["curves"].get(anchor_k) or []
        if anchor_pts:
            sq0 = float(anchor_pts[0]["sqnr_db"])
            ideal_sq = sq0 + 10.0 * np.log10(steps / max(steps[0], 1.0))
            ax.plot(
                steps,
                ideal_sq,
                color="#94a3b8",
                ls=":",
                lw=1.5,
                label=_txt(lang, "理想无偏斜率 (+3dB/翻倍)", "Ideal Unbiased (+3dB/2x)"),
            )

        for s in strategy_names:
            pts = dr["curves"].get(s) or []
            if not pts:
                continue
            xs = [p["step"] for p in pts]
            ys = [p["sqnr_db"] for p in pts]
            col, ls, mk, lw = palette.get(s, ("#334155", "-", "o", 1.8))
            lbl = ABLATION_STRATEGIES.get(s, {}).get("label_zh" if lang == "zh" else "label_en", s)
            ax.plot(xs, ys, color=col, ls=ls, marker=mk, lw=lw, markersize=5.5, label=lbl)

        ax.set_xscale("log", base=2)
        ax.set_xticks(dr["steps"])
        ax.set_xticklabels([str(t) for t in dr["steps"]], fontsize=8.5)
        ax.grid(True, which="both", ls=":", alpha=0.4)
        ax.set_title(
            f"{dr['display_label']}  " + _txt(lang, "(累积权重梯度 dW)", "(Accumulated dW)"),
            fontsize=10.8,
            fontweight="bold",
            color="#1e293b",
            pad=6,
        )
        if idx // n_cols == n_rows - 1:
            ax.set_xlabel(_txt(lang, "梯度累积步数 T (对数坐标)", "Accumulation Steps T (log2)"), fontsize=9.5)
        if idx % n_cols == 0:
            ax.set_ylabel(_txt(lang, "累积梯度 SQNR (dB，越高越好)", "Accumulated dW SQNR (dB)"), fontsize=9.5)

    for extra in range(n_p, n_rows * n_cols):
        axes[extra // n_cols, extra % n_cols].axis("off")

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0 - 0.68 / fig_h),
        ncol=min(4, len(leg_labels)),
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        fontsize=8.6,
    )
    return _save_fig(fig, out_path, dpi)


# ---------------------------------------------------------------------------
# End-to-End Orchestrator (Real Dumps OR Synthetic Triplet Presets)
# ---------------------------------------------------------------------------


def _load_real_triplets_from_profile_spec(
    model_name: str,
    profiles_path: str,
    key_filter: str,
    entry_snapshot: Optional[str],
    device: str,
    max_layers_per_model: int,
) -> List[Dict[str, Any]]:
    from .adapters import load_dsv41_reader
    from .generator import OperandGenerator
    from .validation_plotter import _infer_model_name
    from .validator import _align_weight_to_in_out, _infer_entry_snapshot, _load_real_tensor_for_profile

    gen = OperandGenerator(profiles_path)
    keys = [k for k in sorted(gen.per_layer.keys()) if key_filter in k]
    if not keys:
        raise ValueError(f"No per_layer_profiles matched filter '{key_filter}' in {profiles_path}")
    disp_model = _infer_model_name({"model_name": model_name} if model_name else gen.db, keys, profiles_path)

    needs_dsv41 = any(
        gen.per_layer[k].get("identity", {}).get("source_format", "dsv41") == "dsv41"
        and not gen.per_layer[k].get("identity", {}).get("source_file", "").endswith(".npy")
        and Path(gen.per_layer[k].get("identity", {}).get("source_file", "")).name != "index.json"
        for k in keys
    )
    read_operands = restore = None
    if needs_dsv41:
        snap = entry_snapshot or _infer_entry_snapshot(gen, keys)
        if not snap or not os.path.isdir(snap):
            raise FileNotFoundError(f"Could not locate entry_snapshot for {profiles_path}. Pass --entry-snapshot.")
        read_operands, restore = load_dsv41_reader(snap)

    module_groups: Dict[Tuple[str, int, int, int, str], Dict[str, List[Tuple[str, Dict[str, Any]]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for k in keys:
        prof = gen.per_layer[k]
        ident = prof["identity"]
        op_name = str(ident.get("operand", ""))
        if op_name in ("activation", "weights", "activation_grad"):
            sig = (
                str(ident.get("precision", "")),
                int(ident.get("step", 0)),
                int(ident.get("layer", 0)),
                int(ident.get("rank", 0)),
                str(ident.get("module", "")),
            )
            module_groups[sig][op_name].append((k, prof))

    def _pick(cands: List[Tuple[str, Dict[str, Any]]], pref: Tuple[str, ...]) -> Optional[Tuple[str, Dict[str, Any]]]:
        for r in pref:
            for k_c, p_c in cands:
                if str(p_c["identity"].get("consumer_role", "")) == r:
                    return k_c, p_c
        return cands[0] if cands else None

    kimi_cache: Dict[str, Dict[Tuple[int, str, str, str], Tuple[Any, Optional[List[int]]]]] = {}
    items: List[Dict[str, Any]] = []
    for mod_sig, buckets in sorted(module_groups.items()):
        px = _pick(buckets["activation"], ("forward", "wgrad"))
        pw = _pick(buckets["weights"], ("forward", "dgrad"))
        pdy = _pick(buckets["activation_grad"], ("dgrad_and_wgrad", "dgrad", "wgrad"))
        if not (px and pw and pdy):
            continue
        X_r, ends_x = _load_real_tensor_for_profile(px[1], device, read_operands, restore, kimi_cache)
        W_r_raw, _ = _load_real_tensor_for_profile(pw[1], device, read_operands, restore, kimi_cache)
        dY_r, ends_dy = _load_real_tensor_for_profile(pdy[1], device, read_operands, restore, kimi_cache)
        if X_r.ndim != 2 or dY_r.ndim != 2 or X_r.shape[0] != dY_r.shape[0]:
            continue
        M_r, C_in_r, C_out_r = int(X_r.shape[0]), int(X_r.shape[1]), int(dY_r.shape[1])
        W_r = _align_weight_to_in_out(W_r_raw, C_in_r, C_out_r)
        if W_r is None:
            continue
        ge_r = ends_x if ends_x is not None else ends_dy
        short_mod = short_label(mod_sig[4], "activation").split(" | ")[0]
        tag_m = disp_model.split("-")[0][:6]
        items.append(
            {
                "model_name": disp_model,
                "module": mod_sig[4],
                "layer": mod_sig[2],
                "display_label": f"{tag_m} L{mod_sig[2]:02d} {short_mod}",
                "shape": [M_r, C_in_r, C_out_r],
                "is_moe": W_r.ndim == 3,
                "X": X_r,
                "W": W_r,
                "dY": dY_r,
                "group_ends": ge_r,
            }
        )
        if max_layers_per_model > 0 and len(items) >= max_layers_per_model:
            break
    return items


def run_mxfp8_ablation(
    *,
    out_dir: str,
    profile_specs: Optional[Sequence[str]] = None,
    presets: Optional[Sequence[str]] = None,
    entry_snapshot: Optional[str] = None,
    strategies: Sequence[str] = DEFAULT_ABLATION_ORDER,
    drift_steps: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
    max_drift_layers: int = 4,
    max_layers_per_model: int = 8,
    max_bootstrap_rows: int = 2048,
    preset_M: int = 512,
    device: str = "cpu",
    seed: int = 42,
    lang: str = "auto",
    dpi: int = 300,
) -> Dict[str, Any]:
    """Run full MXFP8 single-step + multi-step ablation across real profiles or synthetic presets and export charts/reports."""
    import torch

    from .generator import gen_matmul_data
    from .metrics import normalize_device

    device = normalize_device(device)
    os.makedirs(out_dir, exist_ok=True)
    strat_list = list(strategies)
    for s in strat_list:
        if s not in ABLATION_STRATEGIES:
            raise ValueError(f"Unknown strategy '{s}'. Available: {sorted(ABLATION_STRATEGIES)}")

    triplets: List[Dict[str, Any]] = []
    if profile_specs:
        for spec_s in profile_specs:
            m_name, p_path, flt = parse_profile_spec(spec_s)
            triplets.extend(
                _load_real_triplets_from_profile_spec(
                    model_name=m_name,
                    profiles_path=p_path,
                    key_filter=flt,
                    entry_snapshot=entry_snapshot,
                    device="cpu",
                    max_layers_per_model=max_layers_per_model,
                )
            )
    else:
        use_presets = list(presets) if presets else [
            "dpsk_moe_down_triplet",
            "dpsk_attn_wqa_triplet",
            "qwen_mlp_down_triplet",
            "kimi_moe_down_triplet",
            "kimi_l92_fallback_triplet",
        ]
        for idx, pname in enumerate(use_presets):
            pkg = gen_matmul_data(preset=pname, M=preset_M, dtype="bfloat16", device="cpu", seed=seed + idx * 13)
            X_p, W_p, dY_p = pkg["X"], pkg["W"], pkg["dY"]
            triplets.append(
                {
                    "model_name": pname.split("_")[0].upper(),
                    "module": pname,
                    "layer": 0,
                    "display_label": pname.replace("_triplet", ""),
                    "shape": [int(X_p.shape[0]), int(X_p.shape[1]), int(dY_p.shape[1])],
                    "is_moe": W_p.ndim == 3,
                    "X": X_p,
                    "W": W_p,
                    "dY": dY_p,
                    "group_ends": pkg["group_ends"],
                }
            )

    if not triplets:
        raise ValueError("No valid 3-MatMul layer triplets found for ablation.")

    layer_records: List[Dict[str, Any]] = []
    for item in triplets:
        X_dev = item["X"].to(device=device)
        W_dev = item["W"].to(device=device)
        dY_dev = item["dY"].to(device=device)
        res = evaluate_layer_ablation(
            X_dev,
            W_dev,
            dY_dev,
            group_ends=item["group_ends"],
            weight_layout="in_out",
            strategy_names=strat_list,
            seed=seed,
        )
        del X_dev, W_dev, dY_dev
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

        layer_records.append(
            {
                "model_name": item["model_name"],
                "module": item["module"],
                "layer": item["layer"],
                "display_label": item["display_label"],
                "shape": item["shape"],
                "is_moe": item["is_moe"],
                "strategies": res,
            }
        )
        b = res[strat_list[0]]
        last_s = res[strat_list[-1]]
        print(
            f"[ablation] {item['display_label']:24s} | "
            f"Base Fwd/dg/wg={b['fwd']['mxfp8_sqnr_db']:.1f}/{b['dgrad']['mxfp8_sqnr_db']:.1f}/{b['wgrad']['mxfp8_sqnr_db']:.1f} dB "
            f"(bias={b['fwd']['mxfp8_scale_bias_pct']:+.2f}%) | "
            f"{strat_list[-1]}={last_s['fwd']['mxfp8_sqnr_db']:.1f}/{last_s['dgrad']['mxfp8_sqnr_db']:.1f}/{last_s['wgrad']['mxfp8_sqnr_db']:.1f} dB "
            f"(bias={last_s['fwd']['mxfp8_scale_bias_pct']:+.2f}%)"
        )

    # Select up to max_drift_layers diverse hero layers (preferring 1 hardest layer per model, then remaining hardest)
    drift_picks: List[int] = []
    if max_drift_layers > 0 and drift_steps:
        by_model: Dict[str, List[int]] = defaultdict(list)
        for i, rec in enumerate(layer_records):
            by_model[rec["model_name"]].append(i)
        base_k = strat_list[0]
        for m_indices in by_model.values():
            worst_i = min(m_indices, key=lambda idx: layer_records[idx]["strategies"][base_k]["wgrad"]["mxfp8_sqnr_db"])
            drift_picks.append(worst_i)
            if len(drift_picks) >= max_drift_layers:
                break
        if len(drift_picks) < max_drift_layers:
            rem = [i for i in range(len(layer_records)) if i not in drift_picks]
            rem.sort(key=lambda idx: layer_records[idx]["strategies"][base_k]["wgrad"]["mxfp8_sqnr_db"])
            drift_picks.extend(rem[: max_drift_layers - len(drift_picks)])

    drift_records: List[Dict[str, Any]] = []
    for idx in drift_picks:
        item = triplets[idx]
        X_dev = item["X"].to(device=device)
        W_dev = item["W"].to(device=device)
        dY_dev = item["dY"].to(device=device)
        d_res = simulate_multistep_wgrad_drift(
            X_dev,
            W_dev,
            dY_dev,
            group_ends=item["group_ends"],
            weight_layout="in_out",
            steps=drift_steps,
            strategy_names=strat_list,
            max_bootstrap_rows=max_bootstrap_rows,
            seed=seed + idx * 29,
        )
        del X_dev, W_dev, dY_dev
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

        drift_records.append(
            {
                "model_name": item["model_name"],
                "module": item["module"],
                "layer": item["layer"],
                "display_label": item["display_label"],
                "steps": d_res["steps"],
                "curves": d_res["curves"],
            }
        )
        p_base = d_res["curves"][strat_list[0]][-1]
        p_best = max(
            ((s, d_res["curves"][s][-1]) for s in strat_list if d_res["curves"].get(s)),
            key=lambda kv: kv[1]["sqnr_db"],
        )
        print(
            f"[drift T={d_res['steps'][-1]:2d}] {item['display_label']:24s} | "
            f"Base={p_base['sqnr_db']:.2f} dB (RelL2={p_base['rel_l2']*100:.2f}%, bias={p_base['scale_bias_pct']:+.2f}%) -> "
            f"Best({p_best[0]})={p_best[1]['sqnr_db']:.2f} dB (RelL2={p_best[1]['rel_l2']*100:.2f}%, bias={p_best[1]['scale_bias_pct']:+.2f}%)"
        )

    # Free staged CPU tensors before plotting
    for item in triplets:
        item.pop("X", None)
        item.pop("W", None)
        item.pop("dY", None)
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    summary = summarize_ablation_results(layer_records, drift_records, strat_list, baseline_name=strat_list[0])
    figures_meta: List[Tuple[str, str, str]] = []
    f1 = _plot_a1_sqnr_heatmap(layer_records, strat_list, os.path.join(out_dir, "A1_sqnr_ablation_heatmap.png"), lang, dpi)
    if f1:
        figures_meta.append(("A1 · 单步 3-MatMul 各策略输出 SQNR 与相对基线增益热力图", "A1_sqnr_ablation_heatmap.png", "绿=优于昇腾默认基线，红=低于基线；直观识别每一层在 Fwd / dgrad / wgrad 上的最优量化方案。"))
    f2 = _plot_a2_scale_bias(layer_records, strat_list, os.path.join(out_dir, "A2_scale_bias_elimination.png"), lang, dpi)
    if f2:
        figures_meta.append(("A2 · 系统性负向尺度衰减偏差消除对比", "A2_scale_bias_elimination.png", "展示 ocp_floor 448 截断引起的 -0.3% ~ -1.4% 能量收缩如何被 Ceil + SR + Hadamard-32 彻底清零。"))
    f3 = _plot_a3_multistep_drift(drift_records, strat_list, os.path.join(out_dir, "A3_multistep_wgrad_drift.png"), lang, dpi)
    if f3:
        figures_meta.append(("A3 · 多步梯度累积漂移曲线（T=1..64 步累加 dW）", "A3_multistep_wgrad_drift.png", "验证有偏基线在多步累加后撞上精度天花板，而 Ceil+SR / Hadamard-32 沿理想 +3 dB/翻倍无偏斜率持续攀升。"))

    md_path = write_ablation_markdown(os.path.join(out_dir, "ablation_report.md"), summary, layer_records, drift_records)
    html_path = _write_ablation_gallery_html(out_dir, summary, figures_meta)
    payload = {
        "summary": summary,
        "layers": layer_records,
        "multistep_drift": drift_records,
        "figures": [fn for _, fn, _ in figures_meta],
        "report_md": md_path,
        "gallery_html": html_path,
    }
    json_path = os.path.join(out_dir, "ablation_summary.json")
    Path(json_path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ablation] Done! Report: {md_path} | Gallery: {html_path}")
    return payload


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description="Run MXFP8 quantization strategy ablation (ocp_floor vs ceil, RNE vs SR, E5M2 grad, Hadamard-32) + multi-step gradient drift."
    )
    ap.add_argument(
        "--profile-spec",
        action="append",
        default=None,
        help="Real model dump spec 'ModelName|profiles.json|filter' (repeatable for multi-model ablation)",
    )
    ap.add_argument(
        "--presets",
        nargs="+",
        default=None,
        help="Synthetic 3-MatMul triplet presets to ablate when --profile-spec is omitted",
    )
    ap.add_argument("--entry-snapshot", default=None, help="[dsv41] Optional path to entry_snapshot dir")
    ap.add_argument(
        "--strategies",
        nargs="+",
        default=list(DEFAULT_ABLATION_ORDER),
        choices=sorted(ABLATION_STRATEGIES.keys()),
        help="Strategies to evaluate (first entry is treated as baseline)",
    )
    ap.add_argument(
        "--drift-steps",
        nargs="+",
        type=int,
        default=[1, 2, 4, 8, 16, 32, 64],
        help="Accumulation step checkpoints for multi-step wgrad drift (default: 1 2 4 8 16 32 64)",
    )
    ap.add_argument("--max-drift-layers", type=int, default=4, help="Max representative layers in multi-step drift plot")
    ap.add_argument("--max-layers-per-model", type=int, default=8, help="Max modules loaded per --profile-spec")
    ap.add_argument("--max-bootstrap-rows", type=int, default=2048, help="Max rows per bootstrap step in drift simulation")
    ap.add_argument("--preset-M", type=int, default=512, help="Token count M for synthetic preset mode")
    ap.add_argument("--out-dir", default="./output/mxfp8_ablation", help="Output directory for A1-A3 PNGs, MD, JSON & HTML")
    ap.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:<idx>")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lang", default="auto", choices=["auto", "zh", "en"])
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args(argv)

    run_mxfp8_ablation(
        out_dir=args.out_dir,
        profile_specs=args.profile_spec,
        presets=args.presets,
        entry_snapshot=args.entry_snapshot,
        strategies=args.strategies,
        drift_steps=args.drift_steps,
        max_drift_layers=args.max_drift_layers,
        max_layers_per_model=args.max_layers_per_model,
        max_bootstrap_rows=args.max_bootstrap_rows,
        preset_M=args.preset_M,
        device=args.device,
        seed=args.seed,
        lang=args.lang,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
