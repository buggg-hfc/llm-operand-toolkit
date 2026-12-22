"""Presentation-ready visualization & numeric table exporter for DeepSeek (and general LLM) operand analysis.

Generates:
  1. Structured CSV numeric tables (``tables/*.csv``) ready for Excel / PPT / Feishu / Notion.
  2. Tier 1 (from ``profiles.json``, ~5s, no PyTorch needed): 9 high-DPI (300 DPI) analytical PNG figures
     covering global magnitude & exponent spectrum, kurtosis-vs-skewness quadrant, directional column/row
     outliers, empirical tail CCDF vs Gaussian, bidirectional MXFP8 SQNR & block-32 Crest, E8M0 shared
     exponent scales & FP8-grid weights, layer-wise depth profiles, training-step evolution, and MoE routing.
  3. Tier 2 (optional ``--raw-root``, loads representative raw ``.pt`` dumps): 4 X-ray microscope PNG figures
     showing real 2D tensor outlier heatmaps (max-abs pooled so single outlier columns never blur away),
     per-channel/per-row curves, extreme block-32 MXFP8 quantization anatomy, and BF16 vs MXFP8 overlays.
  4. Offline presentation gallery (``report_gallery.html``) and slide talking points (``presentation_notes.md``).
"""

from __future__ import annotations

import argparse
import csv
import glob
import html
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .universal_stats import (
    build_empirical_pdf_bins,
    compute_universal_stats,
    gaussian_pareto_energy_share,
    render_glossary_html_section,
    render_glossary_markdown,
)

# ---------------------------------------------------------------------------
# Constants, naming helpers & pure-Python data extraction (testable without matplotlib)
# ---------------------------------------------------------------------------

ROLE_PRIORITY: Dict[str, int] = {
    "forward": 0,
    "dgrad_and_wgrad": 0,
    "dgrad": 1,
    "wgrad": 2,
}

OPERAND_COLORS: Dict[str, str] = {
    "activation": "#2563eb",         # Royal Blue
    "output_activation": "#0284c7",  # Sky Blue
    "activation_grad": "#dc2626",    # Crimson Red
    "input_grad": "#f97316",         # Orange
    "weight_grad": "#9333ea",        # Purple
    "weights": "#059669",            # Emerald Green
    "other": "#7c3aed",              # Violet
}

MODULE_SHORT: Dict[str, str] = {
    "attn.wq_a": "wq_a",
    "attn.wq_b": "wq_b",
    "ffn.experts.gate_up_proj": "moe.gate_up",
    "ffn.experts.down_proj": "moe.down",
    "self_attn.q_proj": "q_proj",
    "self_attn.k_proj": "k_proj",
    "self_attn.v_proj": "v_proj",
    "self_attn.o_proj": "o_proj",
    "mlp.gate_proj": "mlp.gate",
    "mlp.up_proj": "mlp.up",
    "mlp.down_proj": "mlp.down",
}

OPERAND_SHORT: Dict[str, str] = {
    "activation": "act",
    "activation_grad": "grad",
    "weights": "wt",
    "output_activation": "out_act",
    "input_grad": "in_grad",
    "weight_grad": "wt_grad",
}


def short_label(module: str, operand: str) -> str:
    """Compact, readable ``module | operand`` label for chart axes."""
    m = MODULE_SHORT.get(module, module)
    o = OPERAND_SHORT.get(operand, operand)
    return f"{m} | {o}"


def _select_plot_rows(rows: Sequence[Dict[str, Any]], max_rows: int = 24) -> List[Dict[str, Any]]:
    """Keep all rows when compact (<= max_rows); for large captures (e.g. Qwen 60 tensors), keep core A/W/dY + top-risk extras."""
    if len(rows) <= max_rows:
        return list(rows)
    core_ops = {"activation", "activation_grad", "weights"}
    core = [r for r in rows if r["operand"] in core_ops]
    extras = [r for r in rows if r["operand"] not in core_ops and r["mxfp8_min_sqnr_db"] > 0]
    extras_sorted = sorted(extras, key=lambda r: r["mxfp8_min_sqnr_db"])
    budget = max(0, max_rows - len(core))
    return core + extras_sorted[:budget]


def _pick_diverse_archetypes(
    rows: Sequence[Dict[str, Any]],
    preferred: Sequence[Tuple[str, str, str, str]],
    n: int = 5,
    require_field: Optional[str] = None,
) -> List[Tuple[Dict[str, Any], str, str]]:
    """Select up to ``n`` representative ``(row, color, title)`` tuples across any model architecture."""
    palette = ["#2563eb", "#0284c7", "#dc2626", "#ea580c", "#059669", "#9333ea"]

    def _has_data(r: Dict[str, Any]) -> bool:
        if require_field == "exp_hist":
            return bool((r["_prof"].get("global") or {}).get("exp_hist"))
        if require_field == "e8m0_hist":
            return bool((r["_prof"].get("mxfp8_axis_neg1") or {}).get("e8m0_hist"))
        return True

    valid = [r for r in rows if _has_data(r)]
    if not valid:
        return []

    picked: List[Tuple[Dict[str, Any], str, str]] = []
    seen: set[Tuple[str, str]] = set()
    for mod, op, col, lbl in preferred:
        hit = next((r for r in valid if r["module"] == mod and r["operand"] == op), None)
        if hit is not None and (hit["module"], hit["operand"]) not in seen:
            picked.append((hit, col, lbl))
            seen.add((hit["module"], hit["operand"]))
            if len(picked) >= n:
                return picked

    # Model-agnostic diverse fallback for Qwen, Kimi-K3, and custom architectures
    acts = [r for r in valid if r["operand"] == "activation"]
    grads = [r for r in valid if r["operand"] == "activation_grad"]
    wts = [r for r in valid if r["operand"] == "weights"]
    others = [r for r in valid if r["operand"] not in {"activation", "activation_grad", "weights"}]

    candidates: List[Dict[str, Any]] = []
    if acts:
        candidates.append(max(acts, key=lambda r: r["excess_kurtosis"]))
        candidates.append(max(acts, key=lambda r: r["chan_absmax_max_over_med"]))
    if grads:
        candidates.append(min(grads, key=lambda r: r["mxfp8_min_sqnr_db"]))
        candidates.append(max(grads, key=lambda r: r["excess_kurtosis"]))
    if wts:
        candidates.append(min(wts, key=lambda r: r["mxfp8_min_sqnr_db"]))
    candidates.extend(sorted(others, key=lambda r: r["mxfp8_min_sqnr_db"]))
    candidates.extend(sorted(valid, key=lambda r: -r["excess_kurtosis"]))

    for r in candidates:
        key = (r["module"], r["operand"])
        if key in seen:
            continue
        col = OPERAND_COLORS.get(r["operand"], palette[len(picked) % len(palette)])
        # Avoid duplicate color if already used by another pick
        used_cols = {c for _, c, _ in picked}
        if col in used_cols:
            col = next((c for c in palette if c not in used_cols), col)
        picked.append((r, col, r["label"]))
        seen.add(key)
        if len(picked) >= n:
            break
    return picked


def parse_step_num(step_val: Any) -> int:
    if isinstance(step_val, int):
        return step_val
    return int(str(step_val).replace("step_", ""))


def _parse_layer_int(layer_val: Any) -> Optional[int]:
    if isinstance(layer_val, int):
        return layer_val
    s = str(layer_val).replace("layer_", "")
    return int(s) if s.isdigit() else None


def _extract_flat_record(key: str, prof: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten one profile entry (compatible with both v2 and v3 schemas) into a tabular dict."""
    ident = prof.get("identity", {})
    g = prof.get("global", {})
    st = prof.get("structure", {})
    bf = prof.get("bf16_metrics") or {}
    m1 = prof.get("mxfp8_axis_neg1") or {}
    m2 = prof.get("mxfp8_axis_neg2") or {}
    c1 = m1.get("crest_p50_p90_p99_max") or [0.0, 0.0, 0.0, 0.0]
    c2 = m2.get("crest_p50_p90_p99_max") or [0.0, 0.0, 0.0, 0.0]
    dr1 = m1.get("intra_dr_bits_p50_p90_p99_max") or [0.0, 0.0, 0.0, 0.0]
    dr2 = m2.get("intra_dr_bits_p50_p90_p99_max") or [0.0, 0.0, 0.0, 0.0]
    grid = prof.get("fp8_grid_init") or {}
    moe = prof.get("moe") or {}
    exp_span = g.get("exp_span") or [0, 0]
    e8_1 = m1.get("e8m0_span") or [0, 0]
    e8_2 = m2.get("e8m0_span") or [0, 0]

    rms = float(g.get("rms", 0.0))
    absmax = float(g.get("absmax", 0.0))
    sqnr1 = float(m1.get("sqnr_db", 0.0))
    sqnr2 = float(m2.get("sqnr_db", 0.0))
    module = str(ident.get("module", "unknown"))
    operand = str(ident.get("operand", "unknown"))

    return {
        "key": key,
        "label": short_label(module, operand),
        "precision": str(ident.get("precision", "unknown")),
        "step": parse_step_num(ident.get("step", 0)),
        "layer": str(ident.get("layer", "all")),
        "rank": str(ident.get("rank", "all")),
        "module": module,
        "operand": operand,
        "role": str(ident.get("consumer_role", "forward")),
        "shape": str(prof.get("canonical_shape", [])),
        "rms": rms,
        "absmax": absmax,
        "absmax_over_rms": round(absmax / max(rms, 1e-12), 2),
        "mean": float(g.get("mean", 0.0)),
        "std": float(g.get("std", 0.0)),
        "skewness": float(g.get("skewness", 0.0)),
        "excess_kurtosis": float(g.get("excess_kurtosis", 0.0)),
        "exact_zero_pct": round(float(g.get("exact_zero_ratio", 0.0)) * 100.0, 4),
        "zero_row_pct": round(float(g.get("zero_row_ratio", 0.0)) * 100.0, 4),
        "zero_col_pct": round(float(g.get("zero_col_ratio", 0.0)) * 100.0, 4),
        "outlier_6sigma_pct": round(float(g.get("outlier_6sigma_ratio", 0.0)) * 100.0, 5),
        "exp_min": int(exp_span[0]),
        "exp_max": int(exp_span[1]),
        "exp_width_bits": int(exp_span[1]) - int(exp_span[0]),
        "chan_absmax_max_over_med": float(st.get("chan_absmax_max_over_med", 1.0)),
        "chan_rms_max_over_med": float(st.get("chan_rms_max_over_med", 1.0)),
        "row_rms_max_over_med": float(st.get("row_rms_max_over_med", 1.0)),
        "row0_scale_ratio": float(st.get("row0_scale_ratio", 1.0)),
        "bf16_sqnr_db": float(bf.get("sqnr_db", 0.0)),
        "mxfp8_sqnr_neg1_db": sqnr1,
        "mxfp8_sqnr_neg2_db": sqnr2,
        "mxfp8_min_sqnr_db": min(sqnr1, sqnr2),
        "crest_p99_neg1": float(c1[2]),
        "crest_p99_neg2": float(c2[2]),
        "crest_p99_max": max(float(c1[2]), float(c2[2])),
        "intra_dr_p99_neg1": float(dr1[2]),
        "intra_dr_p99_neg2": float(dr2[2]),
        "zero_flush_neg1_pct": round(float(m1.get("zero_flush_rate", 0.0)) * 100.0, 5),
        "zero_flush_neg2_pct": round(float(m2.get("zero_flush_rate", 0.0)) * 100.0, 5),
        "clip_neg1_pct": round(float(m1.get("clipped_rate", 0.0)) * 100.0, 5),
        "clip_neg2_pct": round(float(m2.get("clipped_rate", 0.0)) * 100.0, 5),
        "e8m0_min_neg1": int(e8_1[0]),
        "e8m0_max_neg1": int(e8_1[1]),
        "e8m0_min_neg2": int(e8_2[0]),
        "e8m0_max_neg2": int(e8_2[1]),
        "fp8_grid_enabled": bool(grid.get("enabled", False)),
        "fp8_grid_moved_pct": round(float(grid.get("moved_ratio", 1.0)) * 100.0, 3),
        "moe_imbalance": float(moe.get("mean_imbalance_max_over_mean", moe.get("imbalance_max_over_mean", 0.0))),
        "moe_non32_pct": round(float(moe.get("non_mult32_rate", 0.0)) * 100.0, 2),
        "moe_non64_pct": round(float(moe.get("non_mult64_rate", 0.0)) * 100.0, 2),
        "moe_zero_grp_pct": round(float(moe.get("zero_len_rate", 0.0)) * 100.0, 2),
        "tags": ",".join(prof.get("distribution_tags") or []),
        "_prof": prof,
    }


def dedup_primary_roles(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep one primary record per ``(precision, step, layer, module, operand)`` to avoid BF16 forward/wgrad duplicates."""
    best: Dict[Tuple[str, int, str, str, str], Dict[str, Any]] = {}
    for r in records:
        k = (r["precision"], r["step"], r["layer"], r["module"], r["operand"])
        if k not in best or ROLE_PRIORITY.get(r["role"], 9) < ROLE_PRIORITY.get(best[k]["role"], 9):
            best[k] = r
    order_op = {"activation": 0, "activation_grad": 1, "weights": 2}
    return sorted(best.values(), key=lambda x: (x["precision"], x["step"], order_op.get(x["operand"], 9), x["module"]))


def compute_empirical_tail_ccdf(
    prof: Dict[str, Any],
    t_grid: Optional[Sequence[float]] = None,
) -> Dict[str, List[float]]:
    """Compute positive/negative/two-sided tail probabilities ``P(X/RMS > t)`` & ``P(X/RMS < -t)`` from ``q_grid_core``."""
    gm = prof.get("generative_model") or {}
    probs = gm.get("q_grid_core") or []
    quants = gm.get("global_core_quantiles") or []
    rms = max(float((prof.get("global") or {}).get("rms", 0.0)), 1e-12)
    if not probs or len(probs) != len(quants) or len(probs) < 3:
        return {"t": [], "pos_tail": [], "neg_tail": [], "abs_tail": [], "gauss_one_sided": [], "gauss_two_sided": []}

    q_norm = [float(v) / rms for v in quants]
    max_t = min(max(abs(q_norm[0]), abs(q_norm[-1]), 1.0), 80.0)
    if t_grid is None:
        # Log-spaced grid from 0.25 up to max_t
        n_pts = 80
        lo, hi = math.log10(0.25), math.log10(max(max_t, 5.0))
        t_vals = [10.0 ** (lo + (hi - lo) * i / (n_pts - 1)) for i in range(n_pts)]
    else:
        t_vals = [float(v) for v in t_grid]

    def _cdf_at(x_val: float) -> float:
        if x_val <= q_norm[0]:
            return 0.0
        if x_val >= q_norm[-1]:
            return 1.0
        # Binary search in monotone q_norm
        lo_i, hi_i = 0, len(q_norm) - 1
        while lo_i + 1 < hi_i:
            mid = (lo_i + hi_i) // 2
            if q_norm[mid] <= x_val:
                lo_i = mid
            else:
                hi_i = mid
        span = q_norm[hi_i] - q_norm[lo_i]
        if span <= 1e-15:
            return float(probs[hi_i])
        frac = (x_val - q_norm[lo_i]) / span
        return float(probs[lo_i] + frac * (probs[hi_i] - probs[lo_i]))

    pos_tail: List[float] = []
    neg_tail: List[float] = []
    abs_tail: List[float] = []
    g_one: List[float] = []
    g_two: List[float] = []
    for t in t_vals:
        p_pos = max(0.0, 1.0 - _cdf_at(t))
        p_neg = max(0.0, _cdf_at(-t))
        pos_tail.append(p_pos)
        neg_tail.append(p_neg)
        abs_tail.append(min(1.0, p_pos + p_neg))
        g1 = 0.5 * math.erfc(t / math.sqrt(2.0))
        g_one.append(g1)
        g_two.append(min(1.0, 2.0 * g1))

    return {
        "t": t_vals,
        "pos_tail": pos_tail,
        "neg_tail": neg_tail,
        "abs_tail": abs_tail,
        "gauss_one_sided": g_one,
        "gauss_two_sided": g_two,
    }


def collect_layerwise_records(
    db: Dict[str, Any],
    precision: str,
    step: int,
) -> List[Dict[str, Any]]:
    """Collect per-layer records (preferring ``layer_rank_all_profiles``; falling back to averaging ``per_layer_profiles``)."""
    lr_store = db.get("layer_rank_all_profiles") or {}
    raw_rows: List[Dict[str, Any]] = []
    if lr_store:
        for k, v in lr_store.items():
            rec = _extract_flat_record(k, v)
            if rec["precision"] == precision and rec["step"] == step and rec["layer"] != "all":
                raw_rows.append(rec)
        if raw_rows:
            return dedup_primary_roles(raw_rows)

    # Fallback: average per_layer_profiles across ranks for each (layer, module, operand, role)
    pl_store = db.get("per_layer_profiles") or {}
    buckets: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for k, v in pl_store.items():
        rec = _extract_flat_record(k, v)
        if rec["precision"] == precision and rec["step"] == step and rec["layer"] != "all":
            buckets[(rec["layer"], rec["module"], rec["operand"], rec["role"])].append(rec)

    averaged: List[Dict[str, Any]] = []
    num_fields = [
        "rms", "absmax", "absmax_over_rms", "skewness", "excess_kurtosis", "exact_zero_pct",
        "zero_row_pct", "chan_absmax_max_over_med", "row_rms_max_over_med", "bf16_sqnr_db",
        "mxfp8_sqnr_neg1_db", "mxfp8_sqnr_neg2_db", "mxfp8_min_sqnr_db", "crest_p99_neg1",
        "crest_p99_neg2", "crest_p99_max", "zero_flush_neg1_pct", "zero_flush_neg2_pct",
        "clip_neg1_pct", "clip_neg2_pct", "moe_imbalance",
    ]
    for _, grp in sorted(buckets.items()):
        base = dict(grp[0])
        base["rank"] = "all" if len(grp) > 1 else grp[0]["rank"]
        for nf in num_fields:
            base[nf] = round(sum(float(g[nf]) for g in grp) / len(grp), 6)
        averaged.append(base)
    return dedup_primary_roles(averaged)


def collect_moe_routing_stats(db: Dict[str, Any], precision: str) -> Dict[str, Any]:
    """Extract MoE expert token-length distributions, per-step and per-layer imbalance & alignment rates."""
    agg = db.get("aggregated_profiles") or {}
    per_layer = db.get("per_layer_profiles") or {}

    by_step: Dict[int, Dict[str, Any]] = {}
    for k, v in agg.items():
        ident = v.get("identity") or {}
        if ident.get("precision") != precision or not v.get("moe"):
            continue
        if ident.get("operand") != "activation" or ident.get("consumer_role") != "forward":
            continue
        step = parse_step_num(ident.get("step", 0))
        if step not in by_step:
            m = v["moe"]
            by_step[step] = {
                "step": step,
                "num_groups": int(m.get("num_groups", 4)),
                "imbalance": float(m.get("mean_imbalance_max_over_mean", 0.0)),
                "capacity_tail": float(m.get("mean_capacity_tail", 0.0)),
                "non32_pct": round(float(m.get("non_mult32_rate", 0.0)) * 100.0, 2),
                "non64_pct": round(float(m.get("non_mult64_rate", 0.0)) * 100.0, 2),
                "zero_grp_pct": round(float(m.get("zero_len_rate", 0.0)) * 100.0, 2),
                "quantiles": m.get("pooled_group_lengths_quantiles") or [],
                "num_ranks": len(v.get("aggregated_from_ranks") or []),
                "num_layers": len(v.get("aggregated_from_layers") or []),
            }

    # Detailed raw expert lengths from per_layer_profiles (deduplicated to down_proj activation forward)
    all_lengths: List[int] = []
    by_layer_imbal: Dict[int, List[float]] = defaultdict(list)
    by_layer_zero: Dict[int, List[float]] = defaultdict(list)
    by_rank_tokens: Dict[int, List[int]] = defaultdict(list)

    seen_lrs = set()
    for _, v in per_layer.items():
        ident = v.get("identity") or {}
        moe = v.get("moe")
        if ident.get("precision") != precision or not moe or "group_lengths" not in moe:
            continue
        if ident.get("operand") != "activation" or ident.get("consumer_role") != "forward":
            continue
        sig = (parse_step_num(ident.get("step", 0)), int(ident.get("layer", 0)), int(ident.get("rank", 0)))
        if sig in seen_lrs:
            continue
        seen_lrs.add(sig)
        gl = [int(x) for x in moe["group_lengths"]]
        all_lengths.extend(gl)
        by_layer_imbal[sig[1]].append(float(moe.get("imbalance_max_over_mean", 1.0)))
        by_layer_zero[sig[1]].append(sum(1 for x in gl if x == 0) / max(len(gl), 1) * 100.0)
        by_rank_tokens[sig[2]].append(sum(gl))

    layer_summary = [
        {
            "layer": lyr,
            "mean_imbalance": round(sum(vals) / len(vals), 3),
            "zero_grp_pct": round(sum(by_layer_zero[lyr]) / max(len(by_layer_zero[lyr]), 1), 2),
        }
        for lyr, vals in sorted(by_layer_imbal.items())
    ]
    return {
        "by_step": [by_step[s] for s in sorted(by_step.keys())],
        "all_lengths": all_lengths,
        "layer_summary": layer_summary,
        "by_rank_mean_tokens": {r: round(sum(v) / len(v), 1) for r, v in sorted(by_rank_tokens.items())},
    }


def _write_csv(path: str, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def export_numeric_tables(
    db: Dict[str, Any],
    out_dir: str,
    precision: str = "bf16",
    step: int = 30,
) -> Dict[str, str]:
    """Export all structured CSV numeric tables into ``<out_dir>/tables/`` (pure Python, no matplotlib)."""
    tdir = os.path.join(out_dir, "tables")
    os.makedirs(tdir, exist_ok=True)
    paths: Dict[str, str] = {}

    agg = db.get("aggregated_profiles") or {}
    all_agg = [_extract_flat_record(k, v) for k, v in sorted(agg.items())]

    # 0. Universal statistical & EDA metrics (model-agnostic)
    target_univ_rows = dedup_primary_roles([r for r in all_agg if r["precision"] == precision and r["step"] == step])
    if not target_univ_rows:
        target_univ_rows = dedup_primary_roles(all_agg)
    univ_export: List[Dict[str, Any]] = []
    for r in target_univ_rows:
        u = compute_universal_stats(r["_prof"])
        univ_export.append(
            {
                "label": r["label"],
                "module": r["module"],
                "operand": r["operand"],
                "shape": r["shape"],
                **{k: v for k, v in u.items() if not k.startswith("_")},
            }
        )
    univ_fields = [
        "label", "module", "operand", "shape",
        "mean", "std", "rms", "min", "p0_1", "p1", "p5", "p25", "median_p50", "p75", "p95", "p99", "p99_9", "p99_99", "max",
        "absmax", "range", "iqr", "mad", "p50_abs", "p99_abs", "p99_over_p50_abs",
        "dynamic_range_bits", "shannon_exp_entropy_bits",
        "pos_pct", "neg_pct", "exact_zero_pct", "near_zero_pct",
        "skewness", "excess_kurtosis",
        "outlier_3sigma_pct", "outlier_5sigma_pct", "outlier_6sigma_pct", "outlier_10sigma_pct", "tukey_iqr_outlier_pct",
        "ks_vs_normal", "w1_vs_normal",
        "top_0_1_pct_energy_pct", "top_1_pct_energy_pct", "top_5_pct_energy_pct",
    ]
    p0 = os.path.join(tdir, "00_universal_statistics.csv")
    _write_csv(p0, univ_export, univ_fields)
    paths["universal"] = p0

    summary_fields = [
        "precision", "step", "module", "operand", "role", "shape",
        "rms", "absmax", "absmax_over_rms", "skewness", "excess_kurtosis",
        "exact_zero_pct", "zero_row_pct", "outlier_6sigma_pct", "exp_min", "exp_max", "exp_width_bits",
        "chan_absmax_max_over_med", "row_rms_max_over_med", "row0_scale_ratio",
        "bf16_sqnr_db", "mxfp8_sqnr_neg1_db", "mxfp8_sqnr_neg2_db", "mxfp8_min_sqnr_db",
        "crest_p99_neg1", "crest_p99_neg2", "zero_flush_neg1_pct", "zero_flush_neg2_pct",
        "clip_neg1_pct", "clip_neg2_pct", "e8m0_min_neg1", "e8m0_max_neg1",
        "fp8_grid_enabled", "fp8_grid_moved_pct", "moe_imbalance", "moe_non32_pct", "moe_zero_grp_pct",
    ]
    p1 = os.path.join(tdir, "01_summary_by_module_step.csv")
    _write_csv(p1, all_agg, summary_fields)
    paths["summary"] = p1

    # 2. Layerwise metrics for chosen precision & step
    lw_rows = collect_layerwise_records(db, precision=precision, step=step)
    lw_fields = [
        "layer", "module", "operand", "role", "rms", "absmax", "skewness", "excess_kurtosis",
        "zero_row_pct", "chan_absmax_max_over_med", "row_rms_max_over_med",
        "mxfp8_sqnr_neg1_db", "mxfp8_sqnr_neg2_db", "crest_p99_neg1", "crest_p99_neg2",
        "zero_flush_neg2_pct", "clip_neg1_pct", "moe_imbalance",
    ]
    p2 = os.path.join(tdir, "02_layerwise_metrics.csv")
    _write_csv(p2, lw_rows, lw_fields)
    paths["layerwise"] = p2

    # 3. MoE routing stats
    moe_stats = collect_moe_routing_stats(db, precision=precision)
    p3 = os.path.join(tdir, "03_moe_routing_stats.csv")
    _write_csv(
        p3,
        moe_stats["by_step"],
        ["step", "num_groups", "num_ranks", "num_layers", "imbalance", "capacity_tail", "non32_pct", "non64_pct", "zero_grp_pct"],
    )
    paths["moe"] = p3

    # 4. Quantization & outlier risk ranking (dedup primary roles at target precision & step)
    target_rows = dedup_primary_roles([r for r in all_agg if r["precision"] == precision and r["step"] == step])
    if not target_rows:
        target_rows = dedup_primary_roles(all_agg)
    ranked = sorted(target_rows, key=lambda r: (r["mxfp8_min_sqnr_db"], -r["excess_kurtosis"]))
    risk_rows = []
    for idx, r in enumerate(ranked, 1):
        weak_ax = "ax=-2 (token)" if r["mxfp8_sqnr_neg2_db"] < r["mxfp8_sqnr_neg1_db"] else "ax=-1 (channel)"
        risk_rows.append(
            {
                "rank": idx,
                "label": r["label"],
                "module": r["module"],
                "operand": r["operand"],
                "mxfp8_min_sqnr_db": r["mxfp8_min_sqnr_db"],
                "weakest_axis": weak_ax,
                "crest_p99_max": r["crest_p99_max"],
                "rms": r["rms"],
                "absmax": r["absmax"],
                "excess_kurtosis": r["excess_kurtosis"],
                "skewness": r["skewness"],
                "chan_absmax_max_over_med": r["chan_absmax_max_over_med"],
                "row_rms_max_over_med": r["row_rms_max_over_med"],
                "zero_row_pct": r["zero_row_pct"],
                "fp8_grid_enabled": r["fp8_grid_enabled"],
            }
        )
    p4 = os.path.join(tdir, "04_risk_ranking.csv")
    _write_csv(
        p4,
        risk_rows,
        [
            "rank", "label", "module", "operand", "mxfp8_min_sqnr_db", "weakest_axis", "crest_p99_max",
            "rms", "absmax", "excess_kurtosis", "skewness", "chan_absmax_max_over_med",
            "row_rms_max_over_med", "zero_row_pct", "fp8_grid_enabled",
        ],
    )
    paths["risk_ranking"] = p4

    # 5. Raw MXFP8 hardware bits (from mxfp8 precision entries if present)
    hw_rows = []
    for k, v in sorted(agg.items()):
        hw = v.get("raw_mxfp8_hw")
        if not hw:
            continue
        ident = v.get("identity") or {}
        span = hw.get("raw_e8m0_span") or [0, 0]
        hw_rows.append(
            {
                "step": parse_step_num(ident.get("step", 0)),
                "module": ident.get("module"),
                "operand": ident.get("operand"),
                "role": ident.get("consumer_role"),
                "producer_op": hw.get("producer_op"),
                "producer_axis": hw.get("producer_axis"),
                "fp8_dtype": hw.get("fp8_dtype"),
                "detected_scale_rule": hw.get("detected_scale_rule"),
                "raw_fp8_zero_pct": round(float(hw.get("raw_fp8_zero_rate", 0.0)) * 100.0, 4),
                "raw_fp8_subnormal_pct": round(float(hw.get("raw_fp8_subnormal_rate", 0.0)) * 100.0, 4),
                "raw_fp8_max_sat_pct": round(float(hw.get("raw_fp8_max_sat_rate", 0.0)) * 100.0, 4),
                "block_max_at_448_pct": round(float(hw.get("block_max_q_at_448_rate", 0.0)) * 100.0, 3),
                "raw_e8m0_min": int(span[0]),
                "raw_e8m0_max": int(span[1]),
            }
        )
    p5 = os.path.join(tdir, "05_raw_mxfp8_hardware_bits.csv")
    _write_csv(
        p5,
        hw_rows,
        [
            "step", "module", "operand", "role", "producer_op", "producer_axis", "fp8_dtype",
            "detected_scale_rule", "raw_fp8_zero_pct", "raw_fp8_subnormal_pct",
            "raw_fp8_max_sat_pct", "block_max_at_448_pct", "raw_e8m0_min", "raw_e8m0_max",
        ],
    )
    paths["hw_bits"] = p5
    return paths


# ---------------------------------------------------------------------------
# Matplotlib styling & CJK font auto-detection
# ---------------------------------------------------------------------------

CJK_FONT_CANDIDATES = [
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Noto Serif CJK SC",
    "WenQuanYi Micro Hei",
    "WenQuanYi Zen Hei",
    "Source Han Sans SC",
    "SimHei",
    "PingFang SC",
    "Microsoft YaHei",
    "Droid Sans Fallback",
    "AR PL UMing CN",
]


def _setup_matplotlib(lang: str = "auto"):
    """Initialize Agg backend, clean slide-ready style, and safe CJK font detection (never produces tofu boxes)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    # Register common Linux Noto/WQY font files if present on disk
    for pattern in (
        "/usr/share/fonts/opentype/noto/Noto*CJK*.ttc",
        "/usr/share/fonts/truetype/noto/Noto*CJK*.ttf",
        "/usr/share/fonts/truetype/wqy/wqy-*.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-*.ttf",
    ):
        for fpath in glob.glob(pattern):
            try:
                fm.fontManager.addfont(fpath)
            except Exception:
                pass

    available = {f.name for f in fm.fontManager.ttflist}
    found_cjk = next((name for name in CJK_FONT_CANDIDATES if name in available), None)

    eff_lang = "en"
    if lang == "zh":
        if found_cjk:
            eff_lang = "zh"
        else:
            print(
                "[viz] Warning: --lang zh requested but no CJK font found; falling back to 'en' to avoid □□□ glyphs. "
                "Install 'fonts-wqy-microhei' or 'fonts-noto-cjk' for Chinese chart labels."
            )
    elif lang == "auto":
        eff_lang = "zh" if found_cjk else "en"

    font_stack = ([found_cjk, "DejaVu Sans"] if (eff_lang == "zh" and found_cjk) else ["DejaVu Sans"])
    plt.rcParams.update(
        {
            "font.sans-serif": font_stack,
            "axes.unicode_minus": False,
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#f8fafc",
            "axes.edgecolor": "#cbd5e1",
            "axes.grid": True,
            "grid.color": "#cbd5e1",
            "grid.alpha": 0.45,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 9.0,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#e2e8f0",
        }
    )
    return plt, eff_lang


def _txt(lang: str, zh: str, en: str) -> str:
    return zh if lang == "zh" else en


def _save_fig(fig, path: str, dpi: int) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.2, facecolor="#ffffff")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Universal EDA Figures (00a..00d) — model-agnostic classic statistics
# ---------------------------------------------------------------------------


def _plot_00a_boxplot_quantiles(rows: List[Dict[str, Any]], model_name: str, step: int, lang: str, out_dir: str, dpi: int) -> Optional[str]:
    if not rows:
        return None
    import matplotlib.pyplot as plt
    import numpy as np

    plot_rows = _select_plot_rows(rows)
    fig_h = max(6.0, min(11.5, 0.34 * len(plot_rows) + 1.9))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, fig_h), gridspec_kw={"width_ratios": [1.15, 1.0]})

    enriched = [(r, compute_universal_stats(r["_prof"])) for r in plot_rows]
    y = np.arange(len(enriched))
    labels = [r["label"] for r, _ in enriched]

    # Left: RMS-normalized Boxplot + P1..P99 whiskers + P0.1/P99.9 markers vs Gaussian [-2.58, 2.58]
    for i, (r, u) in enumerate(enriched):
        s = max(u["rms"], 1e-12)
        col = OPERAND_COLORS.get(r["operand"], "#64748b")
        q1, med, q3 = u["p25"] / s, u["median_p50"] / s, u["p75"] / s
        w_lo, w_hi = u["p1"] / s, u["p99"] / s
        e_lo, e_hi = max(u["p0_1"] / s, -12.0), min(u["p99_9"] / s, 12.0)

        ax1.plot([w_lo, w_hi], [y[i], y[i]], color=col, lw=1.8, alpha=0.85, zorder=2)
        ax1.plot([w_lo, w_lo], [y[i] - 0.14, y[i] + 0.14], color=col, lw=1.5, zorder=2)
        ax1.plot([w_hi, w_hi], [y[i] - 0.14, y[i] + 0.14], color=col, lw=1.5, zorder=2)
        ax1.barh(y[i], max(q3 - q1, 0.04), left=q1, height=0.46, color=col, alpha=0.35, edgecolor=col, lw=1.4, zorder=3)
        ax1.plot([med, med], [y[i] - 0.23, y[i] + 0.23], color="#0f172a", lw=2.2, zorder=4)
        ax1.scatter([e_lo, e_hi], [y[i], y[i]], color="#dc2626", marker="d", s=26, zorder=5)

    ax1.axvline(-2.576, color="#64748b", ls="--", lw=1.1, alpha=0.8)
    ax1.axvline(2.576, color="#64748b", ls="--", lw=1.1, alpha=0.8, label=_txt(lang, "高斯 P1 / P99 (±2.58 RMS)", "Gaussian P1/P99 (±2.58 RMS)"))
    ax1.axvline(0.0, color="#94a3b8", ls=":", lw=1.0)
    ax1.set_xlim(-13.0, 13.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel(_txt(lang, "标准化数值 x / RMS (箱体=P25~P75, 须线=P1~P99, 红菱=P0.1/P99.9 封顶±12)", "Normalized x / RMS (Box=IQR, Whiskers=P1-P99, Diamonds=P0.1/P99.9)"))
    ax1.set_title(_txt(lang, f"{model_name} 通用分位数箱线图 (Step {step})", f"{model_name} Universal Quantile Boxplot (Step {step})"))
    ax1.legend(loc="lower right", fontsize=8.3)

    # Right: Quantile Ladder P50(|x|) -> P99(|x|) -> P99.9 -> AbsMax (log scale)
    for i, (r, u) in enumerate(enriched):
        p50a = max(u["p50_abs"], 1e-10)
        p99a = max(u["p99_abs"], 1e-10)
        p999a = max(abs(u["p99_9"]), abs(u["p0_1"]), p99a)
        amax = max(u["absmax"], p999a)
        ax2.plot([p50a, amax], [y[i], y[i]], color="#94a3b8", lw=1.8, alpha=0.7, zorder=2)
        ax2.scatter([p50a], [y[i]], color="#059669", s=42, zorder=3, label=_txt(lang, "P50(|x|) 中位幅值", "P50(|x|)") if i == 0 else None)
        ax2.scatter([p99a], [y[i]], color="#2563eb", s=42, zorder=3, label="P99(|x|)" if i == 0 else None)
        ax2.scatter([p999a], [y[i]], color="#f59e0b", s=46, marker="^", zorder=4, label="P99.9(|x|)" if i == 0 else None)
        ax2.scatter([amax], [y[i]], color="#dc2626", s=50, marker="D", zorder=4, label="AbsMax" if i == 0 else None)
        ax2.text(amax * 1.25, y[i], f"DR={u['dynamic_range_bits']:.1f}b", va="center", fontsize=8.0, color="#334155")

    ax2.set_xscale("log")
    all_lo = min(max(u["p50_abs"], 1e-10) for _, u in enriched)
    all_hi = max(max(u["absmax"], 1e-10) for _, u in enriched)
    ax2.set_xlim(all_lo * 0.3, all_hi * 18.0)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels)
    ax2.set_xlabel(_txt(lang, "绝对幅值阶梯 (对数坐标, DR=log2(Max/P50))", "Magnitude Ladder (log scale, DR=log2(Max/P50))"))
    ax2.set_title(_txt(lang, "中位数 → P99 → P99.9 → 极值动态阶梯", "Median -> P99 -> P99.9 -> AbsMax Ladder"))
    ax2.legend(loc="lower right", fontsize=8.2)

    fig.tight_layout()
    return _save_fig(fig, os.path.join(out_dir, "figures", "00a_universal_boxplot_quantiles.png"), dpi)


def _plot_00b_sign_and_normality(rows: List[Dict[str, Any]], model_name: str, step: int, lang: str, out_dir: str, dpi: int) -> Optional[str]:
    if not rows:
        return None
    import matplotlib.pyplot as plt
    import numpy as np

    plot_rows = _select_plot_rows(rows)
    fig_h = max(5.8, min(11.5, 0.34 * len(plot_rows) + 1.9))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, fig_h))
    enriched = [(r, compute_universal_stats(r["_prof"])) for r in plot_rows]
    y = np.arange(len(enriched))
    labels = [r["label"] for r, _ in enriched]

    # Left: 100% stacked Pos% / Neg% / ExactZero%
    pos_v = np.array([u["pos_pct"] for _, u in enriched])
    neg_v = np.array([u["neg_pct"] for _, u in enriched])
    zer_v = np.array([u["exact_zero_pct"] for _, u in enriched])

    ax1.barh(y, pos_v, color="#3b82f6", alpha=0.88, height=0.66, label=_txt(lang, "正数 Pos (%)", "Positive (%)"))
    ax1.barh(y, neg_v, left=pos_v, color="#f97316", alpha=0.85, height=0.66, label=_txt(lang, "负数 Neg (%)", "Negative (%)"))
    ax1.barh(y, zer_v, left=pos_v + neg_v, color="#334155", alpha=0.9, height=0.66, label=_txt(lang, "精确零 Zero (%)", "Exact Zero (%)"))
    ax1.axvline(50.0, color="#ffffff", ls="--", lw=1.2, alpha=0.85)
    for i in range(len(enriched)):
        if pos_v[i] >= 12:
            ax1.text(pos_v[i] * 0.5, y[i], f"{pos_v[i]:.1f}%", ha="center", va="center", fontsize=8.0, color="#ffffff", fontweight="bold")
        if neg_v[i] >= 12:
            ax1.text(pos_v[i] + neg_v[i] * 0.5, y[i], f"{neg_v[i]:.1f}%", ha="center", va="center", fontsize=8.0, color="#ffffff", fontweight="bold")
        if zer_v[i] >= 1.5:
            ax1.text(101.2, y[i], f"0={zer_v[i]:.1f}%", va="center", fontsize=8.0, color="#334155")

    ax1.set_xlim(0, 114)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel(_txt(lang, "元素占比 (%)", "Element Share (%)"))
    ax1.set_title(_txt(lang, f"{model_name} 正负号对称性与精确零占比 (Step {step})", f"{model_name} Sign Symmetry & Zero Sparsity (Step {step})"))
    ax1.legend(loc="lower right", fontsize=8.3)

    # Right: Normality deviation (KS * 100) + Tukey 1.5*IQR outlier% + >3-sigma outlier%
    ord2 = sorted(enriched, key=lambda pair: pair[1]["ks_vs_normal"])
    y2 = np.arange(len(ord2))
    h = 0.27
    ks_v = [u["ks_vs_normal"] * 100.0 for _, u in ord2]
    tk_v = [u["tukey_iqr_outlier_pct"] for _, u in ord2]
    s3_v = [u["outlier_3sigma_pct"] for _, u in ord2]

    ax2.barh(y2 + h, ks_v, height=h, color="#7c3aed", alpha=0.88, label=_txt(lang, "KS 偏离高斯 (×100, 0=高斯)", "KS vs Normal (x100)"))
    ax2.barh(y2, tk_v, height=h, color="#d97706", alpha=0.88, label=_txt(lang, "Tukey 1.5×IQR 离群率 (%)", "Tukey 1.5xIQR Outliers (%)"))
    ax2.barh(y2 - h, s3_v, height=h, color="#dc2626", alpha=0.88, label=_txt(lang, ">3σ 离群率 (%)", ">3-sigma Outliers (%)"))
    ax2.axvline(0.70, color="#b45309", ls=":", lw=1.1, alpha=0.75)
    ax2.axvline(0.27, color="#dc2626", ls="--", lw=1.0, alpha=0.65)

    for i in range(len(ord2)):
        ax2.text(ks_v[i] + 0.25, y2[i] + h, f"{ks_v[i]/100:.3f}", va="center", fontsize=7.8, color="#6d28d9")
        ax2.text(tk_v[i] + 0.25, y2[i], f"{tk_v[i]:.1f}%", va="center", fontsize=7.8, color="#b45309")

    ax2.set_yticks(y2)
    ax2.set_yticklabels([r["label"] for r, _ in ord2])
    ax2.set_xlim(0, max(ks_v + tk_v + s3_v + [10.0]) * 1.24)
    ax2.set_xlabel(_txt(lang, "偏离值 / 离群百分比 (高斯基准: >3σ=0.27%, Tukey=0.70%, KS=0)", "Score / Outlier % (Gaussian: >3σ=0.27%, Tukey=0.70%, KS=0)"))
    ax2.set_title(_txt(lang, "偏离正态程度 (KS 检验) 与通用离群值占比", "Normality Deviation (KS) & Standard Outlier Rates"))
    ax2.legend(loc="lower right", fontsize=8.1)

    fig.tight_layout()
    return _save_fig(fig, os.path.join(out_dir, "figures", "00b_sign_sparsity_and_normality.png"), dpi)


def _plot_00c_energy_pareto(rows: List[Dict[str, Any]], model_name: str, step: int, lang: str, out_dir: str, dpi: int) -> Optional[str]:
    if not rows:
        return None
    import matplotlib.pyplot as plt
    import numpy as np

    plot_rows = _select_plot_rows(rows)
    fig_h = max(5.6, min(11.5, 0.34 * len(plot_rows) + 1.9))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, fig_h), gridspec_kw={"width_ratios": [1.1, 1.0]})
    enriched = [(r, compute_universal_stats(r["_prof"])) for r in plot_rows]
    stats_by_key = {(r["module"], r["operand"]): u for r, u in enriched}

    # Left: Pareto Energy Concentration Curves (Top-k% largest |x| -> % of total ∑x²)
    picks = [
        ("ffn.experts.down_proj", "activation", "#dc2626", "moe.down | act"),
        ("attn.wq_a", "activation", "#2563eb", "wq_a | act"),
        ("ffn.experts.gate_up_proj", "activation_grad", "#ea580c", "moe.gate_up | grad"),
        ("attn.wq_b", "activation_grad", "#9333ea", "wq_b | grad"),
        ("ffn.experts.down_proj", "weights", "#059669", "moe.down | wt"),
    ]
    g_x = np.logspace(-4, 0, 120)
    g_y = [gaussian_pareto_energy_share(f) * 100.0 for f in g_x]
    ax1.plot(g_x * 100.0, g_y, color="#64748b", ls="--", lw=2.0, label=_txt(lang, "标准高斯理论曲线 (Top1%=8.6%)", "Gaussian Baseline (Top1%=8.6%)"))

    for r, col, lbl in _pick_diverse_archetypes(plot_rows, picks, n=5):
        u = stats_by_key[(r["module"], r["operand"])]
        px = np.array(u["_pareto_x"]) * 100.0
        py = np.array(u["_pareto_y"]) * 100.0
        mask = px >= 0.005
        if np.any(mask):
            ax1.plot(px[mask], py[mask], lw=2.2, color=col, label=f"{lbl} (Top1%={u['top_1_pct_energy_pct']:.1f}%)")

    ax1.set_xscale("log")
    ax1.set_xlim(0.01, 100.0)
    ax1.set_ylim(0, 103)
    ax1.axvline(1.0, color="#94a3b8", ls=":", lw=1.1)
    ax1.set_xlabel(_txt(lang, "幅值最大的前 k% 元素占比 (对数坐标)", "Top k% Largest-Magnitude Elements (log scale)"))
    ax1.set_ylabel(_txt(lang, "占总平方能量 ∑x² 的累计比例 (%)", "Cumulative Share of Total Energy ∑x² (%)"))
    ax1.set_title(_txt(lang, f"{model_name} 帕累托能量集中度曲线 (Step {step})", f"{model_name} Pareto Signal Energy Concentration (Step {step})"))
    ax1.legend(loc="lower right", fontsize=8.2)

    # Right: Ranked Top 0.1% and Top 1% energy shares
    ord2 = sorted(enriched, key=lambda pair: pair[1]["top_1_pct_energy_pct"])
    y2 = np.arange(len(ord2))
    h = 0.36
    e01 = [u["top_0_1_pct_energy_pct"] for _, u in ord2]
    e1 = [u["top_1_pct_energy_pct"] for _, u in ord2]

    ax2.barh(y2 + h / 2, e1, height=h, color="#2563eb", alpha=0.88, label=_txt(lang, "Top 1% 元素能量占比 (%)", "Top 1% Energy Share (%)"))
    ax2.barh(y2 - h / 2, e01, height=h, color="#dc2626", alpha=0.88, label=_txt(lang, "Top 0.1% 元素能量占比 (%)", "Top 0.1% Energy Share (%)"))
    ax2.axvline(8.6, color="#2563eb", ls="--", lw=1.1, alpha=0.65)
    ax2.axvline(1.3, color="#dc2626", ls=":", lw=1.1, alpha=0.65)
    for i in range(len(ord2)):
        ax2.text(e1[i] + 0.6, y2[i] + h / 2, f"{e1[i]:.1f}%", va="center", fontsize=8.0, color="#1d4ed8")
        ax2.text(e01[i] + 0.6, y2[i] - h / 2, f"{e01[i]:.1f}%", va="center", fontsize=8.0, color="#b91c1c")

    ax2.set_yticks(y2)
    ax2.set_yticklabels([r["label"] for r, _ in ord2])
    ax2.set_xlim(0, max(e1 + [25.0]) * 1.24)
    ax2.set_xlabel(_txt(lang, "能量占比 % (虚线为高斯基准: Top0.1%=1.3%, Top1%=8.6%)", "Energy Share % (Gaussian: Top0.1%=1.3%, Top1%=8.6%)"))
    ax2.set_title(_txt(lang, "极少数离群元素对总能量的主导程度", "Dominance of Extreme Elements in Total Energy"))
    ax2.legend(loc="lower right", fontsize=8.2)

    fig.tight_layout()
    return _save_fig(fig, os.path.join(out_dir, "figures", "00c_energy_concentration_pareto.png"), dpi)


def _plot_00d_universal_histograms(rows: List[Dict[str, Any]], model_name: str, step: int, lang: str, out_dir: str, dpi: int) -> Optional[str]:
    if not rows:
        return None
    import matplotlib.pyplot as plt
    import numpy as np

    wanted = [
        ("ffn.experts.down_proj", "activation", "#2563eb", _txt(lang, "moe.down | 激活 (重尾特征)", "moe.down | Activation")),
        ("attn.wq_a", "activation", "#0284c7", _txt(lang, "attn.wq_a | 激活 (负偏通道离群)", "attn.wq_a | Activation")),
        ("ffn.experts.gate_up_proj", "activation_grad", "#dc2626", _txt(lang, "moe.gate_up | 梯度 (尖峰重尾)", "moe.gate_up | Grad")),
        ("ffn.experts.down_proj", "weights", "#059669", _txt(lang, "moe.down | 权重 (近高斯对照)", "moe.down | Weights")),
    ]
    selected = [(r, title) for r, _, title in _pick_diverse_archetypes(_select_plot_rows(rows), wanted, n=4)]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0))
    for idx, ax in enumerate(axes.ravel()):
        if idx >= len(selected):
            ax.axis("off")
            continue
        r, title = selected[idx]
        u = compute_universal_stats(r["_prof"])
        xs, dens = build_empirical_pdf_bins(r["_prof"], n_bins=72)
        if not xs:
            ax.text(0.5, 0.5, "No quantile table", ha="center", va="center", transform=ax.transAxes)
            continue
        xs_arr = np.array(xs)
        dens_arr = np.array(dens)
        width = (xs_arr[1] - xs_arr[0]) * 0.92 if len(xs_arr) > 1 else 1.0
        col = OPERAND_COLORS.get(r["operand"], "#2563eb")
        ax.bar(xs_arr, dens_arr, width=width, color=col, alpha=0.55, edgecolor=col, lw=0.4, label=_txt(lang, "真实经验密度", "Empirical PDF"))

        mu, sd = u["mean"], max(u["std"], 1e-12)
        g_pdf = np.exp(-0.5 * ((xs_arr - mu) / sd) ** 2) / (sd * math.sqrt(2.0 * math.pi))
        ax.plot(xs_arr, g_pdf, color="#dc2626", ls="--", lw=2.0, label=_txt(lang, "同均值同方差高斯拟合", "Matched Gaussian Fit"))
        ax.set_yscale("log")
        nz_d = dens_arr[dens_arr > 0]
        if nz_d.size > 0:
            ax.set_ylim(float(np.min(nz_d)) * 0.3, float(max(np.max(dens_arr), np.max(g_pdf))) * 2.5)
        ax.set_xlabel(_txt(lang, "张量数值 x (展示区间 [P0.1, P99.9])", "Tensor Value x ([P0.1, P99.9])"))
        ax.set_ylabel(_txt(lang, "概率密度 (对数纵轴)", "Probability Density (log)"))
        ax.set_title(title, fontsize=11.0)
        ax.text(
            0.03,
            0.06,
            f"Mean={mu:.2e}, Std={sd:.2e}\nKS={u['ks_vs_normal']:.3f} | W1={u['w1_vs_normal']:.3f}\n>3σ={u['outlier_3sigma_pct']:.2f}% | Tukey={u['tukey_iqr_outlier_pct']:.1f}%",
            transform=ax.transAxes,
            fontsize=8.3,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ffffff", "edgecolor": "#cbd5e1", "alpha": 0.92},
        )
        ax.legend(loc="upper right", fontsize=8.3)

    fig.suptitle(
        _txt(lang, f"{model_name} 通用概率分布直方图 vs 同参数正态拟合 (Step {step})", f"{model_name} Empirical Distribution Histograms vs Gaussian Fit (Step {step})"),
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, os.path.join(out_dir, "figures", "00d_universal_histograms_normal_fit.png"), dpi)


# ---------------------------------------------------------------------------
# Tier 1 Specialized Figures (01..09) — generated directly from profiles.json
# ---------------------------------------------------------------------------


def _plot_01_magnitude_and_exp(rows: List[Dict[str, Any]], model_name: str, step: int, lang: str, out_dir: str, dpi: int) -> Optional[str]:
    if not rows:
        return None
    import matplotlib.pyplot as plt
    import numpy as np

    plot_rows = _select_plot_rows(rows)
    fig_h = max(5.8, min(11.5, 0.34 * len(plot_rows) + 1.9))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, fig_h), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: RMS vs AbsMax horizontal range dumbbell (log10 scale)
    ordered = sorted(plot_rows, key=lambda r: r["rms"])
    y = np.arange(len(ordered))
    labels = [r["label"] for r in ordered]
    rms_v = [max(r["rms"], 1e-9) for r in ordered]
    max_v = [max(r["absmax"], 1e-9) for r in ordered]
    colors = [OPERAND_COLORS.get(r["operand"], "#64748b") for r in ordered]

    for i in range(len(ordered)):
        ax1.plot([rms_v[i], max_v[i]], [y[i], y[i]], color=colors[i], lw=2.6, alpha=0.75, zorder=2)
    ax1.scatter(rms_v, y, c=colors, s=56, zorder=3, edgecolors="#ffffff", linewidths=0.7, label=_txt(lang, "RMS (典型量级)", "RMS"))
    ax1.scatter(max_v, y, c=colors, s=64, marker="D", zorder=3, edgecolors="#0f172a", linewidths=0.6, label=_txt(lang, "AbsMax (峰值)", "AbsMax"))

    for i, r in enumerate(ordered):
        ax1.text(max_v[i] * 1.22, y[i], f"{r['absmax']:.2e} ({r['absmax_over_rms']:.0f}x)", va="center", fontsize=8.3, color="#334155")

    ax1.set_xscale("log")
    ax1.set_xlim(min(rms_v) * 0.35, max(max_v) * 28.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel(_txt(lang, "数值幅值 (对数坐标)", "Magnitude (log scale)"))
    ax1.set_title(_txt(lang, f"{model_name} 全局量级谱：RMS 到 AbsMax (Step {step})", f"{model_name} Magnitude Spectrum: RMS to AbsMax (Step {step})"))
    ax1.legend(loc="lower right")

    # Right: 2^e Exponent Histogram for up to 5 representative operands
    picks = [
        ("ffn.experts.down_proj", "activation", "#2563eb", "moe.down | act"),
        ("attn.wq_b", "activation", "#0284c7", "wq_b | act"),
        ("ffn.experts.down_proj", "weights", "#059669", "moe.down | wt"),
        ("attn.wq_b", "activation_grad", "#dc2626", "wq_b | grad"),
        ("ffn.experts.gate_up_proj", "activation_grad", "#f97316", "moe.gate_up | grad"),
    ]
    plotted_any = False
    for match, col, lbl in _pick_diverse_archetypes(plot_rows, picks, n=5, require_field="exp_hist"):
        eh = (match["_prof"].get("global") or {}).get("exp_hist") or {}
        if not eh:
            continue
        xs = sorted(int(k) for k in eh.keys())
        ys = [float(eh.get(str(e), eh.get(e, 0.0))) * 100.0 for e in xs]
        ax2.plot(xs, ys, marker="o", ms=3.5, lw=2.0, color=col, label=lbl)
        ax2.fill_between(xs, 0, ys, color=col, alpha=0.10)
        plotted_any = True

    if plotted_any:
        ax2.set_xlabel(_txt(lang, "二进制指数 e (数值落于 [2^e, 2^(e+1)))", "Binary Exponent e (|x| in [2^e, 2^(e+1)))"))
        ax2.set_ylabel(_txt(lang, "非零元素占比 (%)", "Non-zero Element Share (%)"))
        ax2.set_title(_txt(lang, "代表性张量二进制指数谱", "Binary Exponent Spectrum Across Operands"))
        ax2.legend(loc="upper left")
    else:
        ax2.text(0.5, 0.5, "No exp_hist available", ha="center", va="center", transform=ax2.transAxes)

    fig.tight_layout()
    return _save_fig(fig, os.path.join(out_dir, "figures", "01_magnitude_and_exp_spectrum.png"), dpi)


def _plot_02_tail_quadrant(rows: List[Dict[str, Any]], model_name: str, step: int, lang: str, out_dir: str, dpi: int) -> Optional[str]:
    if not rows:
        return None
    import matplotlib.pyplot as plt
    import numpy as np

    plot_rows = _select_plot_rows(rows)
    fig_h = max(5.6, min(11.5, 0.34 * len(plot_rows) + 1.9))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, fig_h), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Left: Skewness vs log10(Kurtosis + 1) quadrant scatter
    for op, col, mk, leg in [
        ("activation", "#2563eb", "o", _txt(lang, "前向激活 (Activation)", "Activation")),
        ("activation_grad", "#dc2626", "^", _txt(lang, "反向梯度 (Grad)", "Activation Grad")),
        ("weights", "#059669", "s", _txt(lang, "权重 (Weights)", "Weights")),
        ("output_activation", "#0284c7", "P", _txt(lang, "输出激活 (Out Act)", "Output Act")),
        ("input_grad", "#f97316", "v", _txt(lang, "输入梯度 (In Grad)", "Input Grad")),
        ("weight_grad", "#9333ea", "D", _txt(lang, "权重梯度 (Wt Grad)", "Weight Grad")),
    ]:
        sub = [r for r in plot_rows if r["operand"] == op]
        if not sub:
            continue
        xs = [r["skewness"] for r in sub]
        ys = [math.log10(max(r["excess_kurtosis"], 0.0) + 1.0) for r in sub]
        sizes = [max(55, min(320, 45 + 14 * math.log1p(r["chan_absmax_max_over_med"]))) for r in sub]
        ax1.scatter(xs, ys, s=sizes, c=col, marker=mk, alpha=0.88, edgecolors="#ffffff", linewidths=0.9, label=leg, zorder=4)

    ax1.axhline(math.log10(21.0), color="#d97706", ls="--", lw=1.2, alpha=0.75)
    ax1.axvline(0.0, color="#64748b", ls=":", lw=1.1, alpha=0.7)
    ax1.text(0.98, math.log10(21.0) + 0.08, _txt(lang, "重尾警戒线 (Kurt=20)", "Heavy-tail (Kurt=20)"), transform=ax1.get_yaxis_transform(), ha="right", fontsize=8.5, color="#b45309")

    # Non-overlapping annotations (label top-14 most extreme when many tensors to keep clean)
    pts = sorted(plot_rows, key=lambda r: (math.log10(max(r["excess_kurtosis"], 0.0) + 1.0), abs(r["skewness"])))
    if len(pts) > 14:
        pts = pts[-12:] + pts[:2]
    used_pos: List[Tuple[float, float]] = []
    for r in pts:
        x0 = r["skewness"]
        y0 = math.log10(max(r["excess_kurtosis"], 0.0) + 1.0)
        dy = 0.14
        for ux, uy in used_pos:
            if abs(ux - x0) < 2.2 and abs(uy - (y0 + dy)) < 0.25:
                dy += 0.24
        used_pos.append((x0, y0 + dy))
        ha = "right" if x0 > 8.0 else "left"
        dx = -0.35 if ha == "right" else 0.35
        ax1.annotate(
            f"{r['label']} (K={r['excess_kurtosis']:.0f})",
            xy=(x0, y0),
            xytext=(x0 + dx, y0 + dy),
            ha=ha,
            fontsize=8.1,
            color="#0f172a",
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.7},
        )

    ax1.set_xlabel(_txt(lang, "偏度 Skewness (0=对称, >0 强正偏, <0 负偏)", "Skewness (0=symmetric, >0 positive skew)"))
    ax1.set_ylabel(_txt(lang, "log10(超额峰度 Kurtosis + 1)", "log10(Excess Kurtosis + 1)"))
    ax1.set_title(_txt(lang, f"{model_name} 重尾峰度 vs 偏度四象限 (Step {step})", f"{model_name} Heavy-Tail Kurtosis vs Skewness (Step {step})"))
    ax1.legend(loc="lower right", fontsize=8.2)

    # Right: Ranked log10(Kurtosis+1) horizontal bar chart with exact Kurtosis callouts
    ordered = sorted(plot_rows, key=lambda r: r["excess_kurtosis"])
    y = np.arange(len(ordered))
    vals = [math.log10(max(r["excess_kurtosis"], 0.0) + 1.0) for r in ordered]
    cols = [OPERAND_COLORS.get(r["operand"], "#64748b") for r in ordered]
    ax2.barh(y, vals, color=cols, alpha=0.86, height=0.68)
    for i, r in enumerate(ordered):
        k_str = f"{r['excess_kurtosis']:,.1f}" if r["excess_kurtosis"] >= 100 else f"{r['excess_kurtosis']:.2f}"
        ax2.text(vals[i] + 0.06, y[i], f"Kurt={k_str} | Skew={r['skewness']:+.2f}", va="center", fontsize=8.3, color="#1e293b")
    ax2.set_yticks(y)
    ax2.set_yticklabels([r["label"] for r in ordered])
    ax2.set_xlim(0, max(vals + [1.0]) * 1.48)
    ax2.set_xlabel(_txt(lang, "log10(Excess Kurtosis + 1)", "log10(Excess Kurtosis + 1)"))
    ax2.set_title(_txt(lang, "各算子重尾强度排序 (高斯=0)", "Excess Kurtosis Ranking (Gaussian = 0)"))

    fig.tight_layout()
    return _save_fig(fig, os.path.join(out_dir, "figures", "02_tail_kurtosis_vs_skewness.png"), dpi)


def _plot_03_directional_outliers(rows: List[Dict[str, Any]], model_name: str, step: int, lang: str, out_dir: str, dpi: int) -> Optional[str]:
    if not rows:
        return None
    import matplotlib.pyplot as plt
    import numpy as np

    plot_rows = _select_plot_rows(rows)
    fig_h = max(5.8, min(11.5, 0.34 * len(plot_rows) + 1.9))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, fig_h), gridspec_kw={"width_ratios": [1.2, 1.0]})

    ordered = sorted(plot_rows, key=lambda r: max(r["chan_absmax_max_over_med"], r["row_rms_max_over_med"]))
    y = np.arange(len(ordered))
    h = 0.36
    c_vals = [max(r["chan_absmax_max_over_med"], 1.0) for r in ordered]
    r_vals = [max(r["row_rms_max_over_med"], 1.0) for r in ordered]

    ax1.barh(y + h / 2, c_vals, height=h, color="#2563eb", alpha=0.88, label=_txt(lang, "按列通道极差 (ChanMax/Med)", "Column Disparity (ChanMax/Med)"))
    ax1.barh(y - h / 2, r_vals, height=h, color="#dc2626", alpha=0.88, label=_txt(lang, "按行爆发倍数 (RowMax/Med)", "Row Burst (RowMax/Med)"))
    ax1.set_xscale("log")
    ax1.set_xlim(0.8, max(c_vals + r_vals + [10.0]) * 12.0)
    for i, r in enumerate(ordered):
        ax1.text(c_vals[i] * 1.15, y[i] + h / 2, f"{c_vals[i]:.1f}x", va="center", fontsize=8.0, color="#1d4ed8")
        r_lbl = f"{r_vals[i]:.1e}x" if r_vals[i] >= 1000 else f"{r_vals[i]:.1f}x"
        ax1.text(r_vals[i] * 1.15, y[i] - h / 2, r_lbl, va="center", fontsize=8.0, color="#b91c1c")

    ax1.set_yticks(y)
    ax1.set_yticklabels([r["label"] for r in ordered])
    ax1.set_xlabel(_txt(lang, "极差倍数 (对数坐标，1x=完全均匀)", "Max / Median Ratio (log scale)"))
    ax1.set_title(_txt(lang, f"{model_name} 方向性离群：列离群 vs 行爆发 (Step {step})", f"{model_name} Directional Outliers: Col vs Row (Step {step})"))
    ax1.legend(loc="lower right")

    # Right: Zero-Row % & 6-sigma outlier % comparison
    ord2 = sorted(plot_rows, key=lambda r: (r["zero_row_pct"], r["outlier_6sigma_pct"]))
    y2 = np.arange(len(ord2))
    zr = [r["zero_row_pct"] for r in ord2]
    o6 = [r["outlier_6sigma_pct"] for r in ord2]

    ax2.barh(y2 + h / 2, zr, height=h, color="#475569", alpha=0.88, label=_txt(lang, "全零行占比 ZeroRow (%)", "Exact Zero-Row (%)"))
    ax2.barh(y2 - h / 2, o6, height=h, color="#d97706", alpha=0.88, label=_txt(lang, ">6σ 极端离群占比 (%)", ">6-sigma Outliers (%)"))
    for i in range(len(ord2)):
        if zr[i] > 0.01:
            ax2.text(zr[i] + 0.15, y2[i] + h / 2, f"{zr[i]:.2f}%", va="center", fontsize=8.2, color="#334155")
        ax2.text(o6[i] + 0.15, y2[i] - h / 2, f"{o6[i]:.3f}%", va="center", fontsize=8.2, color="#b45309")

    ax2.set_yticks(y2)
    ax2.set_yticklabels([r["label"] for r in ord2])
    ax2.set_xlim(0, max(zr + o6 + [5.0]) * 1.28)
    ax2.set_xlabel(_txt(lang, "占比 (%)", "Share (%)"))
    ax2.set_title(_txt(lang, "全零行占比与 6σ 极端离群比例", "Zero-Row Ratio & >6-sigma Outlier Share"))
    ax2.legend(loc="lower right")

    fig.tight_layout()
    return _save_fig(fig, os.path.join(out_dir, "figures", "03_directional_outliers_chan_vs_row.png"), dpi)


def _plot_04_empirical_ccdf(rows: List[Dict[str, Any]], model_name: str, step: int, lang: str, out_dir: str, dpi: int) -> Optional[str]:
    if not rows:
        return None
    import matplotlib.pyplot as plt

    # Pick 4 signature archetypes for a crisp 2x2 grid
    wanted = [
        ("ffn.experts.down_proj", "activation", "#2563eb", _txt(lang, "moe.down_proj | 激活 (重尾特征)", "moe.down_proj | Activation")),
        ("attn.wq_a", "activation", "#0284c7", _txt(lang, "attn.wq_a | 激活 (负偏通道离群)", "attn.wq_a | Activation")),
        ("ffn.experts.gate_up_proj", "activation_grad", "#dc2626", _txt(lang, "moe.gate_up | 梯度 (对称重尾)", "moe.gate_up | Grad")),
        ("ffn.experts.gate_up_proj", "weights", "#059669", _txt(lang, "moe.gate_up | 权重 (近高斯对照)", "moe.gate_up | Weights")),
    ]
    selected = [(r, title) for r, _, title in _pick_diverse_archetypes(_select_plot_rows(rows), wanted, n=4)]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    axes_flat = axes.ravel()
    for idx, ax in enumerate(axes_flat):
        if idx >= len(selected):
            ax.axis("off")
            continue
        r, title = selected[idx]
        ccdf = compute_empirical_tail_ccdf(r["_prof"])
        if not ccdf["t"]:
            ax.text(0.5, 0.5, "No quantile table", ha="center", va="center", transform=ax.transAxes)
            continue
        t = ccdf["t"]
        p_pos = [max(v, 1e-7) for v in ccdf["pos_tail"]]
        p_neg = [max(v, 1e-7) for v in ccdf["neg_tail"]]
        g1 = [max(v, 1e-7) for v in ccdf["gauss_one_sided"]]

        ax.plot(t, p_pos, color="#dc2626", lw=2.3, label=_txt(lang, "正尾 P(X/RMS > t)", "Pos Tail P(X/RMS > t)"))
        ax.plot(t, p_neg, color="#2563eb", lw=2.3, label=_txt(lang, "负尾 P(X/RMS < -t)", "Neg Tail P(X/RMS < -t)"))
        ax.plot(t, g1, color="#64748b", lw=1.8, ls="--", label=_txt(lang, "标准高斯单侧尾", "Standard Normal Tail"))

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-6, 1.0)
        ax.set_xlim(0.25, max(t) * 1.15)
        ax.set_xlabel(_txt(lang, "标准化幅值阈值 t = |x| / RMS", "Normalized Threshold t = |x| / RMS"))
        ax.set_ylabel(_txt(lang, "尾概率 (CCDF)", "Tail Probability (CCDF)"))
        ax.set_title(title, fontsize=11.0)
        ax.text(
            0.03,
            0.06,
            f"RMS={r['rms']:.2e} | AbsMax/RMS={r['absmax_over_rms']:.1f}x\nKurt={r['excess_kurtosis']:.1f} | Skew={r['skewness']:+.2f}",
            transform=ax.transAxes,
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ffffff", "edgecolor": "#cbd5e1", "alpha": 0.92},
        )
        ax.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        _txt(lang, f"{model_name} 真实分布极尾衰减曲线 (CCDF 至 1e-6) vs 同 RMS 高斯基准 (Step {step})", f"{model_name} Empirical Tail Decay (CCDF to 1e-6) vs Gaussian Baseline (Step {step})"),
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, os.path.join(out_dir, "figures", "04_empirical_ccdf_vs_gaussian.png"), dpi)


def _plot_05_mxfp8_sqnr_and_crest(rows: List[Dict[str, Any]], model_name: str, step: int, lang: str, out_dir: str, dpi: int) -> Optional[str]:
    if not rows:
        return None
    import matplotlib.pyplot as plt
    import numpy as np

    plot_rows = _select_plot_rows(rows)
    fig_h = max(5.8, min(11.5, 0.34 * len(plot_rows) + 1.9))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, fig_h))

    # Left: Bidirectional MXFP8 SQNR (exclude FP8-grid >45 dB weights from zoomed scale or cap cleanly with callout)
    non_wt_or_all = sorted(plot_rows, key=lambda r: (r["operand"] == "weights", r["mxfp8_min_sqnr_db"]))
    y = np.arange(len(non_wt_or_all))
    h = 0.36
    s1 = [r["mxfp8_sqnr_neg1_db"] for r in non_wt_or_all]
    s2 = [r["mxfp8_sqnr_neg2_db"] for r in non_wt_or_all]

    # Zoom focus: show exact bar up to 44 dB and annotate >44 dB FP8-grid weights cleanly so 28-31 dB differences pop!
    cap = 44.0
    s1_disp = [min(v, cap) for v in s1]
    s2_disp = [min(v, cap) for v in s2]

    ax1.barh(y + h / 2, s1_disp, height=h, color="#2563eb", alpha=0.88, label="axis = -1 (channel)")
    ax1.barh(y - h / 2, s2_disp, height=h, color="#ea580c", alpha=0.88, label="axis = -2 (token)")
    ax1.axvline(30.0, color="#64748b", ls="--", lw=1.2, alpha=0.8)
    ax1.text(30.05, len(y) - 0.35, "30 dB", fontsize=8.5, color="#475569")

    for i in range(len(non_wt_or_all)):
        tag1 = f"{s1[i]:.2f} dB" + (" (FP8 grid)" if s1[i] > cap else "")
        tag2 = f"{s2[i]:.2f} dB" + (" (FP8 grid)" if s2[i] > cap else "")
        ax1.text(s1_disp[i] + 0.25, y[i] + h / 2, tag1, va="center", fontsize=8.0, color="#1d4ed8")
        ax1.text(s2_disp[i] + 0.25, y[i] - h / 2, tag2, va="center", fontsize=8.0, color="#c2410c")

    ax1.set_yticks(y)
    ax1.set_yticklabels([r["label"] for r in non_wt_or_all])
    ax1.set_xlim(25.0, cap + 7.5)
    ax1.set_xlabel(_txt(lang, "MXFP8 量化信噪比 SQNR (dB, 越高越好；>44 dB 截断标注)", "MXFP8 SQNR (dB, higher is better; >44 dB annotated)"))
    ax1.set_title(_txt(lang, f"{model_name} MXFP8 双向轴清晰度对比 (Step {step})", f"{model_name} Bidirectional MXFP8 SQNR (Step {step})"))
    ax1.legend(loc="lower right")

    # Right: Block-32 CrestP99 (ax=-1 vs ax=-2) with √32 physical limit
    c1 = [r["crest_p99_neg1"] for r in non_wt_or_all]
    c2 = [r["crest_p99_neg2"] for r in non_wt_or_all]
    ax2.barh(y + h / 2, c1, height=h, color="#2563eb", alpha=0.88, label="CrestP99 (ax=-1)")
    ax2.barh(y - h / 2, c2, height=h, color="#ea580c", alpha=0.88, label="CrestP99 (ax=-2)")
    ax2.axvline(math.sqrt(32.0), color="#dc2626", ls="--", lw=1.4, label=_txt(lang, "理论上限 √32 ≈ 5.66", "Limit sqrt(32) = 5.66"))
    ax2.axvline(3.35, color="#059669", ls=":", lw=1.2, label=_txt(lang, "高斯参考 ≈ 3.35", "Gaussian ~3.35"))

    for i, r in enumerate(non_wt_or_all):
        ax2.text(c1[i] + 0.08, y[i] + h / 2, f"{c1[i]:.2f}", va="center", fontsize=8.0, color="#1d4ed8")
        ax2.text(c2[i] + 0.08, y[i] - h / 2, f"{c2[i]:.2f}", va="center", fontsize=8.0, color="#c2410c")

    ax2.set_yticks(y)
    ax2.set_yticklabels([r["label"] for r in non_wt_or_all])
    ax2.set_xlim(0.0, 6.45)
    ax2.set_xlabel(_txt(lang, "Block-32 块内尖刺比 CrestP99 (Max / BlockRMS)", "Block-32 CrestP99 (Max / BlockRMS)"))
    ax2.set_title(_txt(lang, "Block-32 块内尖刺对比（揭示为何反向怕 ax=-2）", "Block-32 Intra-Block CrestP99 (ax=-1 vs ax=-2)"))
    ax2.legend(loc="lower right", fontsize=8.3)

    fig.tight_layout()
    return _save_fig(fig, os.path.join(out_dir, "figures", "05_mxfp8_bidirectional_sqnr_crest.png"), dpi)


def _plot_06_e8m0_and_fp8_grid(
    all_agg: List[Dict[str, Any]],
    rows: List[Dict[str, Any]],
    model_name: str,
    precision: str,
    step: int,
    lang: str,
    out_dir: str,
    dpi: int,
) -> Optional[str]:
    if not rows:
        return None
    import matplotlib.pyplot as plt
    import numpy as np

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5))

    # Left: E8M0 shared exponent code histograms across key operands
    picks = [
        ("attn.wq_b", "activation", "#0284c7", "wq_b | act"),
        ("ffn.experts.down_proj", "activation", "#2563eb", "moe.down | act"),
        ("ffn.experts.down_proj", "weights", "#059669", "moe.down | wt"),
        ("attn.wq_a", "activation_grad", "#f97316", "wq_a | grad"),
        ("attn.wq_b", "activation_grad", "#dc2626", "wq_b | grad"),
    ]
    plotted = False
    all_xs: List[int] = []
    for match, col, lbl in _pick_diverse_archetypes(_select_plot_rows(rows), picks, n=5, require_field="e8m0_hist"):
        eh = (match["_prof"].get("mxfp8_axis_neg1") or {}).get("e8m0_hist") or {}
        if not eh:
            continue
        xs = sorted(int(k) for k in eh.keys())
        ys = [float(eh.get(str(e), eh.get(e, 0.0))) * 100.0 for e in xs]
        ax1.plot(xs, ys, marker="o", ms=3.5, lw=2.1, color=col, label=f"{lbl} [{xs[0]}..{xs[-1]}]")
        ax1.fill_between(xs, 0, ys, color=col, alpha=0.10)
        all_xs.extend(xs)
        plotted = True

    if plotted:
        if all_xs and max(all_xs) >= 115:
            ax1.axvline(127, color="#64748b", ls=":", lw=1.1)
            ax1.text(126.6, ax1.get_ylim()[1] * 0.92, "code=127 (1.0)", ha="right", fontsize=8.3, color="#475569")
        ax1.set_xlabel(_txt(lang, "Ascend E8M0 共享指数码 (scale = 2^(code - 127))", "Ascend E8M0 Scale Code (scale = 2^(code - 127))"))
        ax1.set_ylabel(_txt(lang, "32 元素块占比 (%)", "Block-32 Share (%)"))
        ax1.set_title(_txt(lang, f"{model_name} Ascend E8M0 共享缩放码分布谱 (Step {step})", f"{model_name} Ascend E8M0 Shared Scale Code Spectrum (Step {step})"))
        ax1.legend(loc="upper left", fontsize=8.4)
    else:
        ax1.text(0.5, 0.5, "No E8M0 histogram data", ha="center", va="center", transform=ax1.transAxes)

    # Right: Weights FP8-grid phenomenon across steps
    wt_rows = dedup_primary_roles([r for r in all_agg if r["precision"] == precision and r["operand"] == "weights"])
    steps = sorted({r["step"] for r in wt_rows})
    mods = sorted({r["module"] for r in wt_rows})
    if steps and mods:
        x = np.arange(len(mods))
        w = 0.72 / max(len(steps), 1)
        step_cols = ["#0f766e", "#0ea5e9", "#2563eb", "#7c3aed"]
        max_wt_sqnr = max((r["mxfp8_sqnr_neg1_db"] for r in wt_rows), default=35.0)
        for si, st_val in enumerate(steps):
            vals = []
            for m in mods:
                hit = next((r for r in wt_rows if r["module"] == m and r["step"] == st_val), None)
                vals.append(min(hit["mxfp8_sqnr_neg1_db"], 100.0) if hit else 0.0)
            offset = (si - (len(steps) - 1) / 2.0) * w
            bars = ax2.bar(x + offset, vals, width=w * 0.92, color=step_cols[si % len(step_cols)], alpha=0.88, label=f"Step {st_val}")
            for bi, b in enumerate(bars):
                hit = next((r for r in wt_rows if r["module"] == mods[bi] and r["step"] == st_val), None)
                raw_v = hit["mxfp8_sqnr_neg1_db"] if hit else 0.0
                lbl_s = f"{raw_v:.0f}" if raw_v >= 99.5 else f"{raw_v:.1f}"
                ax2.text(b.get_x() + b.get_width() / 2.0, b.get_height() + (1.5 if max_wt_sqnr > 45 else 0.7), lbl_s, ha="center", va="bottom", fontsize=8.0, color="#1e293b")
        ax2.axhline(30.5, color="#dc2626", ls="--", lw=1.3, label=_txt(lang, "常规连续高斯权重 (~30.5 dB)", "Continuous Gaussian Weight (~30.5 dB)"))
        ax2.set_xticks(x)
        ax2.set_xticklabels([MODULE_SHORT.get(m, m) for m in mods], rotation=20 if len(mods) > 5 else 0, ha="right" if len(mods) > 5 else "center")
        ax2.set_ylim(0, 114 if max_wt_sqnr > 45 else max(42.0, max_wt_sqnr + 8.0))
        ax2.set_ylabel(_txt(lang, "权重 MXFP8 SQNR (dB, >100 dB 封顶标注真值)", "Weights MXFP8 SQNR (dB, capped at 100 w/ exact label)"))
        ax2.set_title(_txt(lang, "权重 MXFP8 清晰度：是否命中 FP8 离散网格", "Weight MXFP8 SQNR (FP8-Grid vs Continuous)"))
        ax2.legend(loc="upper left", fontsize=8.3)
    else:
        ax2.text(0.5, 0.5, "No weight profiles available", ha="center", va="center", transform=ax2.transAxes)

    fig.tight_layout()
    return _save_fig(fig, os.path.join(out_dir, "figures", "06_e8m0_scales_and_fp8_grid_weights.png"), dpi)


def _plot_07_layerwise_profiles(db: Dict[str, Any], model_name: str, precision: str, step: int, lang: str, out_dir: str, dpi: int) -> Optional[str]:
    lw_rows = collect_layerwise_records(db, precision=precision, step=step)
    if not lw_rows:
        return None
    layers = sorted({v for r in lw_rows if (v := _parse_layer_int(r["layer"])) is not None})
    if len(layers) < 2:
        return None

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0))
    specs = [
        ("rms", True, _txt(lang, "各层 RMS 量级演变", "Layer-wise RMS"), "RMS (log)"),
        ("excess_kurtosis", True, _txt(lang, "各层超额峰度 (重尾程度) 演变", "Layer-wise Excess Kurtosis"), "Kurtosis + 1 (log)"),
        ("chan_absmax_max_over_med", True, _txt(lang, "各层按列通道极差 (ChanMax/Med)", "Layer-wise Channel Disparity"), "ChanMax/Med (log)"),
        ("mxfp8_min_sqnr_db", False, _txt(lang, "各层 MXFP8 最低清晰度 (dB)", "Layer-wise Min MXFP8 SQNR (dB)"), "SQNR (dB)"),
    ]
    preferred_series = [
        ("ffn.experts.down_proj", "activation", "#2563eb", "moe.down | act"),
        ("attn.wq_a", "activation", "#0284c7", "wq_a | act"),
        ("ffn.experts.gate_up_proj", "activation_grad", "#dc2626", "moe.gate_up | grad"),
        ("attn.wq_b", "activation_grad", "#f97316", "wq_b | grad"),
        ("ffn.experts.down_proj", "activation_grad", "#9333ea", "moe.down | grad"),
    ]
    markers = ["o", "s", "^", "v", "D", "P"]
    # Build one representative row per (module, operand) present in lw_rows for model-agnostic picking
    first_by_mo: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in lw_rows:
        k = (r["module"], r["operand"])
        if k not in first_by_mo:
            first_by_mo[k] = r
    picked_series = _pick_diverse_archetypes(list(first_by_mo.values()), preferred_series, n=5)
    series_defs = [
        (r["module"], r["operand"], col, markers[idx % len(markers)], lbl)
        for idx, (r, col, lbl) in enumerate(picked_series)
    ]

    # Use evenly spaced categorical x-positions when layer IDs are sparse (e.g. Kimi-K3 L01 & L92 or Qwen L00/L18/L35)
    sparse_layers = (layers[-1] - layers[0]) > 2 * len(layers)
    x_map = {lyr: (idx if sparse_layers else lyr) for idx, lyr in enumerate(layers)}

    for ax, (field, use_log, title, ylabel) in zip(axes.ravel(), specs):
        for mod, op, col, mk, lbl in series_defs:
            xs, ys = [], []
            for lyr in layers:
                hit = next((r for r in lw_rows if _parse_layer_int(r["layer"]) == lyr and r["module"] == mod and r["operand"] == op), None)
                if hit is not None:
                    v = float(hit[field])
                    if field == "excess_kurtosis":
                        v = max(v, 0.0) + 1.0
                    elif use_log:
                        v = max(v, 1e-9)
                    xs.append(x_map[lyr])
                    ys.append(v)
            if xs:
                ax.plot(xs, ys, marker=mk, ms=5.5, lw=2.1, color=col, label=lbl)
        if use_log:
            ax.set_yscale("log")
        if field == "mxfp8_min_sqnr_db":
            ax.axhline(30.0, color="#64748b", ls="--", lw=1.1, alpha=0.7)
        ax.set_xticks([x_map[l] for l in layers])
        ax.set_xticklabels([f"L{l:02d}" for l in layers])
        if sparse_layers:
            ax.set_xlim(-0.35, len(layers) - 0.65)
        ax.set_xlabel(_txt(lang, "Transformer 层深", "Layer Index"))
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="best", fontsize=8.2)

    fig.suptitle(
        _txt(lang, f"{model_name} 跨层数值特征演进 (L{layers[0]:02d} → L{layers[-1]:02d}, {precision.upper()} Step {step})", f"{model_name} Layer-wise Numerical Evolution ({precision.upper()} Step {step})"),
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, os.path.join(out_dir, "figures", "07_layerwise_depth_profiles.png"), dpi)


def _plot_08_step_evolution(all_agg: List[Dict[str, Any]], model_name: str, precision: str, lang: str, out_dir: str, dpi: int) -> Optional[str]:
    sub = dedup_primary_roles([r for r in all_agg if r["precision"] == precision])
    steps = sorted({r["step"] for r in sub})
    if len(steps) < 2:
        return None
    import matplotlib.pyplot as plt

    markers = ["o", "^", "s", "D", "v"]
    latest_rows = [r for r in sub if r["step"] == steps[-1]]
    grad_pref = [
        ("attn.wq_a", "activation_grad", "#2563eb", "wq_a | grad"),
        ("attn.wq_b", "activation_grad", "#dc2626", "wq_b | grad"),
        ("ffn.experts.down_proj", "activation_grad", "#9333ea", "moe.down | grad"),
        ("ffn.experts.gate_up_proj", "activation_grad", "#ea580c", "moe.gate_up | grad"),
    ]
    grad_candidates = [r for r in latest_rows if "grad" in r["operand"]]
    grad_series = [
        (r["module"], r["operand"], col, markers[i % len(markers)], lbl)
        for i, (r, col, lbl) in enumerate(_pick_diverse_archetypes(grad_candidates or latest_rows, grad_pref, n=4))
    ]
    mixed_pref = [
        ("ffn.experts.down_proj", "activation", "#2563eb", "moe.down | act"),
        ("attn.wq_a", "activation", "#0284c7", "wq_a | act"),
        ("attn.wq_b", "activation_grad", "#dc2626", "wq_b | grad"),
        ("ffn.experts.gate_up_proj", "activation_grad", "#ea580c", "moe.gate_up | grad"),
        ("ffn.experts.down_proj", "activation_grad", "#9333ea", "moe.down | grad"),
    ]
    mixed_series = [
        (r["module"], r["operand"], col, markers[i % len(markers)], lbl)
        for i, (r, col, lbl) in enumerate(_pick_diverse_archetypes(latest_rows, mixed_pref, n=5))
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9))
    panels = [
        (axes[0], "rms", True, _txt(lang, "训练步数演进：反向梯度量级变化", "Gradient RMS Across Steps"), "RMS (log)", grad_series),
        (axes[1], "excess_kurtosis", True, _txt(lang, "训练步数演进：重尾峰度变化", "Heavy-Tail Kurtosis Across Steps"), "Kurtosis + 1 (log)", mixed_series),
        (axes[2], "mxfp8_min_sqnr_db", False, _txt(lang, "训练步数演进：MXFP8 最低 SQNR", "Min MXFP8 SQNR Across Steps"), "SQNR (dB)", mixed_series),
    ]

    sparse_steps = (steps[-1] - steps[0]) > 4 * len(steps)
    sx_map = {st: (idx if sparse_steps else st) for idx, st in enumerate(steps)}

    for ax, field, use_log, title, ylabel, series in panels:
        for mod, op, col, mk, lbl in series:
            xs, ys = [], []
            for st in steps:
                hit = next((r for r in sub if r["step"] == st and r["module"] == mod and r["operand"] == op), None)
                if hit is not None:
                    v = float(hit[field])
                    if field == "excess_kurtosis":
                        v = max(v, 0.0) + 1.0
                    elif use_log:
                        v = max(v, 1e-9)
                    xs.append(sx_map[st])
                    ys.append(v)
            if xs:
                ax.plot(xs, ys, marker=mk, ms=6.0, lw=2.2, color=col, label=lbl)
        if use_log:
            ax.set_yscale("log")
        ax.set_xticks([sx_map[s] for s in steps])
        ax.set_xticklabels([f"Step {s}" for s in steps])
        if sparse_steps:
            ax.set_xlim(-0.35, len(steps) - 0.65)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="best", fontsize=8.2)

    fig.suptitle(
        _txt(lang, f"{model_name} 训练步数动态轨迹 ({precision.upper()}, Steps {steps})", f"{model_name} Training Step Evolution ({precision.upper()})"),
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, os.path.join(out_dir, "figures", "08_training_step_evolution.png"), dpi)


def _plot_09_moe_routing(db: Dict[str, Any], model_name: str, precision: str, lang: str, out_dir: str, dpi: int) -> Optional[str]:
    moe = collect_moe_routing_stats(db, precision=precision)
    if not moe["by_step"] and not moe["all_lengths"]:
        return None
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9))

    # Left: Distribution of per-expert token counts
    ax = axes[0]
    if moe["all_lengths"]:
        arr = np.array(moe["all_lengths"], dtype=float)
        bins = min(35, max(8, int(math.sqrt(len(arr)))))
        ax.hist(arr, bins=bins, color="#2563eb", alpha=0.80, edgecolor="#ffffff")
        ax.axvline(float(np.median(arr)), color="#dc2626", ls="--", lw=1.5, label=f"Median={np.median(arr):.0f}")
        ax.axvline(float(np.mean(arr)), color="#059669", ls=":", lw=1.5, label=f"Mean={np.mean(arr):.0f}")
        ax.set_xlabel(_txt(lang, "单个专家分到的 Token 数", "Tokens per Expert Group"))
        ax.set_ylabel(_txt(lang, "频次 (跨层×跨卡×跨步)", "Frequency"))
        ax.set_title(_txt(lang, f"MoE 专家 Token 长度分布 (n={len(arr)})", f"MoE Expert Token Length Dist (n={len(arr)})"))
        ax.legend(loc="upper right", fontsize=8.5)
    else:
        ax.text(0.5, 0.5, "No per-layer lengths", ha="center", va="center", transform=ax.transAxes)

    # Middle: Non-32 / Non-64 / Empty group rates across steps
    ax = axes[1]
    if moe["by_step"]:
        st_rows = moe["by_step"]
        x = np.arange(len(st_rows))
        w = 0.25
        n32 = [r["non32_pct"] for r in st_rows]
        n64 = [r["non64_pct"] for r in st_rows]
        zg = [r["zero_grp_pct"] for r in st_rows]
        b1 = ax.bar(x - w, n32, width=w, color="#2563eb", alpha=0.88, label=_txt(lang, "非 32 倍数 (%)", "Non-mult32 (%)"))
        b2 = ax.bar(x, n64, width=w, color="#f59e0b", alpha=0.88, label=_txt(lang, "非 64 倍数 (%)", "Non-mult64 (%)"))
        b3 = ax.bar(x + w, zg, width=w, color="#dc2626", alpha=0.88, label=_txt(lang, "空专家组 (%)", "Empty Group (%)"))
        for bars in (b1, b2, b3):
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=7.8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Step {r['step']}\n(imbal={r['imbalance']:.2f}x)" for r in st_rows])
        ax.set_ylim(0, 108)
        ax.set_ylabel(_txt(lang, "专家组占比 (%)", "Expert Group Share (%)"))
        ax.set_title(_txt(lang, "MoE 非对齐长度 & 空专家组统计", "MoE Unaligned Lengths & Empty Groups"))
        ax.legend(loc="upper right", fontsize=8.0)

    # Right: Layer-wise MoE imbalance (categorical spacing so sparse layers like L01/L46/L92 render cleanly)
    ax = axes[2]
    if moe["layer_summary"]:
        ls = moe["layer_summary"]
        lyrs = [r["layer"] for r in ls]
        x_pos = np.arange(len(ls))
        imb = [r["mean_imbalance"] for r in ls]
        zgp = [r["zero_grp_pct"] for r in ls]
        ax.bar(x_pos, imb, width=0.58, color="#0ea5e9", alpha=0.82, label=_txt(lang, "负载不均衡比 (Max/Mean)", "Imbalance (Max/Mean)"))
        ax.axhline(1.0, color="#64748b", ls="--", lw=1.1)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"L{l:02d}" for l in lyrs])
        ax.set_ylabel(_txt(lang, "不均衡比 Max/Mean", "Imbalance (Max/Mean)"))
        ax.set_title(_txt(lang, "各层 MoE 路由负载不均衡与空组率", "Per-Layer MoE Imbalance & Empty Rate"))
        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.plot(x_pos, zgp, color="#dc2626", marker="o", lw=2.0, label=_txt(lang, "空组率 (%)", "Empty Group (%)"))
        ax_r.set_ylabel(_txt(lang, "空专家组占比 (%)", "Empty Group (%)"), color="#dc2626")
        ax_r.grid(False)
        lines1, lbl1 = ax.get_legend_handles_labels()
        lines2, lbl2 = ax_r.get_legend_handles_labels()
        ax.legend(lines1 + lines2, lbl1 + lbl2, loc="upper left", fontsize=8.0)
    else:
        ax.text(0.5, 0.5, "No per-layer MoE stats", ha="center", va="center", transform=ax.transAxes)

    fig.suptitle(
        _txt(lang, f"{model_name} MoE 路由分布、非对齐块边界与空专家组分析", f"{model_name} MoE Routing, Unaligned Lengths & Empty Groups"),
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, os.path.join(out_dir, "figures", "09_moe_routing_and_alignment.png"), dpi)


# ---------------------------------------------------------------------------
# Tier 2 Figures (10..13) — Optional Raw .pt Tensor X-Ray Microscope
# ---------------------------------------------------------------------------


def _max_abs_pool_2d(mat_2d, target_h: int = 128, target_w: int = 256):
    """Block max-abs downsampling so even 1-pixel outlier columns in 32K-wide matrices stay razor sharp."""
    import numpy as np

    a = np.abs(mat_2d)
    H, W = a.shape
    bh = max(1, H // target_h)
    bw = max(1, W // target_w)
    nh = H // bh
    nw = W // bw
    trimmed = a[: nh * bh, : nw * bw]
    return trimmed.reshape(nh, bh, nw, bw).max(axis=(1, 3))


def _load_one_dsv41_tensor(raw_root: str, entry_snapshot: str, prec: str, step_dir: str, rank_dir: str, layer_dir: str, module: str, operand: str):
    """Load and canonically orient one DeepSeek V4.1 .pt tensor on CPU."""
    from .adapters import extract_dsv41_canonical_active, load_dsv41_reader

    pt_path = os.path.join(raw_root, prec, "module_dump", step_dir, rank_dir, layer_dir, module, f"{operand}.pt")
    if not os.path.isfile(pt_path):
        return None
    read_operands, restore = load_dsv41_reader(entry_snapshot)
    raw = read_operands.load(pt_path, dequantize=False)
    meta = raw.get("metadata") or {}
    events = {e["id"]: e for e in meta.get("producer_events", [])}
    for rec in raw["records"]:
        if rec.get("skipped"):
            continue
        val = read_operands.decode(rec, meta)
        if val is None or val.numel() == 0:
            continue
        role = rec.get("consumer_role", "forward")
        ev = events.get((rec.get("provenance") or {}).get("producer_id"))
        x_act, g_ends, moe_info, _ = extract_dsv41_canonical_active(val.float(), rec, ev, operand, role, restore)
        return x_act, g_ends, moe_info
    return None


def _load_tier2_representative_tensors(
    raw_root: str,
    entry_snapshot: Optional[str],
    step: int,
    raw_layer: str,
    raw_rank: str,
    lang: str,
) -> Tuple[List[Tuple[str, str, str, Any]], Optional[str], str]:
    """Load up to 4 representative 2D/3D raw tensors from dsv41, ctlab_manifest (Qwen), kimi_gmm (Kimi-K3), or generic dumps."""
    from .adapters import DeepSeekV41Adapter, detect_adapter

    step_dir = f"step_{step:04d}"
    snap = entry_snapshot or os.path.join(raw_root, "bf16", "entry_snapshot")
    if not os.path.isdir(snap):
        snap = os.path.join(raw_root, "mxfp8", "entry_snapshot")

    # Fast dedicated path for DeepSeek V4.1 .pt layout
    if os.path.isdir(snap) and (
        os.path.isdir(os.path.join(raw_root, "bf16", "module_dump"))
        or os.path.isdir(os.path.join(raw_root, "mxfp8", "module_dump"))
    ):
        targets = [
            ("ffn.experts.down_proj", "activation", _txt(lang, "moe.down_proj 激活", "moe.down_proj Act")),
            ("attn.wq_a", "activation", _txt(lang, "attn.wq_a 激活 (固定大数列)", "attn.wq_a Act")),
            ("ffn.experts.gate_up_proj", "activation_grad", _txt(lang, "moe.gate_up 梯度 (按行爆发)", "moe.gate_up Grad")),
            ("attn.wq_b", "weights", _txt(lang, "attn.wq_b 权重 (均匀对照)", "attn.wq_b Weights")),
        ]
        loaded: List[Tuple[str, str, str, Any]] = []
        for mod, op, title in targets:
            res = _load_one_dsv41_tensor(raw_root, snap, "bf16", step_dir, raw_rank, raw_layer, mod, op)
            if res is not None:
                loaded.append((mod, op, title, res[0]))
        return loaded, snap, "dsv41"

    # Generic adapter path (Qwen ctlab_manifest, Kimi-K3 kimi_gmm, generic dirs)
    adapter = detect_adapter(
        root=raw_root,
        steps=[step_dir],
        ranks=[raw_rank],
        layers=[raw_layer],
        include_attention=False,
    )
    if isinstance(adapter, DeepSeekV41Adapter):
        return [], None, "dsv41"
    units = adapter.discover_units()
    # If requested raw_layer wasn't present (e.g. Kimi-K3 has layer_01/46/92, not layer_00), retry without layer filter
    if not units:
        adapter = detect_adapter(root=raw_root, steps=[step_dir], include_attention=False)
        units = adapter.discover_units()
    if not units:
        adapter = detect_adapter(root=raw_root, include_attention=False)
        units = adapter.discover_units()
    if not units:
        return [], None, adapter.format_name

    pool: List[Tuple[str, str, Any]] = []
    seen_mo: set[Tuple[str, str]] = set()
    for u in units:
        for item in adapter.iter_unit_tensors(u, device="cpu"):
            t = item.tensor
            if t.ndim < 2 or t.numel() == 0:
                continue
            mod = str(item.identity.get("module", "unknown"))
            op = str(item.identity.get("operand", "unknown"))
            if (mod, op) in seen_mo:
                continue
            seen_mo.add((mod, op))
            pool.append((mod, op, t.float()))
        if len(pool) >= 28:
            break

    # Pick 4 diverse tensors: prioritized activation, second activation or output_activation, activation_grad, weights
    preferred_pairs = [
        ("ffn.experts.down_proj", "activation"),
        ("mlp.down_proj", "activation"),
        ("self_attn.q_proj", "activation"),
        ("mlp.gate_proj", "activation"),
        ("ffn.experts.down_proj", "activation_grad"),
        ("mlp.down_proj", "activation_grad"),
        ("mlp.gate_proj", "activation_grad"),
        ("ffn.experts.down_proj", "weights"),
        ("mlp.down_proj", "weights"),
        ("ffn.experts.down_proj", "output_activation"),
    ]
    chosen: List[Tuple[str, str, str, Any]] = []
    used: set[Tuple[str, str]] = set()
    for mod, op in preferred_pairs:
        hit = next((x for x in pool if x[0] == mod and x[1] == op), None)
        if hit is not None and (hit[0], hit[1]) not in used:
            chosen.append((hit[0], hit[1], short_label(hit[0], hit[1]), hit[2]))
            used.add((hit[0], hit[1]))
            if len(chosen) >= 4:
                break
    for mod, op, t in pool:
        if len(chosen) >= 4:
            break
        if (mod, op) not in used:
            chosen.append((mod, op, short_label(mod, op), t))
            used.add((mod, op))
    return chosen, None, adapter.format_name


def _plot_tier2_raw_xray(
    raw_root: str,
    entry_snapshot: Optional[str],
    model_name: str,
    step: int,
    raw_layer: str,
    raw_rank: str,
    lang: str,
    out_dir: str,
    dpi: int,
) -> Dict[str, str]:
    """Generate raw-tensor X-ray figures (10..13) + 6-format quantization benchmark (00e) for any supported model dump."""
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    from .metrics import pack_ascend_mxfp8, safe_rms

    step_dir = f"step_{step:04d}"
    loaded, snap, fmt_name = _load_tier2_representative_tensors(
        raw_root=raw_root,
        entry_snapshot=entry_snapshot,
        step=step,
        raw_layer=raw_layer,
        raw_rank=raw_rank,
        lang=lang,
    )
    if not loaded:
        print(f"[viz] Skip Tier 2 raw plots: no 2D/3D tensors found under {raw_root} ({step_dir}/{raw_layer})")
        return {}

    out_figs: Dict[str, str] = {}

    # --- Fig 10: 2D Tensor Outlier X-Ray Heatmaps (log10 max-abs pooled) ---
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))
    for idx, ax in enumerate(axes.ravel()):
        if idx >= len(loaded):
            ax.axis("off")
            continue
        mod, op, title, ten = loaded[idx]
        arr = ten.detach().cpu().numpy()
        if arr.ndim == 3:
            arr = arr[0]
        pooled = _max_abs_pool_2d(arr, target_h=120, target_w=220)
        nz = pooled[pooled > 0]
        floor_v = float(np.percentile(nz, 2)) if nz.size > 0 else 1e-8
        img = np.log10(np.maximum(pooled, floor_v * 0.1))
        vmin, vmax = float(np.percentile(img, 2)), float(np.max(img))
        im = ax.imshow(img, aspect="auto", cmap="inferno", interpolation="nearest", vmin=vmin, vmax=vmax)
        cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
        cbar.set_label("log10(block max |x|)", fontsize=8.5)
        ax.set_title(f"{title}\nshape={list(arr.shape)}", fontsize=10.5)
        ax.set_xlabel(_txt(lang, "通道维 (Max-Abs 池化压缩显示)", "Channel Dim (max-abs pooled)"))
        ax.set_ylabel(_txt(lang, "Token / 行维", "Token / Row Dim"))

    fig.suptitle(
        _txt(lang, f"{model_name} 真实张量 2D 数值 X-Ray 热力图 ({step_dir} · {raw_layer} · {raw_rank})", f"{model_name} Raw Tensor 2D X-Ray Heatmaps ({step_dir} · {raw_layer} · {raw_rank})"),
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_figs["fig10_raw_2d_xray"] = _save_fig(fig, os.path.join(out_dir, "figures", "10_raw_tensor_2d_xray_heatmaps.png"), dpi)

    # --- Fig 11: Real Per-Channel AbsMax & Per-Row RMS Curves ---
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.8))
    chan_picks = [(loaded[0], axes[0, 0], "#2563eb"), (loaded[1] if len(loaded) > 1 else loaded[0], axes[0, 1], "#0284c7")]
    for (mod, op, title, ten), ax, col in chan_picks:
        arr = ten.detach().cpu().numpy()
        if arr.ndim == 3:
            arr = arr[0]
        cmax = np.max(np.abs(arr), axis=0)
        med = float(np.median(cmax)) + 1e-12
        ax.plot(np.arange(len(cmax)), cmax, color=col, lw=0.9, alpha=0.85)
        ax.axhline(med, color="#059669", ls="--", lw=1.3, label=f"Median={med:.3e}")
        top_idx = np.argsort(cmax)[-5:]
        ax.scatter(top_idx, cmax[top_idx], color="#dc2626", s=28, zorder=4, label=f"Top-5 Max={cmax[top_idx[-1]]:.2e} ({cmax[top_idx[-1]]/med:.1f}x)")
        ax.set_yscale("log")
        ax.set_xlabel(_txt(lang, "通道索引 (Channel Index)", "Channel Index"))
        ax.set_ylabel("Per-Channel AbsMax (log)")
        ax.set_title(f"{short_label(mod, op)} — " + _txt(lang, "逐通道峰值曲线", "Per-Channel AbsMax Profile"))
        ax.legend(loc="upper right", fontsize=8.3)

    grad_entry = next((x for x in loaded if "grad" in x[1]), loaded[2] if len(loaded) > 2 else loaded[0])
    row_picks = [
        (grad_entry, axes[1, 0], "#dc2626"),
        (loaded[0], axes[1, 1], "#2563eb"),
    ]
    for (mod, op, title, ten), ax, col in row_picks:
        arr = ten.detach().cpu().numpy()
        if arr.ndim == 3:
            arr = arr[0]
        rrms = np.sqrt(np.mean(arr.astype(np.float64) ** 2, axis=1))
        nz_r = rrms[rrms > 0]
        med = float(np.median(nz_r)) if nz_r.size > 0 else 1e-12
        ax.plot(np.arange(len(rrms)), np.maximum(rrms, med * 1e-4), color=col, lw=0.95, alpha=0.88)
        ax.axhline(med, color="#059669", ls="--", lw=1.3, label=f"Active Median={med:.2e}")
        z_cnt = int(np.sum(rrms == 0))
        ax.set_yscale("log")
        ax.set_xlabel(_txt(lang, "Token 行索引 (Row Index)", "Token / Row Index"))
        ax.set_ylabel("Per-Row RMS (log)")
        ax.set_title(f"{short_label(mod, op)} — " + _txt(lang, f"逐行 RMS 曲线 (全零行={z_cnt}/{len(rrms)})", f"Per-Row RMS (Zero Rows={z_cnt}/{len(rrms)})"))
        ax.legend(loc="upper right", fontsize=8.3)

    fig.suptitle(
        _txt(lang, f"{model_name} 真实逐通道峰值与逐行能量曲线 ({step_dir} · {raw_layer})", f"{model_name} Per-Channel AbsMax & Per-Row RMS ({step_dir} · {raw_layer})"),
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_figs["fig11_raw_chan_row"] = _save_fig(fig, os.path.join(out_dir, "figures", "11_raw_channel_and_row_curves.png"), dpi)

    # --- Fig 12: Real Block-32 High-Crest Microscope + Quantization Error Scatter ---
    ten0_lbl = short_label(loaded[0][0], loaded[0][1])
    ten0 = loaded[0][3]
    if ten0.ndim == 3:
        ten0 = ten0[0]
    pk = pack_ascend_mxfp8(ten0, axis=-1, fp8_dtype_name="float8_e4m3fn", block_size=32, scale_rule="ocp_floor")
    deq0 = pk["dequantized"]
    _, C0 = ten0.shape
    n_blk = C0 // 32
    if n_blk > 0:
        blks_orig = ten0[:, : n_blk * 32].reshape(-1, 32)
        blks_deq = deq0[:, : n_blk * 32].reshape(-1, 32)
        bmax = blks_orig.abs().amax(dim=-1)
        brms = safe_rms(blks_orig, dim=-1).clamp_min(1e-12)
        crest = torch.where(bmax > 0, bmax / brms, torch.zeros_like(bmax))
        nz_crest_idx = torch.nonzero(bmax > 0, as_tuple=False).reshape(-1)
    else:
        nz_crest_idx = torch.empty((0,), dtype=torch.long)
    if nz_crest_idx.numel() > 0:
        _, order_c = torch.sort(crest[nz_crest_idx])
        pick_pos = min(len(order_c) - 1, int(0.999 * len(order_c)))
        blk_idx = int(nz_crest_idx[order_c[pick_pos]].item())
        bo = blks_orig[blk_idx].detach().cpu().numpy()
        bd = blks_deq[blk_idx].detach().cpu().numpy()
        blk_crest = float(crest[blk_idx].item())
        blk_max = float(np.max(np.abs(bo)))
        e8m0_exp = math.floor(math.log2(max(blk_max, 1e-30))) - 8
        blk_scale = 2.0 ** e8m0_exp
        sub_thr = blk_scale * (2.0 ** -6)
        zero_thr = blk_scale * (2.0 ** -9)
        y_floor = max(min(zero_thr * 0.25, 1e-7), 1e-12)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6))
        idx32 = np.arange(32)
        ax1.bar(idx32 - 0.18, np.maximum(np.abs(bo), y_floor), width=0.36, color="#2563eb", alpha=0.88, label=_txt(lang, "原始高精度 |x|", "Original |x|"))
        ax1.bar(idx32 + 0.18, np.maximum(np.abs(bd), y_floor), width=0.36, color="#f97316", alpha=0.88, label=_txt(lang, "MXFP8 反量化 |q|", "MXFP8 Dequant |q|"))
        ax1.axhline(sub_thr, color="#d97706", ls="--", lw=1.3, label=f"FP8 subnormal ({sub_thr:.2e})")
        ax1.axhline(zero_thr, color="#dc2626", ls=":", lw=1.4, label=f"FP8 zero-flush ({zero_thr:.2e})")
        ax1.set_yscale("log")
        ax1.set_xlabel(_txt(lang, "块内元素位置 (0..31)", "Element Position in Block-32 (0..31)"))
        ax1.set_ylabel("|x| (log)")
        ax1.set_title(
            _txt(
                lang,
                f"真实高 Crest 块解剖 ({ten0_lbl}, Crest={blk_crest:.2f}, E8M0 scale=2^{e8m0_exp})",
                f"Real High-Crest Block-32 Anatomy ({ten0_lbl}, Crest={blk_crest:.2f}, scale=2^{e8m0_exp})",
            )
        )
        ax1.legend(loc="upper right", fontsize=8.2)

        # Right: Real quantization error vs |x| scatter (25K sampled elements)
        flat_o = ten0.reshape(-1).detach().cpu().numpy()
        flat_d = deq0.reshape(-1).detach().cpu().numpy()
        nz_mask = np.abs(flat_o) > 0
        flat_o, flat_d = flat_o[nz_mask], flat_d[nz_mask]
        rng = np.random.default_rng(42)
        n_samp = min(25000, len(flat_o))
        sel = rng.choice(len(flat_o), size=n_samp, replace=False)
        abs_o = np.abs(flat_o[sel])
        abs_err = np.abs(flat_o[sel] - flat_d[sel])
        rel_err = abs_err / np.maximum(abs_o, 1e-12) * 100.0
        flushed = flat_d[sel] == 0.0

        ax2.scatter(abs_o[~flushed], rel_err[~flushed], s=5, alpha=0.28, color="#2563eb", label=_txt(lang, "正常量化点", "Normal FP8 points"))
        if np.any(flushed):
            ax2.scatter(abs_o[flushed], rel_err[flushed], s=14, alpha=0.85, color="#dc2626", marker="x", label=_txt(lang, "块内下溢归零点 (100% 误差)", "Zero-flushed (100% err)"))
        ax2.axhline(6.25, color="#059669", ls="--", lw=1.2, label=_txt(lang, "E4M3 正常最大相对步长 (6.25%)", "E4M3 normal max step (6.25%)"))
        ax2.set_xscale("log")
        ax2.set_ylim(-2, 110)
        ax2.set_xlabel(_txt(lang, "原始幅值 |x| (对数)", "Original Magnitude |x| (log)"))
        ax2.set_ylabel(_txt(lang, "相对量化误差 |x - q| / |x| (%)", "Relative Quant Error (%)"))
        ax2.set_title(_txt(lang, f"{ten0_lbl} 实测 MXFP8 相对误差散点图", f"{ten0_lbl} MXFP8 Relative Error Scatter"))
        ax2.legend(loc="upper right", fontsize=8.2)

        fig.tight_layout()
        out_figs["fig12_raw_block32"] = _save_fig(fig, os.path.join(out_dir, "figures", "12_raw_block32_microscope_and_error.png"), dpi)

    # --- Fig 13: Real BF16 vs MXFP8 (dequantized) distribution overlay (dsv41 dual-precision only) ---
    if fmt_name == "dsv41" and snap:
        fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.8))
        any_overlay = False
        for idx, ax in enumerate(axes.ravel()):
            if idx >= len(loaded):
                ax.axis("off")
                continue
            mod, op, title, bf_ten = loaded[idx]
            mx_res = _load_one_dsv41_tensor(raw_root, snap, "mxfp8", step_dir, raw_rank, raw_layer, mod, op)
            if mx_res is None:
                ax.text(0.5, 0.5, f"No MXFP8 file for {mod}/{op}", ha="center", va="center", transform=ax.transAxes)
                continue
            any_overlay = True
            bf_a = np.abs(bf_ten.reshape(-1).detach().cpu().numpy())
            mx_a = np.abs(mx_res[0].reshape(-1).detach().cpu().numpy())
            bf_nz = np.log10(bf_a[bf_a > 0])
            mx_nz = np.log10(mx_a[mx_a > 0])
            if bf_nz.size == 0 or mx_nz.size == 0:
                continue
            lo = float(min(np.percentile(bf_nz, 0.2), np.percentile(mx_nz, 0.2)))
            hi = float(max(np.max(bf_nz), np.max(mx_nz)))
            bins = np.linspace(lo, hi, 60)
            ax.hist(bf_nz, bins=bins, density=True, alpha=0.45, color="#2563eb", label=f"BF16 (RMS={float(safe_rms(bf_ten).item()):.2e})")
            ax.hist(mx_nz, bins=bins, density=True, alpha=0.45, color="#ea580c", label=f"MXFP8 (RMS={float(safe_rms(mx_res[0]).item()):.2e})")
            ax.set_xlabel("log10(|x|)")
            ax.set_ylabel(_txt(lang, "概率密度", "Density"))
            ax.set_title(f"{short_label(mod, op)} — BF16 vs MXFP8 ({step_dir} {raw_layer})")
            ax.legend(loc="upper left", fontsize=8.3)

        if any_overlay:
            fig.suptitle(
                _txt(lang, f"{model_name} 独立训练后分布对照：BF16 vs MXFP8 ({step_dir} · {raw_layer})", f"{model_name} BF16 vs MXFP8 Distribution Overlay ({step_dir} · {raw_layer})"),
                fontsize=13.5,
                fontweight="bold",
                y=1.01,
            )
            fig.tight_layout()
            out_figs["fig13_bf16_vs_mxfp8"] = _save_fig(fig, os.path.join(out_dir, "figures", "13_raw_bf16_vs_mxfp8_overlay.png"), dpi)
        else:
            plt.close(fig)

    # --- Fig 00e: Universal Multi-Format Quantization Precision Benchmark ---
    from .metrics import safe_sqnr_metrics

    fmt_names = ["FP16", "BF16", "INT8 (Per-Tensor)", "FP8 (Per-Tensor)", "FP8 (Per-Row)", "MXFP8 (Block-32)"]
    fmt_colors = ["#0ea5e9", "#059669", "#9333ea", "#dc2626", "#f59e0b", "#2563eb"]
    bench_rows: List[Dict[str, Any]] = []
    sqnr_mat: List[List[float]] = []
    rell2_mat: List[List[float]] = []
    op_labels: List[str] = []

    for mod, op, _, ten in loaded:
        xf = ten.float()
        if xf.ndim == 3:
            xf = xf[0]
        lbl = short_label(mod, op)
        op_labels.append(lbl)
        cur_sqnr: List[float] = []
        cur_l2: List[float] = []

        # 1. FP16
        q_fp16 = xf.to(torch.float16).float()
        q_fp16 = torch.where(torch.isfinite(q_fp16), q_fp16, torch.zeros_like(q_fp16))
        # 2. BF16
        q_bf16 = xf.to(torch.bfloat16).float()
        # 3. INT8 Symmetric Per-Tensor
        amax_t = float(xf.abs().max().item())
        sc_int8 = max(amax_t / 127.0, 1e-30)
        q_int8_t = torch.round(xf / sc_int8).clamp(-127.0, 127.0) * sc_int8
        # 4. FP8 E4M3 Per-Tensor
        sc_t = max(amax_t / 448.0, 1e-30)
        q_fp8_t = (xf / sc_t).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sc_t
        # 5. FP8 E4M3 Per-Row
        amax_r = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
        sc_r = amax_r / 448.0
        q_fp8_r = (xf / sc_r).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sc_r
        # 6. MXFP8 E4M3 Block-32 (Ascend ocp_floor, axis=-1)
        q_mx = pack_ascend_mxfp8(xf, axis=-1, fp8_dtype_name="float8_e4m3fn", block_size=32, scale_rule="ocp_floor")["dequantized"]

        nz_mask = xf != 0
        nz_cnt = max(int(nz_mask.sum().item()), 1)
        for fname, q in zip(fmt_names, [q_fp16, q_bf16, q_int8_t, q_fp8_t, q_fp8_r, q_mx]):
            sq, rl2, cos = safe_sqnr_metrics(xf, q)
            mae = float((xf - q).abs().mean().item())
            max_e = float((xf - q).abs().max().item())
            zf = float((nz_mask & (q == 0)).sum().item()) / nz_cnt * 100.0
            cur_sqnr.append(min(sq, 80.0))
            cur_l2.append(max(rl2 * 100.0, 1e-4))
            bench_rows.append(
                {
                    "operand": lbl,
                    "format": fname,
                    "sqnr_db": round(sq, 2),
                    "rel_l2_pct": round(rl2 * 100.0, 4),
                    "cosine_sim": round(cos, 6),
                    "mae": round(mae, 8),
                    "max_abs_err": round(max_e, 8),
                    "zero_flush_pct": round(zf, 4),
                }
            )
        sqnr_mat.append(cur_sqnr)
        rell2_mat.append(cur_l2)

    if bench_rows:
        _write_csv(
            os.path.join(out_dir, "tables", "00b_quant_format_benchmark.csv"),
            bench_rows,
            ["operand", "format", "sqnr_db", "rel_l2_pct", "cosine_sim", "mae", "max_abs_err", "zero_flush_pct"],
        )
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.8))
        x = np.arange(len(op_labels))
        w = 0.82 / len(fmt_names)
        for fi, fname in enumerate(fmt_names):
            off = (fi - (len(fmt_names) - 1) / 2.0) * w
            vs = [sqnr_mat[oi][fi] for oi in range(len(op_labels))]
            vl = [rell2_mat[oi][fi] for oi in range(len(op_labels))]
            b1 = ax1.bar(x + off, vs, width=w * 0.90, color=fmt_colors[fi], alpha=0.88, label=fname)
            ax2.bar(x + off, vl, width=w * 0.90, color=fmt_colors[fi], alpha=0.88, label=fname)
            for bi, b in enumerate(b1):
                tag = ">80" if vs[bi] >= 79.95 else f"{vs[bi]:.1f}"
                ax1.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.8, tag, ha="center", va="bottom", fontsize=7.0, rotation=90)

        ax1.axhline(30.0, color="#64748b", ls="--", lw=1.1, alpha=0.75)
        ax1.set_xticks(x)
        ax1.set_xticklabels(op_labels)
        ax1.set_ylim(0, 94)
        ax1.set_ylabel(_txt(lang, "量化信噪比 SQNR (dB, 越高越清晰; 源为 BF16 时 BF16 为无损 >80)", "Quantization SQNR (dB, higher is better; capped 80)"))
        ax1.set_title(_txt(lang, "多数值格式精度横评：SQNR (dB)", "Multi-Format Precision Benchmark: SQNR (dB)"))
        ax1.legend(loc="upper left", fontsize=7.8, ncol=2)

        ax2.set_yscale("log")
        ax2.set_xticks(x)
        ax2.set_xticklabels(op_labels)
        ax2.set_ylabel(_txt(lang, "相对 L2 误差 % (对数, 越低越好)", "Relative L2 Error % (log, lower is better)"))
        ax2.set_title(_txt(lang, "多数值格式相对误差对比 (说明为何 Per-Tensor INT8/FP8 会崩)", "Relative L2 Error Across Formats (Why Block-32 MXFP8 Matters)"))
        ax2.legend(loc="upper right", fontsize=7.8, ncol=2)

        fig.suptitle(
            _txt(lang, f"{model_name} 通用多精度格式横评 ({step_dir} · {raw_layer} · 实测张量)", f"{model_name} Universal Numeric Format Benchmark ({step_dir} · {raw_layer})"),
            fontsize=13.5,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        out_figs["fig00e_quant_benchmark"] = _save_fig(fig, os.path.join(out_dir, "figures", "00e_quant_format_benchmark.png"), dpi)

    return out_figs


# ---------------------------------------------------------------------------
# Slide-ready presentation notes (Markdown) & offline gallery (HTML)
# ---------------------------------------------------------------------------

FIGURE_META: List[Tuple[str, str, str, str]] = [
    (
        "00a_universal_boxplot_quantiles.png",
        "通用图 0A · 分位数箱线图与幅值阶梯（P1 / P25 / P50 / P75 / P99 / Max）",
        "最通用的统计学分布总览：展示各张量四分位箱体（IQR）、P1–P99 须线、P0.1/P99.9 极尾与中位到极值的动态阶梯。",
        "零门槛一眼看出主体集中范围与极端尾部拉长倍数（动态范围 Dynamic Range 最高超过 6 bits），清晰对比常规正态 ±2.58 RMS 基准。",
    ),
    (
        "00b_sign_sparsity_and_normality.png",
        "通用图 0B · 正负零符号构成 & 偏离正态检验（KS 距离 / Tukey 1.5×IQR / >3σ）",
        "左图展示正数/负数/精确零比例；右图用经典统计指标（KS 距离、箱线图 1.5×IQR 离群率、>3σ 离群率）对比高斯理论值。",
        "量化证明核心激活与梯度显著偏离正态分布（KS 偏离大、离群率远超正态 0.27% / 0.70% 理论基准），不能用普通高斯随机矩阵替代。",
    ),
    (
        "00c_energy_concentration_pareto.png",
        "通用图 0C · 帕累托能量集中度曲线（Top-k% 最大元素占总能量 ∑x² 比例）",
        "采用通用的“二八定律”视角，统计幅值最大的前 0.1% / 1% / 5% 元素主导了多少总平方能量，并与标准高斯理论曲线对比。",
        "汇报最易懂的离群值破坏力证据：高斯分布 Top 0.1% 仅占 1.3% 能量，而重尾激活/梯度中极少数离群点占据了不成比例的巨大能量，一旦截断立即损毁 MatMul 精度。",
    ),
    (
        "00d_universal_histograms_normal_fit.png",
        "通用图 0D · 通用概率分布直方图 vs 同均值同方差正态拟合",
        "最经典的概率密度直方图（对数纵轴兼顾主体与尾部），叠画同均值同标准差的高斯钟形曲线，并标注 KS / W1 / 离群率。",
        "直观呈现“尖峰厚尾”与“左右不对称”的真实形状，让非专业听众也能一眼看清模型真实数据与钟形正态分布的差距。",
    ),
    (
        "00e_quant_format_benchmark.png",
        "通用图 0E · 多数值格式精度横评（FP16 / BF16 / INT8 / Per-Tensor FP8 / Per-Row FP8 / MXFP8）",
        "在同一批真实张量上对比 6 种通用低精度格式的 SQNR (dB) 与 Relative L2 Error (%)。",
        "一图回答“为什么要引入每 32 个数共享缩放的 MXFP8”：在强离群张量上整张量 INT8/FP8 误差飙升，而每 32 个数分块的 MXFP8 能把误差压回 ~3% 以内（~30 dB）；同时暴露 FP16 在极小梯度下的下溢短板。",
    ),
    (
        "01_magnitude_and_exp_spectrum.png",
        "图 1 · 全局量级谱与二进制指数跨度",
        "展示全部算子从 RMS 到 AbsMax 的跨度及二进制 2^e 指数分布。",
        "直观呈现各张量横跨多个数量级的动态跨度：前向激活量级较大，而反向梯度往往贴近低精度下溢边缘。",
    ),
    (
        "02_tail_kurtosis_vs_skewness.png",
        "图 2 · 重尾峰度 vs 偏度四象限",
        "以超额峰度（尖刺重尾）与偏度（正负不对称）定位三大数值族群。",
        "区分极端重尾激活、尖峰重尾反向梯度与接近标准钟形分布的权重，避免把不同性格的张量混为一谈。",
    ),
    (
        "03_directional_outliers_chan_vs_row.png",
        "图 3 · 方向性离群（列极差 vs 行爆发）与零行占比",
        "对比按通道极差（ChanMax/Med）、按行爆发（RowMax/Med）与全零行占比。",
        "对比列方向（通道）极差、行方向（词/Token）爆发与整行全零占比，一眼分清前向与反向截然不同的离群方向。",
    ),
    (
        "04_empirical_ccdf_vs_gaussian.png",
        "图 4 · 真实分布极尾衰减曲线（CCDF 至 1e-6）vs 高斯基准",
        "将真实张量按 RMS 标准化后，把正尾、负尾与同 RMS 标准高斯直接叠画对比。",
        "一眼证明为何“普通高斯随机数据”容易失真：真实重尾张量的极大值可远超 10×~70× RMS，而高斯分布在 5× RMS 处已衰减到百万分之一以下。",
    ),
    (
        "05_mxfp8_bidirectional_sqnr_crest.png",
        "图 5 · MXFP8 双向轴（ax=-1 vs ax=-2）SQNR 与 Block-32 CrestP99",
        "对比同一张量沿通道轴与 token 轴做 32 元素块量化时的清晰度与块内尖刺。",
        "量化敏感方向在前反向发生显著差异：反向梯度普遍怕竖着切块（ax=-2，块内峰值比逼近理论上限 √32≈5.66）。",
    ),
    (
        "06_e8m0_scales_and_fp8_grid_weights.png",
        "图 6 · Ascend E8M0 共享指数码谱 & 权重 MXFP8 清晰度对比",
        "展示 E8M0 缩放码跨度分布，以及各模块权重在不同步数上的量化 SQNR。",
        "一眼区分常规连续权重（~30.5 dB）与命中 FP8 离散网格的特殊权重（>40~70 dB），同时呈现 E8M0 缩放码的实际分布范围。",
    ),
    (
        "07_layerwise_depth_profiles.png",
        "图 7 · 跨层深度演进",
        "追踪 RMS、超额峰度、通道极差与 MXFP8 最低 SQNR 随 Transformer 层深的变化。",
        "展示浅层、中层与末层之间的数值稳定性与离群放大趋势，帮助定位最敏感的层（例如末层梯度大幅萎缩与尖刺暴涨）。",
    ),
    (
        "08_training_step_evolution.png",
        "图 8 · 训练步数动态演进",
        "对比不同采样训练步上梯度量级、重尾波动与 MXFP8 SQNR 的演进轨迹。",
        "追踪前向激活的稳态特征与反向梯度随训练推进的量级与清晰度变化。",
    ),
    (
        "09_moe_routing_and_alignment.png",
        "图 9 · MoE 专家路由分布、非对齐块边界与空专家组",
        "统计 MoE 专家分到的 token 数、不均衡比、非 32/64 倍数率与空组率。",
        "展示 MoE 路由负载不均衡与非 32/64 倍数长度比例，直接指导分组量化与矩阵乘算子的边界测试。",
    ),
    (
        "10_raw_tensor_2d_xray_heatmaps.png",
        "图 10 · 真实张量 2D 数值 X-Ray 热力图",
        "采用 Max-Abs 池化保真绘制真实矩阵的 2D 能量分布，杜绝单列离群被平均模糊。",
        "直观看到真实矩阵里大数是竖条纹（固定列）、横条纹（爆发行）、零散亮点还是均匀背景。",
    ),
    (
        "11_raw_channel_and_row_curves.png",
        "图 11 · 真实单张量逐通道峰值曲线 & 逐行 RMS 曲线",
        "直接画出真实张量的每一列 AbsMax 与每一行 RMS 波形，标出中位数与 Top-5 离群点。",
        "将 2D 热力图转化为精确的 1D 工程曲线，定量展示少数大数列超出中位数的倍数以及全零行分布。",
    ),
    (
        "12_raw_block32_microscope_and_error.png",
        "图 12 · 真实高 Crest 32 元素块显微解剖 & MXFP8 误差散点图",
        "挑出真实数据里 P99.9 高 Crest 32 元素块逐元素对比原值与反量化值，并绘出相对误差散点。",
        "一图讲透 MXFP8 精度损失物理机理：同一 32 元素块内只要出现 1 个超大数，共享 E8M0 指数被迫抬高，导致其余小数精度下降甚至被归零。",
    ),
    (
        "13_raw_bf16_vs_mxfp8_overlay.png",
        "图 13 · 独立训练 30 步对照：BF16 vs MXFP8 实测分布叠加",
        "将 BF16 与 MXFP8 两条独立训练链路在同层同模块的对数幅值分布叠加对比。",
        "直观检验低比特训练 30 步后各算子数值分布是否发生系统性漂移，为定位 1.05% 相对 Loss 误差来源提供分布级证据。",
    ),
]


def write_presentation_outputs(
    db: Dict[str, Any],
    rows: List[Dict[str, Any]],
    out_dir: str,
    model_name: str,
    precision: str,
    step: int,
    table_paths: Dict[str, str],
) -> Tuple[str, str]:
    """Generate slide-ready ``presentation_notes.md`` and offline ``report_gallery.html``."""
    fig_dir = os.path.join(out_dir, "figures")
    existing_figs = [item for item in FIGURE_META if os.path.isfile(os.path.join(fig_dir, item[0]))]

    # Key numeric KPIs directly from analyzed data
    grad_rows = [r for r in rows if r["operand"] == "activation_grad"]
    wt_rows = [r for r in rows if r["operand"] == "weights"]

    worst_sqnr = min(rows, key=lambda r: r["mxfp8_min_sqnr_db"]) if rows else None
    max_kurt = max(rows, key=lambda r: r["excess_kurtosis"]) if rows else None
    min_grad = min(grad_rows, key=lambda r: r["rms"]) if grad_rows else None
    max_chan = max(rows, key=lambda r: r["chan_absmax_max_over_med"]) if rows else None
    grid_cnt = sum(1 for r in wt_rows if r["fp8_grid_enabled"])
    moe_stats = collect_moe_routing_stats(db, precision=precision)
    moe_cur = next((m for m in moe_stats["by_step"] if m["step"] == step), moe_stats["by_step"][-1] if moe_stats["by_step"] else None)

    md_lines = [
        f"# {model_name} 数值特征可视化分析与汇报素材索引",
        "",
        f"- **基准切片**：`{precision.upper()}` · `Step {step}` · 导出图表 **`{len(existing_figs)}`** 张（300 DPI PNG）· 导出数值表格 **`{len(table_paths)}`** 份（CSV）",
        "",
        "## 一、汇报开场核心数据卡片（可直接放首页 PPT）",
        "",
    ]
    if worst_sqnr:
        md_lines.append(f"- **MXFP8 最低清晰度短板**：`{worst_sqnr['label']}` = **`{worst_sqnr['mxfp8_min_sqnr_db']:.2f} dB`**（CrestP99 = `{worst_sqnr['crest_p99_max']:.2f}`）")
    if max_kurt:
        md_lines.append(f"- **全模型最极端重尾张量**：`{max_kurt['label']}` 峰度 = **`{max_kurt['excess_kurtosis']:.1f}`**，偏度 = **`{max_kurt['skewness']:+.2f}`**，AbsMax/RMS = `{max_kurt['absmax_over_rms']:.1f}×`")
    if max_chan:
        md_lines.append(f"- **最强固定通道离群**：`{max_chan['label']}` `ChanMax/Med` = **`{max_chan['chan_absmax_max_over_med']:.1f}×`**")
    if min_grad:
        md_lines.append(f"- **最小量级梯度（下溢风险最高）**：`{min_grad['label']}` RMS = **`{min_grad['rms']:.2e}`**，零行 = `{min_grad['zero_row_pct']:.1f}%`")
    if wt_rows:
        md_lines.append(f"- **权重 FP8 离散网格命中**：**`{grid_cnt}/{len(wt_rows)}`** 组权重命中 FP8 初始网格特征")
    if moe_cur:
        md_lines.append(
            f"- **MoE 路由非对齐边界**：负载不均衡比 **`{moe_cur['imbalance']:.2f}×`**，非 32 倍数 **`{moe_cur['non32_pct']:.1f}%`**，非 64 倍数 **`{moe_cur['non64_pct']:.1f}%`**，空专家组 **`{moe_cur['zero_grp_pct']:.1f}%`**"
        )

    md_lines += ["", "## 二、核心数值总表（Step " + str(step) + " · " + precision.upper() + "）", ""]
    md_lines += [
        "| 算子 | 形状 | RMS | AbsMax | Kurt | Skew | ChanMax/Med | RowMax/Med | ZeroRow% | MXFP8(-1 / -2) | CrestP99(-1 / -2) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['label']}` | `{r['shape']}` | {r['rms']:.2e} | {r['absmax']:.2e} | "
            f"{r['excess_kurtosis']:.1f} | {r['skewness']:+.2f} | {r['chan_absmax_max_over_med']:.1f}× | "
            f"{r['row_rms_max_over_med']:.1f}× | {r['zero_row_pct']:.1f}% | "
            f"{r['mxfp8_sqnr_neg1_db']:.2f} / {r['mxfp8_sqnr_neg2_db']:.2f} dB | "
            f"{r['crest_p99_neg1']:.2f} / {r['crest_p99_neg2']:.2f} |"
        )

    md_lines += ["", "## 三、逐图汇报素材与讲稿要点", ""]
    for fname, title, desc, takeaway in existing_figs:
        md_lines += [
            f"### {title}",
            f"- **图片路径**：`figures/{fname}`",
            f"- **图表内容**：{desc}",
            f"- **汇报要点**：{takeaway}",
            "",
        ]

    md_lines += ["## 四、CSV 数值明细表路径（可直接导入 Excel / PPT）", ""]
    for name, p in table_paths.items():
        md_lines.append(f"- `{name}`: `tables/{os.path.basename(p)}`")

    md_path = os.path.join(out_dir, "presentation_notes.md")
    Path(md_path).write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Offline HTML Gallery
    cards_html = []
    for fname, title, desc, takeaway in existing_figs:
        cards_html.append(
            f"""
            <article class="card">
              <div class="card-head">
                <h2>{html.escape(title)}</h2>
                <a class="dl" href="figures/{html.escape(fname)}" download>下载 300 DPI PNG</a>
              </div>
              <p class="desc">{html.escape(desc)}</p>
              <div class="takeaway"><strong>汇报结论：</strong>{html.escape(takeaway)}</div>
              <div class="img-box">
                <img src="figures/{html.escape(fname)}" alt="{html.escape(title)}" loading="lazy" />
              </div>
            </article>
            """
        )

    kpi_items = []
    if worst_sqnr:
        kpi_items.append((f"{worst_sqnr['mxfp8_min_sqnr_db']:.2f} dB", f"MXFP8 最低清晰度 ({worst_sqnr['label']})"))
    if max_kurt:
        kpi_items.append((f"{max_kurt['excess_kurtosis']:,.1f}", f"最大重尾峰度 ({max_kurt['label']})"))
    if min_grad:
        kpi_items.append((f"{min_grad['rms']:.1e}", f"最小梯度 RMS ({min_grad['label']})"))
    if moe_cur:
        kpi_items.append((f"{moe_cur['non32_pct']:.1f}%", f"MoE 非 32 倍数专家 (不均衡 {moe_cur['imbalance']:.2f}×)"))
    elif max_chan:
        kpi_items.append((f"{max_chan['chan_absmax_max_over_med']:.1f}×", f"最大通道极差 ({max_chan['label']})"))

    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-v">{html.escape(v)}</div><div class="kpi-l">{html.escape(l)}</div></div>'
        for v, l in kpi_items
    )

    gallery_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(model_name)} 数值特征可视化汇报画廊</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; padding: 28px 18px; background: #f1f5f9; color: #0f172a; font-family: system-ui, -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif; }}
    .wrap {{ max-width: 1180px; margin: 0 auto; display: flex; flex-direction: column; gap: 20px; }}
    .hero {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 22px 24px; }}
    h1 {{ margin: 0 0 6px; font-size: 22px; }}
    .sub {{ margin: 0 0 16px; color: #475569; font-size: 13.5px; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; }}
    .kpi {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 14px; }}
    .kpi-v {{ font-size: 20px; font-weight: 700; color: #2563eb; font-family: ui-monospace, SFMono-Regular, monospace; }}
    .kpi-l {{ font-size: 12px; color: #475569; margin-top: 3px; }}
    .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 20px 22px; }}
    .card-head {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }}
    h2 {{ margin: 0; font-size: 16.5px; }}
    .dl {{ font-size: 12px; text-decoration: none; color: #2563eb; background: #eff6ff; border: 1px solid #bfdbfe; padding: 4px 10px; border-radius: 6px; }}
    .desc {{ margin: 6px 0 8px; color: #64748b; font-size: 13px; }}
    .takeaway {{ background: #f8fafc; border-left: 3px solid #2563eb; padding: 8px 12px; font-size: 13px; color: #1e293b; border-radius: 0 6px 6px 0; margin-bottom: 14px; }}
    .img-box {{ text-align: center; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px; overflow-x: auto; }}
    .img-box img {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header class="hero">
      <h1>{html.escape(model_name)} 数值特征可视化汇报画廊</h1>
      <p class="sub">基准切片：{html.escape(precision.upper())} · Step {step} · 共生成 {len(existing_figs)} 张 300 DPI 高清图表与 {len(table_paths)} 份 CSV 数值表（见 <code>tables/</code>、<code>presentation_notes.md</code> 与 <code>metric_glossary.md</code>）</p>
      <div class="kpis">{kpi_html}</div>
    </header>
    {render_glossary_html_section()}
    {''.join(cards_html)}
  </div>
</body>
</html>
"""
    glossary_path = os.path.join(out_dir, "metric_glossary.md")
    Path(glossary_path).write_text(render_glossary_markdown(), encoding="utf-8")

    html_path = os.path.join(out_dir, "report_gallery.html")
    Path(html_path).write_text(gallery_html, encoding="utf-8")
    return md_path, html_path


# ---------------------------------------------------------------------------
# Public orchestrator & CLI
# ---------------------------------------------------------------------------


def generate_visualization_suite(
    profiles_path: str,
    out_dir: str,
    precision: str = "bf16",
    step: Optional[int] = None,
    raw_root: Optional[str] = None,
    entry_snapshot: Optional[str] = None,
    raw_layer: str = "layer_00",
    raw_rank: str = "rank_0",
    lang: str = "auto",
    dpi: int = 300,
    tables_only: bool = False,
) -> Dict[str, Any]:
    """Run full visualization + CSV numeric export + presentation gallery pipeline."""
    with open(profiles_path, "r", encoding="utf-8") as f:
        db = json.load(f)

    model_name = str(db.get("model_name") or "DeepSeek-V4.1")
    agg = db.get("aggregated_profiles") or {}
    all_agg = [_extract_flat_record(k, v) for k, v in sorted(agg.items())]
    if not all_agg:
        raise ValueError(f"No aggregated_profiles found in {profiles_path}")

    precs = sorted({r["precision"] for r in all_agg})
    eff_prec = precision if precision in precs else precs[0]
    avail_steps = sorted({r["step"] for r in all_agg if r["precision"] == eff_prec})
    eff_step = step if (step is not None and step in avail_steps) else avail_steps[-1]

    rows = dedup_primary_roles([r for r in all_agg if r["precision"] == eff_prec and r["step"] == eff_step])

    os.makedirs(out_dir, exist_ok=True)
    table_paths = export_numeric_tables(db, out_dir, precision=eff_prec, step=eff_step)

    fig_paths: Dict[str, str] = {}
    eff_lang = lang
    if not tables_only:
        _, eff_lang = _setup_matplotlib(lang=lang)
        print(f"[viz] Model={model_name} | Slice={eff_prec} step={eff_step} | Chart language='{eff_lang}' | DPI={dpi}")

        tier1_jobs = [
            ("fig00a_boxplot", lambda: _plot_00a_boxplot_quantiles(rows, model_name, eff_step, eff_lang, out_dir, dpi)),
            ("fig00b_sign_normality", lambda: _plot_00b_sign_and_normality(rows, model_name, eff_step, eff_lang, out_dir, dpi)),
            ("fig00c_energy_pareto", lambda: _plot_00c_energy_pareto(rows, model_name, eff_step, eff_lang, out_dir, dpi)),
            ("fig00d_histograms", lambda: _plot_00d_universal_histograms(rows, model_name, eff_step, eff_lang, out_dir, dpi)),
            ("fig01_magnitude_exp", lambda: _plot_01_magnitude_and_exp(rows, model_name, eff_step, eff_lang, out_dir, dpi)),
            ("fig02_tail_quadrant", lambda: _plot_02_tail_quadrant(rows, model_name, eff_step, eff_lang, out_dir, dpi)),
            ("fig03_directional", lambda: _plot_03_directional_outliers(rows, model_name, eff_step, eff_lang, out_dir, dpi)),
            ("fig04_ccdf", lambda: _plot_04_empirical_ccdf(rows, model_name, eff_step, eff_lang, out_dir, dpi)),
            ("fig05_mxfp8_sqnr_crest", lambda: _plot_05_mxfp8_sqnr_and_crest(rows, model_name, eff_step, eff_lang, out_dir, dpi)),
            ("fig06_e8m0_fp8_grid", lambda: _plot_06_e8m0_and_fp8_grid(all_agg, rows, model_name, eff_prec, eff_step, eff_lang, out_dir, dpi)),
            ("fig07_layerwise", lambda: _plot_07_layerwise_profiles(db, model_name, eff_prec, eff_step, eff_lang, out_dir, dpi)),
            ("fig08_step_evolution", lambda: _plot_08_step_evolution(all_agg, model_name, eff_prec, eff_lang, out_dir, dpi)),
            ("fig09_moe_routing", lambda: _plot_09_moe_routing(db, model_name, eff_prec, eff_lang, out_dir, dpi)),
        ]
        for key, fn in tier1_jobs:
            p = fn()
            if p:
                fig_paths[key] = p
                print(f"  [+] {os.path.relpath(p, out_dir)}")

        if raw_root:
            print(f"[viz] Running Tier 2 raw tensor X-ray microscope on {raw_root} ({raw_layer}, {raw_rank})...")
            t2 = _plot_tier2_raw_xray(
                raw_root=raw_root,
                entry_snapshot=entry_snapshot,
                model_name=model_name,
                step=eff_step,
                raw_layer=raw_layer,
                raw_rank=raw_rank,
                lang=eff_lang,
                out_dir=out_dir,
                dpi=dpi,
            )
            for k, p in t2.items():
                fig_paths[k] = p
                print(f"  [+] {os.path.relpath(p, out_dir)}")
            qbench_csv = os.path.join(out_dir, "tables", "00b_quant_format_benchmark.csv")
            if os.path.isfile(qbench_csv):
                table_paths["quant_benchmark"] = qbench_csv

    md_path, html_path = write_presentation_outputs(
        db=db,
        rows=rows,
        out_dir=out_dir,
        model_name=model_name,
        precision=eff_prec,
        step=eff_step,
        table_paths=table_paths,
    )
    glossary_path = os.path.join(out_dir, "metric_glossary.md")
    print(
        f"[viz] Done! Generated {len(fig_paths)} PNG figures + {len(table_paths)} CSV tables:\n"
        f"  - Gallery  : {html_path}\n"
        f"  - Glossary : {glossary_path}\n"
        f"  - Notes    : {md_path}\n"
        f"  - Tables   : {os.path.join(out_dir, 'tables')}\n"
        f"  - Figures  : {os.path.join(out_dir, 'figures')}"
    )
    return {
        "model_name": model_name,
        "precision": eff_prec,
        "step": eff_step,
        "lang": eff_lang,
        "tables": table_paths,
        "figures": fig_paths,
        "notes_md": md_path,
        "glossary_md": glossary_path,
        "gallery_html": html_path,
    }


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description="Generate presentation-ready PNG charts, CSV numeric tables, and HTML gallery for DeepSeek V4.1 analysis."
    )
    ap.add_argument("--profiles", required=True, help="Path to analyzed profiles.json")
    ap.add_argument("--out-dir", default="./output/dpsk_viz", help="Output directory for figures/, tables/, and gallery")
    ap.add_argument("--precision", default="bf16", help="Primary precision slice to plot (default: bf16)")
    ap.add_argument("--step", type=int, default=None, help="Primary step to plot (default: latest available, e.g. 30)")
    ap.add_argument("--raw-root", default=None, help="Optional extracted DeepSeek root (e.g. dsv41_work) for raw 2D X-ray plots (Figs 10-13)")
    ap.add_argument("--entry-snapshot", default=None, help="Optional path to entry_snapshot dir (auto-inferred from --raw-root)")
    ap.add_argument("--raw-layer", default="layer_00", help="Layer directory for Tier 2 raw tensor plots (default: layer_00)")
    ap.add_argument("--raw-rank", default="rank_0", help="Rank directory for Tier 2 raw tensor plots (default: rank_0)")
    ap.add_argument("--lang", default="auto", choices=["auto", "zh", "en"], help="Chart label language (auto uses zh if CJK font exists, else en)")
    ap.add_argument("--dpi", type=int, default=300, help="PNG output DPI (default: 300)")
    ap.add_argument("--tables-only", action="store_true", help="Export only CSV numeric tables and notes without matplotlib")
    args = ap.parse_args(argv)

    generate_visualization_suite(
        profiles_path=args.profiles,
        out_dir=args.out_dir,
        precision=args.precision,
        step=args.step,
        raw_root=args.raw_root,
        entry_snapshot=args.entry_snapshot,
        raw_layer=args.raw_layer,
        raw_rank=args.raw_rank,
        lang=args.lang,
        dpi=args.dpi,
        tables_only=args.tables_only,
    )


if __name__ == "__main__":
    main()
