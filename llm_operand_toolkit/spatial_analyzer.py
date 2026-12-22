"""Spatial, directional, positional, periodic, and cross-slice outlier pattern analyzer.

Answers five concrete questions directly from raw dump tensors (DeepSeek-V4.1 ``.pt`` or Qwen ``ctlab`` ``.npy``):
  1. **2D Outlier Decomposition**: Do extreme points (Top 0.1%) live on fixed columns, burst rows,
     row-column intersections, or isolated random coordinates?
  2. **Column Commonality & Periodicity**: Exact Top-K persistent channel IDs, sign consistency (``|mean|/rms``),
     front-vs-back half asymmetry (e.g. SwiGLU Gate vs Up), spatial autocorrelation & Head/RoPE periodicity
     (lags 1..256 and folded intra-head profile for ``attn.wq_b`` etc.).
  3. **Row Position, Zero-Row Bands & MoE Expert Localization**: Token-0 / head burst ratio, 10-bin normalized
     row profile, exact zero-row band positions & run lengths, and per-expert outlier concentration.
  4. **Block-32 Spatial Clustering**: For MXFP8 (block size 32), are outliers "lone wolves" (1 outlier + 31 normal
     elements in a block) or "clustered" (3+ outliers sharing a block)?
  5. **Cross-Step / Cross-Layer / Cross-Rank / Cross-Precision Persistence**: Top-K channel Jaccard overlap and
     Spearman correlation of channel RMS profiles across training steps, Transformer layers, NPU ranks, and precisions.

Outputs:
  - ``spatial_patterns.json`` (full machine-readable diagnostics)
  - ``spatial_patterns_report.md`` (concise plain-Chinese technical report with actionable findings)
  - ``tables/spatial_outlier_summary.csv``
  - ``figures/S1_outlier_decomposition_and_clustering.png``
  - ``figures/S2_channel_persistence_and_periodicity.png``
  - ``figures/S3_row_position_and_expert_profile.png``
  - ``figures/S4_outlier_2d_location_map.png``
  - ``figures/S5_architecture_fingerprints_rope_swiglu_residual.png``
  - ``figures/S6_forward_vs_backward_mirror_and_token0.png``
  - ``spatial_gallery.html``
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .adapters import detect_adapter
from .visualizer import _save_fig, _setup_matplotlib, _txt, short_label

# ---------------------------------------------------------------------------
# Pure-Python spatial statistics helpers (zero torch/numpy dependency)
# ---------------------------------------------------------------------------


def jaccard_similarity(a: Sequence[int], b: Sequence[int]) -> float:
    """Compute Jaccard overlap ``|A ∩ B| / |A ∪ B|`` between two channel-index sets."""
    sa, sb = set(a), set(b)
    union = sa | sb
    if not union:
        return 0.0
    return len(sa & sb) / len(union)


def spearman_rank_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute Spearman rank correlation between two equal-length float sequences."""
    n = min(len(xs), len(ys))
    if n < 3:
        return 0.0

    def _ranks(vals: Sequence[float]) -> List[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        out = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                out[order[k]] = avg_r
            i = j + 1
        return out

    rx = _ranks(xs)
    ry = _ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx <= 1e-12 or dy <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, num / (dx * dy)))


def autocorr_1d(vals: Sequence[float], lags: Sequence[int]) -> Dict[int, float]:
    """Compute normalized 1D spatial autocorrelation at selected positive integer lags."""
    n = len(vals)
    if n < 4:
        return {int(lag): 0.0 for lag in lags}
    mu = sum(vals) / n
    centered = [v - mu for v in vals]
    var = sum(c * c for c in centered)
    if var <= 1e-18:
        return {int(lag): 0.0 for lag in lags}
    res: Dict[int, float] = {}
    for lag in lags:
        lg = int(lag)
        if lg <= 0 or lg >= n:
            res[lg] = 0.0
            continue
        cov = sum(centered[i] * centered[i + lg] for i in range(n - lg))
        res[lg] = round(cov / var, 4)
    return res


def detect_column_periodicity(col_rms: Sequence[float]) -> Dict[str, Any]:
    """Detect spatial autocorrelation, Head/RoPE periodicity, and front-vs-back half asymmetry along columns."""
    n = len(col_rms)
    if n < 8:
        return {
            "autocorr": {},
            "dominant_period": None,
            "dominant_period_corr": 0.0,
            "front_vs_back_rms_ratio": 1.0,
            "head_fold_dim": None,
            "head_fold_max_over_min": 1.0,
            "head_fold_front_vs_back": 1.0,
        }

    log_c = [math.log(max(float(v), 1e-12)) for v in col_rms]
    lags = [1, 2, 4, 8, 16, 32, 64, 128, 192, 256]
    ac = autocorr_1d(log_c, lags)

    cand_periods = [p for p in (32, 64, 128, 192, 256) if p * 2 <= n]
    dom_p: Optional[int] = None
    dom_corr = 0.0
    for p in cand_periods:
        c = ac.get(p, 0.0)
        if c > dom_corr:
            dom_corr = c
            dom_p = p

    half = n // 2
    front_mean = sum(col_rms[:half]) / max(half, 1)
    back_mean = sum(col_rms[half : 2 * half]) / max(half, 1)
    fb_ratio = front_mean / max(back_mean, 1e-12)

    # Fold channel profile by candidate head dimension (prefer 256 / 192 / 128 / 64 that evenly divides C)
    fold_dim: Optional[int] = None
    for d in (256, 192, 128, 64):
        if n >= d * 2 and n % d == 0:
            fold_dim = d
            break

    fold_max_over_min = 1.0
    fold_fb = 1.0
    fold_profile: List[float] = []
    if fold_dim is not None:
        n_heads = n // fold_dim
        fold_profile = [
            sum(col_rms[h * fold_dim + j] for h in range(n_heads)) / n_heads
            for j in range(fold_dim)
        ]
        f_min = max(min(fold_profile), 1e-12)
        f_max = max(fold_profile)
        fold_max_over_min = f_max / f_min
        fh = fold_dim // 2
        fold_fb = (sum(fold_profile[:fh]) / fh) / max(sum(fold_profile[fh:]) / fh, 1e-12)

    return {
        "autocorr": ac,
        "dominant_period": dom_p if dom_corr >= 0.15 else None,
        "dominant_period_corr": round(dom_corr, 4),
        "front_vs_back_rms_ratio": round(fb_ratio, 3),
        "head_fold_dim": fold_dim,
        "head_fold_max_over_min": round(fold_max_over_min, 3),
        "head_fold_front_vs_back": round(fold_fb, 3),
        "head_fold_profile": [round(v, 6) for v in fold_profile[:256]],
    }


def summarize_zero_row_runs(is_zero_row: Sequence[bool]) -> Dict[str, Any]:
    """Characterize where zero rows appear (head/mid/tail) and how contiguous their runs are."""
    m = len(is_zero_row)
    if m == 0:
        return {
            "zero_row_pct": 0.0,
            "num_runs": 0,
            "max_run_len": 0,
            "mean_run_len": 0.0,
            "head25_zero_pct": 0.0,
            "mid50_zero_pct": 0.0,
            "tail25_zero_pct": 0.0,
            "location_tag": "none",
        }
    total_z = sum(1 for z in is_zero_row if z)
    if total_z == 0:
        return {
            "zero_row_pct": 0.0,
            "num_runs": 0,
            "max_run_len": 0,
            "mean_run_len": 0.0,
            "head25_zero_pct": 0.0,
            "mid50_zero_pct": 0.0,
            "tail25_zero_pct": 0.0,
            "location_tag": "none",
        }

    runs: List[int] = []
    cur = 0
    for z in is_zero_row:
        if z:
            cur += 1
        elif cur > 0:
            runs.append(cur)
            cur = 0
    if cur > 0:
        runs.append(cur)

    q1 = max(1, m // 4)
    q3 = max(q1 + 1, (3 * m) // 4)
    head_z = sum(1 for z in is_zero_row[:q1] if z) / q1 * 100.0
    mid_z = sum(1 for z in is_zero_row[q1:q3] if z) / max(q3 - q1, 1) * 100.0
    tail_z = sum(1 for z in is_zero_row[q3:] if z) / max(m - q3, 1) * 100.0

    if tail_z > max(head_z, mid_z) * 1.5 and tail_z >= 5.0:
        loc_tag = "tail_concentrated"
    elif head_z > max(tail_z, mid_z) * 1.5 and head_z >= 5.0:
        loc_tag = "head_concentrated"
    elif (sum(runs) / len(runs)) >= 8.0:
        loc_tag = "contiguous_bands"
    else:
        loc_tag = "scattered"

    return {
        "zero_row_pct": round(total_z / m * 100.0, 3),
        "num_runs": len(runs),
        "max_run_len": max(runs),
        "mean_run_len": round(sum(runs) / len(runs), 2),
        "head25_zero_pct": round(head_z, 2),
        "mid50_zero_pct": round(mid_z, 2),
        "tail25_zero_pct": round(tail_z, 2),
        "location_tag": loc_tag,
    }


# ---------------------------------------------------------------------------
# Tensor-level spatial diagnostics (PyTorch on GPU or CPU)
# ---------------------------------------------------------------------------


def analyze_tensor_spatial_features(
    tensor: Any,
    group_ends: Optional[List[int]] = None,
    top_k_channels: int = 32,
    outlier_quantile: float = 0.999,
    max_scatter_points: int = 2500,
) -> Dict[str, Any]:
    """Compute comprehensive directional, positional, periodic, and Block-32 clustering diagnostics on one 2D/3D tensor."""
    import torch

    xf = tensor.detach().float()
    if xf.ndim == 1:
        xf = xf.unsqueeze(0)
    elif xf.ndim >= 3:
        # Collapse leading expert/head dim into rows while preserving logical last dim
        xf = xf.reshape(-1, xf.shape[-1])

    orig_m, orig_c = int(xf.shape[0]), int(xf.shape[1])
    # Trim MoE capacity tail if present
    eff_m = orig_m
    if group_ends:
        last_end = max(0, min(orig_m, int(group_ends[-1])))
        if 0 < last_end < orig_m:
            xf = xf[:last_end]
            eff_m = last_end

    # Replace non-finite values with 0 for spatial profiling
    finite = torch.isfinite(xf)
    if not bool(finite.all()):
        xf = torch.where(finite, xf, torch.zeros_like(xf))

    abs_x = xf.abs()
    row_rms = xf.pow(2).mean(dim=1).sqrt()
    row_absmax = abs_x.amax(dim=1)
    is_zero_row_t = row_absmax == 0
    zero_row_info = summarize_zero_row_runs([bool(v) for v in is_zero_row_t.cpu().tolist()])

    active_rows = ~is_zero_row_t
    n_active = int(active_rows.sum().item())
    x_act = xf[active_rows] if 0 < n_active < eff_m else xf
    abs_act = x_act.abs()

    # Column statistics (on active rows so zero-row bands don't wash out column RMS)
    col_rms = x_act.pow(2).mean(dim=0).sqrt()
    col_absmax = abs_act.amax(dim=0)
    col_mean = x_act.mean(dim=0)
    col_sign_consistency = (col_mean.abs() / col_rms.clamp_min(1e-12)).clamp(0.0, 1.0)

    col_rms_list = [float(v) for v in col_rms.cpu().tolist()]
    col_rms_med = float(col_rms.median().item()) if orig_c > 0 else 0.0
    col_absmax_med = float(col_absmax.median().item()) if orig_c > 0 else 0.0

    # Top-K persistent outlier channels
    k_eff = min(top_k_channels, orig_c)
    top_vals, top_idx = torch.topk(col_rms, k=k_eff)
    top_channel_ids = [int(i) for i in top_idx.cpu().tolist()]
    top_channel_details = []
    for ci, cv in zip(top_channel_ids[:10], [float(v) for v in top_vals[:10].cpu().tolist()]):
        top_channel_details.append(
            {
                "col": ci,
                "rms_over_med": round(cv / max(col_rms_med, 1e-12), 2),
                "absmax_over_med": round(float(col_absmax[ci].item()) / max(col_absmax_med, 1e-12), 2),
                "sign_consistency": round(float(col_sign_consistency[ci].item()), 3),
                "mean_sign": "+" if float(col_mean[ci].item()) >= 0 else "-",
            }
        )

    # Column periodicity, lag autocorrelation & half split
    col_period = detect_column_periodicity(col_rms_list)

    # Active-row statistics & normalized 10-bin row profile
    act_row_rms = row_rms[active_rows] if n_active > 0 else row_rms
    row_rms_med = float(act_row_rms.median().item()) if act_row_rms.numel() > 0 else 0.0
    row0_ratio = float(row_rms[0].item()) / max(row_rms_med, 1e-12) if eff_m > 0 else 1.0
    head4_ratio = float(row_rms[: min(4, eff_m)].amax().item()) / max(row_rms_med, 1e-12) if eff_m > 0 else 1.0

    # 2D Extreme Outlier Mask (Top 0.1% by |x| on active matrix)
    flat_abs = abs_x.reshape(-1)
    n_elem = flat_abs.numel()
    if n_elem > 2_000_000:
        stride = max(1, n_elem // 2_000_000)
        thresh = float(torch.quantile(flat_abs[::stride], outlier_quantile).item())
    else:
        thresh = float(torch.quantile(flat_abs, outlier_quantile).item())
    thresh = max(thresh, 1e-12)
    out_mask = abs_x >= thresh
    n_out = int(out_mask.sum().item())

    # 10-bin normalized row profile (both RMS and outlier density)
    n_bins_row = 10
    row_bin_rms: List[float] = []
    row_bin_out_share: List[float] = []
    row_bin_zero_pct: List[float] = []
    for b in range(n_bins_row):
        r0 = int(b * eff_m / n_bins_row)
        r1 = max(r0 + 1, int((b + 1) * eff_m / n_bins_row))
        r1 = min(r1, eff_m)
        if r0 >= eff_m:
            row_bin_rms.append(0.0)
            row_bin_out_share.append(0.0)
            row_bin_zero_pct.append(0.0)
            continue
        row_bin_rms.append(round(float(row_rms[r0:r1].mean().item()) / max(row_rms_med, 1e-12), 3))
        row_bin_out_share.append(round(float(out_mask[r0:r1].sum().item()) / max(n_out, 1) * 100.0, 2))
        row_bin_zero_pct.append(round(float(is_zero_row_t[r0:r1].float().mean().item()) * 100.0, 2))

    # 2D Outlier Attribution: Hot Col (Top 1%) vs Hot Row (Top 1%) vs Intersection vs Isolated
    k_hot_c = max(1, int(math.ceil(orig_c * 0.01)))
    k_hot_r = max(1, int(math.ceil(max(n_active, 1) * 0.01)))
    hot_c_idx = torch.topk(col_rms, k=min(k_hot_c, orig_c)).indices
    hot_r_idx = torch.topk(row_rms, k=min(k_hot_r, eff_m)).indices

    hot_c_mask = torch.zeros(orig_c, dtype=torch.bool, device=xf.device)
    hot_c_mask[hot_c_idx] = True
    hot_r_mask = torch.zeros(eff_m, dtype=torch.bool, device=xf.device)
    hot_r_mask[hot_r_idx] = True

    out_in_hot_c = out_mask & hot_c_mask.unsqueeze(0)
    out_in_hot_r = out_mask & hot_r_mask.unsqueeze(1)
    inter_cnt = int((out_in_hot_c & out_in_hot_r).sum().item())
    col_only_cnt = int((out_in_hot_c & ~out_in_hot_r).sum().item())
    row_only_cnt = int((out_in_hot_r & ~out_in_hot_c).sum().item())
    iso_cnt = max(0, n_out - inter_cnt - col_only_cnt - row_only_cnt)

    denom_out = max(n_out, 1)
    decomp = {
        "outlier_threshold": round(thresh, 8),
        "outlier_count": n_out,
        "intersection_pct": round(inter_cnt / denom_out * 100.0, 2),
        "column_only_pct": round(col_only_cnt / denom_out * 100.0, 2),
        "row_only_pct": round(row_only_cnt / denom_out * 100.0, 2),
        "isolated_point_pct": round(iso_cnt / denom_out * 100.0, 2),
        "total_column_driven_pct": round((inter_cnt + col_only_cnt) / denom_out * 100.0, 2),
        "total_row_driven_pct": round((inter_cnt + row_only_cnt) / denom_out * 100.0, 2),
    }

    # Front-half vs Back-half outlier count share along columns (key for SwiGLU gate_up_proj)
    half_c = orig_c // 2
    front_out_pct = round(float(out_mask[:, :half_c].sum().item()) / denom_out * 100.0, 2) if half_c > 0 else 50.0
    col_period["front_half_outlier_pct"] = front_out_pct
    col_period["back_half_outlier_pct"] = round(100.0 - front_out_pct, 2)

    # Block-32 Spatial Clustering (along axis=-1 and axis=-2)
    def _block32_cluster_stats(mask_2d: Any, axis: int) -> Dict[str, Any]:
        m_cur = mask_2d if axis == -1 else mask_2d.transpose(0, 1).contiguous()
        r_len, c_len = int(m_cur.shape[0]), int(m_cur.shape[1])
        n_blk = c_len // 32
        if n_blk == 0 or r_len == 0:
            return {"hit_blocks": 0, "solo_pct": 0.0, "pair_pct": 0.0, "cluster3_pct": 0.0, "mean_per_hit": 0.0}
        cnts = m_cur[:, : n_blk * 32].reshape(r_len, n_blk, 32).sum(dim=-1)
        hit = cnts[cnts > 0]
        n_hit = int(hit.numel())
        if n_hit == 0:
            return {"hit_blocks": 0, "solo_pct": 0.0, "pair_pct": 0.0, "cluster3_pct": 0.0, "mean_per_hit": 0.0}
        return {
            "hit_blocks": n_hit,
            "solo_pct": round(float((hit == 1).float().mean().item()) * 100.0, 2),
            "pair_pct": round(float((hit == 2).float().mean().item()) * 100.0, 2),
            "cluster3_pct": round(float((hit >= 3).float().mean().item()) * 100.0, 2),
            "mean_per_hit": round(float(hit.float().mean().item()), 2),
        }

    blk_neg1 = _block32_cluster_stats(out_mask, axis=-1)
    blk_neg2 = _block32_cluster_stats(out_mask, axis=-2)

    # Direct adjacent element lag-1 correlation of |X| along columns & rows
    def _lag1_abs_corr(a: Any, b: Any) -> float:
        if a.numel() < 16:
            return 0.0
        fa = a.reshape(-1)
        fb = b.reshape(-1)
        if fa.numel() > 500_000:
            st = max(1, fa.numel() // 500_000)
            fa, fb = fa[::st], fb[::st]
        fa = fa - fa.mean()
        fb = fb - fb.mean()
        denom = float((fa.pow(2).sum().sqrt() * fb.pow(2).sum().sqrt()).item())
        return round(float((fa * fb).sum().item()) / denom, 4) if denom > 1e-12 else 0.0

    adj_col_corr = _lag1_abs_corr(abs_act[:, :-1], abs_act[:, 1:]) if orig_c >= 2 else 0.0
    adj_row_corr = _lag1_abs_corr(abs_act[:-1, :], abs_act[1:, :]) if abs_act.shape[0] >= 2 else 0.0

    # MoE per-expert outlier distribution & boundary effect
    moe_spatial: Optional[Dict[str, Any]] = None
    if group_ends:
        exp_items = []
        start = 0
        boundary_out = 0
        boundary_elem = 0
        interior_out = 0
        interior_elem = 0
        for gid, end in enumerate(group_ends):
            end_c = min(eff_m, int(end))
            length = max(0, end_c - start)
            if length > 0:
                sub_o = int(out_mask[start:end_c].sum().item())
                sub_rms = float(xf[start:end_c].pow(2).mean().sqrt().item())
                exp_items.append(
                    {
                        "expert_idx": gid,
                        "tokens": length,
                        "rms": round(sub_rms, 6),
                        "outlier_rate_pct": round(sub_o / (length * orig_c) * 100.0, 4),
                    }
                )
                # First/last 2 tokens of expert vs interior
                if length > 4:
                    b_o = int(out_mask[start : start + 2].sum().item() + out_mask[end_c - 2 : end_c].sum().item())
                    boundary_out += b_o
                    boundary_elem += 4 * orig_c
                    interior_out += sub_o - b_o
                    interior_elem += (length - 4) * orig_c
            else:
                exp_items.append({"expert_idx": gid, "tokens": 0, "rms": 0.0, "outlier_rate_pct": 0.0})
            start = end_c
        rates = [e["outlier_rate_pct"] for e in exp_items if e["tokens"] > 0]
        b_rate = boundary_out / max(boundary_elem, 1)
        i_rate = interior_out / max(interior_elem, 1)
        moe_spatial = {
            "experts": exp_items,
            "expert_outlier_rate_max_over_min": round(max(rates) / max(min(rates), 1e-6), 2) if len(rates) >= 2 else 1.0,
            "boundary_vs_interior_outlier_ratio": round(b_rate / max(i_rate, 1e-9), 3) if interior_elem > 0 else 1.0,
        }

    # Subsampled normalized 2D coordinates (r/M, c/C) of extreme outliers for Fig S4
    nz_coords = torch.nonzero(out_mask, as_tuple=False)
    if nz_coords.shape[0] > max_scatter_points:
        step_s = max(1, nz_coords.shape[0] // max_scatter_points)
        nz_coords = nz_coords[::step_s][:max_scatter_points]
    coords_cpu = nz_coords.cpu().tolist()
    scatter_r = [round(r / max(eff_m - 1, 1), 4) for r, _ in coords_cpu]
    scatter_c = [round(c / max(orig_c - 1, 1), 4) for _, c in coords_cpu]

    return {
        "shape_analyzed": [eff_m, orig_c],
        "zero_row_spatial": zero_row_info,
        "outlier_decomposition": decomp,
        "top_channel_ids": top_channel_ids,
        "top_channel_details": top_channel_details,
        "column_periodicity": col_period,
        "row_position": {
            "row0_over_med": round(row0_ratio, 3),
            "head4_max_over_med": round(head4_ratio, 3),
            "bin10_rms_over_med": row_bin_rms,
            "bin10_outlier_share_pct": row_bin_out_share,
            "bin10_zero_row_pct": row_bin_zero_pct,
        },
        "block32_clustering": {
            "axis_neg1": blk_neg1,
            "axis_neg2": blk_neg2,
            "adjacent_col_abs_corr": adj_col_corr,
            "adjacent_row_abs_corr": adj_row_corr,
        },
        "moe_spatial": moe_spatial,
        "_col_rms_vec": col_rms_list,
        "_scatter_r": scatter_r,
        "_scatter_c": scatter_c,
    }


# ---------------------------------------------------------------------------
# Cross-slice persistence (Step / Layer / Rank / Precision)
# ---------------------------------------------------------------------------


def compute_cross_slice_persistence(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute Top-32 outlier-channel Jaccard overlap & Spearman RMS correlation across step, layer, rank, precision."""
    # Group by (module, operand)
    by_mo: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_mo[(rec["module"], rec["operand"])].append(rec)

    out: Dict[str, Any] = {}
    for (mod, op), items in sorted(by_mo.items()):
        lbl = f"{mod}|{op}"
        # 1. Cross-step (same precision, layer, rank)
        step_j, step_sp = [], []
        by_plr: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_plr[(it["precision"], it["layer"], it["rank"])].append(it)
        for grp in by_plr.values():
            grp.sort(key=lambda x: x["step"])
            for i in range(len(grp)):
                for j in range(i + 1, len(grp)):
                    step_j.append(jaccard_similarity(grp[i]["top_channel_ids"], grp[j]["top_channel_ids"]))
                    step_sp.append(spearman_rank_corr(grp[i]["_col_rms_vec"], grp[j]["_col_rms_vec"]))

        # 2. Cross-layer (same precision, step, rank)
        layer_j, layer_sp = [], []
        by_psr: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_psr[(it["precision"], it["step"], it["rank"])].append(it)
        for grp in by_psr.values():
            grp.sort(key=lambda x: x["layer"])
            for i in range(len(grp) - 1):
                layer_j.append(jaccard_similarity(grp[i]["top_channel_ids"], grp[i + 1]["top_channel_ids"]))
                layer_sp.append(spearman_rank_corr(grp[i]["_col_rms_vec"], grp[i + 1]["_col_rms_vec"]))

        # 3. Cross-rank (same precision, step, layer)
        rank_j, rank_sp = [], []
        by_psl: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_psl[(it["precision"], it["step"], it["layer"])].append(it)
        for grp in by_psl.values():
            for i in range(len(grp)):
                for j in range(i + 1, len(grp)):
                    rank_j.append(jaccard_similarity(grp[i]["top_channel_ids"], grp[j]["top_channel_ids"]))
                    rank_sp.append(spearman_rank_corr(grp[i]["_col_rms_vec"], grp[j]["_col_rms_vec"]))

        # 4. Cross-precision (same step, layer, rank)
        prec_j, prec_sp = [], []
        by_slr: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_slr[(it["step"], it["layer"], it["rank"])].append(it)
        for grp in by_slr.values():
            for i in range(len(grp)):
                for j in range(i + 1, len(grp)):
                    if grp[i]["precision"] != grp[j]["precision"]:
                        prec_j.append(jaccard_similarity(grp[i]["top_channel_ids"], grp[j]["top_channel_ids"]))
                        prec_sp.append(spearman_rank_corr(grp[i]["_col_rms_vec"], grp[j]["_col_rms_vec"]))

        def _mean_or_none(vs: List[float]) -> Optional[float]:
            return round(sum(vs) / len(vs), 3) if vs else None

        out[lbl] = {
            "module": mod,
            "operand": op,
            "label": short_label(mod, op),
            "cross_step_jaccard": _mean_or_none(step_j),
            "cross_step_spearman": _mean_or_none(step_sp),
            "cross_layer_jaccard": _mean_or_none(layer_j),
            "cross_layer_spearman": _mean_or_none(layer_sp),
            "cross_rank_jaccard": _mean_or_none(rank_j),
            "cross_rank_spearman": _mean_or_none(rank_sp),
            "cross_prec_jaccard": _mean_or_none(prec_j),
            "cross_prec_spearman": _mean_or_none(prec_sp),
        }
    return out


# ---------------------------------------------------------------------------
# Markdown Report & CSV Exporter
# ---------------------------------------------------------------------------


def render_spatial_markdown(
    model_name: str,
    summary_rows: List[Dict[str, Any]],
    persistence: Dict[str, Any],
) -> str:
    """Render a crisp, readable Chinese Markdown summary of spatial, directional, and positional outlier patterns."""
    lines = [
        f"# {model_name} 空间、方向与离群位置特征分析报告",
        "",
        "本报告直接剖析原始张量矩阵 `[Row(Token), Col(Channel)]`，回答 5 个核心问题：",
        "1. **离群点在哪**：固定通道列、突发 token 行、行列交点，还是随机孤立点？",
        "2. **有没有周期/分段结构**：是否存在 Attention Head / RoPE 周期、SwiGLU Gate-vs-Up 分段分化？",
        "3. **行方向有没有位置规律**：Token-0 首行是否爆发？全零行是否连片集中在尾部？MoE 各专家是否不均？",
        "4. **每 32 个数分块里，是大数单独出现还是成片出现**：块里只有 1 个超大数（把另外 31 个正常数压糊），还是多个大数靠在一起？",
        "5. **大数所在的列编号是否固定不变**：跨训练步 / 跨层 / 跨卡 / 跨精度，前 32 个最大列的编号重合度有多高？",
        "",
        "## 1. 离群点 2D 空间归因与每 32 个数块内聚集性总表",
        "",
        "| 模块 / 操作数 | 形状 | 固定列主导% | 爆发行主导% | 交点% | 随机孤立% | 块内单点独大占比(-1 / -2) | 首行倍数 (Row0/Med) | 列周期 / 前后半比 | 零行位置 |",
        "|---|---|---:|---:|---:|---:|---|---:|---|---|",
    ]
    for r in summary_rows:
        p_txt = (
            f"周期={r['dominant_period']} (r={r['dominant_period_corr']:.2f})"
            if r["dominant_period"]
            else f"无强周期 (前/后={r['front_vs_back_rms_ratio']:.2f}×)"
        )
        if r["head_fold_dim"] and r["head_fold_max_over_min"] >= 1.5:
            p_txt += f"; Head{r['head_fold_dim']}极差={r['head_fold_max_over_min']:.1f}×"
        lines.append(
            f"| `{r['label']}` | `{r['shape']}` | **{r['col_driven_pct']:.1f}%** | {r['row_driven_pct']:.1f}% | "
            f"{r['intersection_pct']:.1f}% | {r['isolated_pct']:.1f}% | "
            f"{r['solo_blk_neg1_pct']:.1f}% / {r['solo_blk_neg2_pct']:.1f}% | "
            f"{r['row0_over_med']:.2f}× | {p_txt} | `{r['zero_row_loc']}` ({r['zero_row_pct']:.1f}%) |"
        )

    lines += [
        "",
        "## 2. 跨步 / 跨层 / 跨卡 / 跨精度 离群通道持久性（Top-32 Jaccard & Spearman）",
        "",
        "> **读表指南**：Jaccard 越接近 `1.0` 说明“同一批固定列编号反复出现大数”；接近 `0` 说明每层/每步出现大数的列位置重新洗牌。",
        "",
        "| 模块 / 操作数 | 跨步 Step (Jaccard / r) | 跨卡 Rank (Jaccard / r) | 跨精度 BF16↔MXFP8 (Jaccard / r) | 相邻层 Layer (Jaccard / r) |",
        "|---|---|---|---|---|",
    ]

    def _pair(j: Optional[float], s: Optional[float]) -> str:
        if j is None:
            return "—"
        return f"**{j:.2f}** / {s:.2f}" if s is not None else f"**{j:.2f}**"

    for p in persistence.values():
        lines.append(
            f"| `{p['label']}` | {_pair(p['cross_step_jaccard'], p['cross_step_spearman'])} | "
            f"{_pair(p['cross_rank_jaccard'], p['cross_rank_spearman'])} | "
            f"{_pair(p['cross_prec_jaccard'], p['cross_prec_spearman'])} | "
            f"{_pair(p['cross_layer_jaccard'], p['cross_layer_spearman'])} |"
        )

    lines += [
        "",
        "## 3. 代表性张量 Top-5 固定离群通道明细（符号一致性 = |mean|/rms）",
        "",
    ]
    for r in summary_rows:
        dets = r.get("top_channel_details") or []
        if not dets:
            continue
        top_str = ", ".join(
            f"`ch#{d['col']}`({d['rms_over_med']}×, 符号={d['mean_sign']}{d['sign_consistency']})"
            for d in dets[:5]
        )
        lines.append(f"- **`{r['label']}`**：{top_str}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4 High-Resolution Spatial Visualizations (S1..S4)
# ---------------------------------------------------------------------------


def _plot_spatial_figures(
    model_name: str,
    primary_records: List[Dict[str, Any]],
    persistence: Dict[str, Any],
    out_dir: str,
    lang: str = "auto",
    dpi: int = 300,
) -> Dict[str, str]:
    """Generate 4 presentation-grade spatial & positional outlier figures (S1..S4)."""
    import matplotlib.pyplot as plt
    import numpy as np

    eff_lang = _setup_matplotlib(lang)
    figs: Dict[str, str] = {}
    if not primary_records:
        return figs

    # --- Fig S1: 2D Outlier Attribution (Col vs Row vs Intersect vs Isolated) + Block-32 Clustering ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8))
    y = np.arange(len(primary_records))
    labels = [r["label"] for r in primary_records]

    c_only = np.array([r["outlier_decomposition"]["column_only_pct"] for r in primary_records])
    inter = np.array([r["outlier_decomposition"]["intersection_pct"] for r in primary_records])
    r_only = np.array([r["outlier_decomposition"]["row_only_pct"] for r in primary_records])
    iso = np.array([r["outlier_decomposition"]["isolated_point_pct"] for r in primary_records])

    ax1.barh(y, c_only, color="#2563eb", alpha=0.9, height=0.62, label=_txt(lang=eff_lang, zh="纯固定列 (竖条纹)", en="Fixed Col Only"))
    ax1.barh(y, inter, left=c_only, color="#7c3aed", alpha=0.9, height=0.62, label=_txt(eff_lang, "行列交点", "Row x Col Intersect"))
    ax1.barh(y, r_only, left=c_only + inter, color="#ea580c", alpha=0.9, height=0.62, label=_txt(eff_lang, "纯爆发行 (横条纹)", "Burst Row Only"))
    ax1.barh(y, iso, left=c_only + inter + r_only, color="#94a3b8", alpha=0.85, height=0.62, label=_txt(eff_lang, "随机孤立点", "Isolated Random"))
    ax1.set_xlim(0, 102)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel(_txt(eff_lang, "Top 0.1% 极端离群点空间归属比例 (%)", "Top-0.1% Outlier Spatial Attribution (%)"))
    ax1.set_title(_txt(eff_lang, f"{model_name} 离群点空间归因（列 vs 行 vs 孤立点）", f"{model_name} 2D Outlier Attribution"))
    ax1.legend(loc="lower right", fontsize=8.0, ncol=2)

    # Right: Block-32 lone-wolf (1 outlier) vs clustered (3+ outliers)
    h = 0.35
    solo1 = [r["block32_clustering"]["axis_neg1"]["solo_pct"] for r in primary_records]
    solo2 = [r["block32_clustering"]["axis_neg2"]["solo_pct"] for r in primary_records]
    ax2.barh(y + h / 2, solo1, height=h, color="#dc2626", alpha=0.88, label=_txt(eff_lang, "按行每32列切块 ax=-1（块内仅1个大数占比）", "ax=-1 Single-Outlier Block %"))
    ax2.barh(y - h / 2, solo2, height=h, color="#f59e0b", alpha=0.88, label=_txt(eff_lang, "按列每32行切块 ax=-2（块内仅1个大数占比）", "ax=-2 Single-Outlier Block %"))
    for i in range(len(primary_records)):
        ax2.text(solo1[i] + 1.0, y[i] + h / 2, f"{solo1[i]:.0f}%", va="center", fontsize=8.0, color="#b91c1c")
        ax2.text(solo2[i] + 1.0, y[i] - h / 2, f"{solo2[i]:.0f}%", va="center", fontsize=8.0, color="#b45309")
    ax2.set_xlim(0, 114)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels)
    ax2.set_xlabel(_txt(eff_lang, "含大数的 32 元素块中“只有 1 个大数”的比例（越高越容易压糊另外 31 个数）", "Single-Outlier Block-32 Share (%)"))
    ax2.set_title(_txt(eff_lang, "每 32 个数块内分布：单点独大 vs 多个大数相邻", "Block-32 Spatial Clustering (Single vs Clustered)"))
    ax2.legend(loc="lower right", fontsize=8.0)

    fig.tight_layout()
    figs["S1"] = _save_fig(fig, os.path.join(out_dir, "figures", "S1_outlier_decomposition_and_clustering.png"), dpi)

    # --- Fig S2: Cross-slice Channel Persistence + Column Periodicity Autocorrelation ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8))
    p_items = list(persistence.values())
    if p_items:
        cols_p = [
            ("cross_step_jaccard", _txt(eff_lang, "跨步\nStep", "Cross\nStep")),
            ("cross_rank_jaccard", _txt(eff_lang, "跨卡\nRank", "Cross\nRank")),
            ("cross_prec_jaccard", _txt(eff_lang, "跨精度\nBF16/FP8", "Cross\nPrec")),
            ("cross_layer_jaccard", _txt(eff_lang, "相邻层\nLayer", "Adj\nLayer")),
        ]
        mat = np.full((len(p_items), len(cols_p)), np.nan)
        for ri, pit in enumerate(p_items):
            for ci, (ck, _) in enumerate(cols_p):
                if pit[ck] is not None:
                    mat[ri, ci] = pit[ck]
        masked = np.ma.masked_invalid(mat)
        cmap = plt.get_cmap("YlGnBu").copy()
        cmap.set_bad("#f1f5f9")
        im = ax1.imshow(masked, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
        ax1.set_xticks(range(len(cols_p)))
        ax1.set_xticklabels([c[1] for c in cols_p])
        ax1.set_yticks(range(len(p_items)))
        ax1.set_yticklabels([p["label"] for p in p_items])
        for ri in range(len(p_items)):
            for ci in range(len(cols_p)):
                v = mat[ri, ci]
                txt_v = f"{v:.2f}" if np.isfinite(v) else "N/A"
                col_t = "#ffffff" if (np.isfinite(v) and v > 0.55) else "#334155"
                ax1.text(ci, ri, txt_v, ha="center", va="center", fontsize=8.5, fontweight="bold", color=col_t)
        fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Top-32 Jaccard")
    ax1.set_title(_txt(eff_lang, "固定离群通道持久性热力图（1.0=完全同一批通道）", "Top-32 Outlier Channel Persistence (Jaccard)"))

    # Right: Column spatial autocorrelation across key lags (1..256)
    lags = [1, 2, 4, 8, 16, 32, 64, 128, 192, 256]
    x_l = np.arange(len(lags))
    pick_recs = [r for r in primary_records if r["operand"] != "weights"][:5] or primary_records[:5]
    palette = ["#dc2626", "#2563eb", "#059669", "#d97706", "#7c3aed"]
    for idx, r in enumerate(pick_recs):
        ac = r["column_periodicity"]["autocorr"]
        vals = [ac.get(lg, 0.0) for lg in lags]
        ax2.plot(x_l, vals, marker="o", lw=2.0, color=palette[idx % len(palette)], label=r["label"])
    ax2.axhline(0.0, color="#94a3b8", ls=":", lw=1.0)
    ax2.axhline(0.2, color="#dc2626", ls="--", lw=1.0, alpha=0.6)
    ax2.set_xticks(x_l)
    ax2.set_xticklabels([str(lg) for lg in lags])
    ax2.set_xlabel(_txt(eff_lang, "通道间隔 Lag (捕捉相邻聚集 1~4 与 Head/RoPE 周期 64~256)", "Channel Lag (Local Clustering 1-4 & Head Periodicity 64-256)"))
    ax2.set_ylabel(_txt(eff_lang, "列 RMS 自相关系数 r", "Column Log-RMS Autocorrelation r"))
    ax2.set_title(_txt(eff_lang, "列方向空间周期性与相邻相关性谱", "Column Spatial Autocorrelation & Periodicity"))
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    figs["S2"] = _save_fig(fig, os.path.join(out_dir, "figures", "S2_channel_persistence_and_periodicity.png"), dpi)

    # --- Fig S3: Row Position Profile (Head→Tail + Zero-Row Bands) & MoE Expert Profile ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6))
    bins_x = np.arange(1, 11)
    for idx, r in enumerate(pick_recs):
        ax1.plot(
            bins_x,
            r["row_position"]["bin10_outlier_share_pct"],
            marker="s",
            lw=2.0,
            color=palette[idx % len(palette)],
            label=f"{r['label']} (Row0={r['row_position']['row0_over_med']:.1f}×)",
        )
    ax1.axhline(10.0, color="#64748b", ls="--", lw=1.2, label=_txt(eff_lang, "完全均匀基准 (每段 10%)", "Uniform Baseline (10%)"))
    ax1.set_xticks(bins_x)
    ax1.set_xticklabels([f"{(i-1)*10}-{i*10}%" for i in bins_x], rotation=20)
    ax1.set_xlabel(_txt(eff_lang, "行位置分位段（0%=序列/分组头部，100%=尾部）", "Normalized Row Position Bin (0%=Start, 100%=End)"))
    ax1.set_ylabel(_txt(eff_lang, "该区段占全部离群点的比例 (%)", "Share of Extreme Outliers (%)"))
    ax1.set_title(_txt(eff_lang, "行方向位置特征：离群点是否集中在首部 / 尾部？", "Row Positional Outlier Profile (Head vs Tail)"))
    ax1.legend(loc="best", fontsize=7.8)

    # Right: If folded head profile exists (e.g. wq_b 32768) or MoE expert outlier rate, plot it!
    wq_b_rec = next((r for r in primary_records if "wq_b" in r["module"] and r["column_periodicity"].get("head_fold_profile")), None)
    moe_rec = next((r for r in primary_records if r.get("moe_spatial") and r["moe_spatial"].get("experts")), None)
    if wq_b_rec is not None:
        fp = wq_b_rec["column_periodicity"]["head_fold_profile"]
        hd = wq_b_rec["column_periodicity"]["head_fold_dim"]
        ax2.plot(np.arange(len(fp)), fp, color="#2563eb", lw=1.8)
        ax2.fill_between(np.arange(len(fp)), 0, fp, color="#3b82f6", alpha=0.2)
        ax2.axvline(len(fp) // 2, color="#dc2626", ls="--", lw=1.2, label=_txt(eff_lang, "单头前后半分割线 (如 Q-nope / Q-rope)", "Intra-Head Midpoint"))
        ax2.set_xlabel(_txt(eff_lang, f"单 Attention Head 内部通道偏移 (0 .. {hd-1})", f"Intra-Head Offset (0..{hd-1})"))
        ax2.set_ylabel(_txt(eff_lang, "跨 Head 平均通道 RMS", "Mean Channel RMS Across Heads"))
        ax2.set_title(_txt(eff_lang, f"{wq_b_rec['label']} 按 Head={hd} 折叠平均剖面 (极差={wq_b_rec['column_periodicity']['head_fold_max_over_min']:.1f}×)", f"{wq_b_rec['label']} Folded Head-{hd} Profile"))
        ax2.legend(loc="upper right", fontsize=8.0)
    elif moe_rec is not None:
        exps = moe_rec["moe_spatial"]["experts"]
        ex_ids = [f"E{e['expert_idx']}\n(n={e['tokens']})" for e in exps]
        ex_rates = [e["outlier_rate_pct"] for e in exps]
        ax2.bar(np.arange(len(exps)), ex_rates, color="#ea580c", alpha=0.85)
        ax2.set_xticks(np.arange(len(exps)))
        ax2.set_xticklabels(ex_ids)
        ax2.set_ylabel(_txt(eff_lang, "极端离群点占比 (%)", "Extreme Outlier Rate (%)"))
        ax2.set_title(_txt(eff_lang, f"{moe_rec['label']} 各 MoE 专家离群密度对比", f"{moe_rec['label']} Per-Expert Outlier Density"))
    else:
        ax2.axis("off")

    fig.tight_layout()
    figs["S3"] = _save_fig(fig, os.path.join(out_dir, "figures", "S3_row_position_and_expert_profile.png"), dpi)

    # --- Fig S4: 2D Exact Outlier Location Scatter Maps (4 representative tensors) ---
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6))
    show4 = pick_recs[:4]
    for idx, ax in enumerate(axes.ravel()):
        if idx >= len(show4):
            ax.axis("off")
            continue
        r = show4[idx]
        sr = r["_scatter_r"]
        sc = r["_scatter_c"]
        ax.scatter(sc, sr, s=7, alpha=0.45, color="#dc2626", edgecolors="none")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(1.02, -0.02)  # row 0 at top like matrix view
        ax.set_xlabel(_txt(eff_lang, "归一化列坐标 (Col / C)", "Normalized Column (Col / C)"))
        ax.set_ylabel(_txt(eff_lang, "归一化行坐标 (Row / M，0 在顶)", "Normalized Row (Row / M)"))
        d = r["outlier_decomposition"]
        ax.set_title(
            f"{r['label']} {r['shape_analyzed']}\n"
            + _txt(
                eff_lang,
                f"列主导={d['total_column_driven_pct']:.0f}% | 行主导={d['total_row_driven_pct']:.0f}% | 孤立={d['isolated_point_pct']:.0f}%",
                f"Col={d['total_column_driven_pct']:.0f}% | Row={d['total_row_driven_pct']:.0f}% | Iso={d['isolated_point_pct']:.0f}%",
            ),
            fontsize=10.5,
        )
    fig.suptitle(
        _txt(eff_lang, f"{model_name} 极端离群点 (Top 0.1%) 精确 2D 坐标分布图", f"{model_name} 2D Spatial Location Map of Top-0.1% Outliers"),
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    figs["S4"] = _save_fig(fig, os.path.join(out_dir, "figures", "S4_outlier_2d_location_map.png"), dpi)

    # --- Fig S5: Architecture Fingerprints (MLA RoPE 192/223 + SwiGLU Twin Gate/Up + Residual Super-Channels & DC Bias) ---
    fig = plt.figure(figsize=(15.4, 9.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.34, wspace=0.26)
    ax_rope = fig.add_subplot(gs[0, 0])
    ax_swiglu = fig.add_subplot(gs[0, 1])
    ax_res = fig.add_subplot(gs[1, 0])
    ax_dc = fig.add_subplot(gs[1, 1])

    # 5A: MLA wq_b 256-dim Folded Head Profile (wt vs grad overlay, highlighting Q-nope [0..191] vs Q-rope [192..255])
    wqb_wt = next((r for r in primary_records if "wq_b" in r["module"] and r["operand"] == "weights" and r["column_periodicity"].get("head_fold_profile")), None)
    wqb_gr = next((r for r in primary_records if "wq_b" in r["module"] and r["operand"] == "activation_grad" and r["column_periodicity"].get("head_fold_profile")), None)
    if wqb_wt is not None or wqb_gr is not None:
        hd = (wqb_gr or wqb_wt)["column_periodicity"]["head_fold_dim"] or 256
        rope_start = int(hd * 3 // 4) if hd >= 64 else hd // 2
        ax_rope.axvspan(rope_start, hd - 1, color="#fee2e2", alpha=0.55, label=_txt(eff_lang, f"Q-rope 区 [{rope_start}..{hd-1}]", f"Q-rope [{rope_start}..{hd-1}]"))
        ax_rope.axvline(rope_start, color="#dc2626", ls="--", lw=1.2)
        if wqb_wt is not None:
            fp_w = np.array(wqb_wt["column_periodicity"]["head_fold_profile"], dtype=float)
            fp_w = fp_w / max(float(np.median(fp_w)), 1e-12)
            ax_rope.plot(np.arange(len(fp_w)), fp_w, color="#2563eb", lw=1.8, label=_txt(eff_lang, "wq_b | 权重 (中位倍数)", "wq_b | wt (/med)"))
            pk_w = int(np.argmax(fp_w))
            ax_rope.scatter([pk_w], [fp_w[pk_w]], color="#2563eb", s=45, zorder=5)
            ax_rope.annotate(f"wt peak @{pk_w}", xy=(pk_w, fp_w[pk_w]), xytext=(max(10, pk_w - 65), fp_w[pk_w] * 0.96), fontsize=8.0, color="#1d4ed8", fontweight="bold", arrowprops={"arrowstyle": "->", "color": "#2563eb", "lw": 1.0})
        if wqb_gr is not None:
            fp_g = np.array(wqb_gr["column_periodicity"]["head_fold_profile"], dtype=float)
            fp_g = fp_g / max(float(np.median(fp_g)), 1e-12)
            ax_rope.plot(np.arange(len(fp_g)), fp_g, color="#dc2626", lw=1.8, alpha=0.9, label=_txt(eff_lang, "wq_b | 梯度 (中位倍数)", "wq_b | grad (/med)"))
            pk_g = int(np.argmax(fp_g))
            ax_rope.scatter([pk_g], [fp_g[pk_g]], color="#dc2626", s=45, zorder=5)
            ax_rope.annotate(f"grad peak @{pk_g}", xy=(pk_g, fp_g[pk_g]), xytext=(max(10, pk_g - 85), fp_g[pk_g] * 0.85), fontsize=8.0, color="#b91c1c", fontweight="bold", arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.0})
        ax_rope.set_xlim(0, hd - 1)
        ax_rope.set_xlabel(_txt(eff_lang, f"单 MLA Head 内部偏移 (0..{hd-1})", f"Intra-Head Offset (0..{hd-1})"))
        ax_rope.set_ylabel(_txt(eff_lang, "跨 Head 平均通道 RMS / 中位数", "Folded Channel RMS / Median"))
        ax_rope.set_title(_txt(eff_lang, "指纹 A · MLA wq_b 精准 Q-rope 周期定位", "Fingerprint A: MLA wq_b Q-rope Periodicity"))
        ax_rope.legend(loc="upper left", fontsize=7.8)
    else:
        ax_rope.text(0.5, 0.5, "No wq_b head profile", ha="center", va="center", transform=ax_rope.transAxes)
        ax_rope.set_title(_txt(eff_lang, "指纹 A · MLA Head 周期", "Fingerprint A: Head Periodicity"))

    # 5B: SwiGLU moe.gate_up | grad Gate vs Up Twin Mirror Plot
    gu_gr = next((r for r in primary_records if "gate_up" in r["module"] and r["operand"] == "activation_grad" and len(r.get("_col_rms_vec") or []) >= 64), None)
    if gu_gr is not None:
        vec = np.array(gu_gr["_col_rms_vec"], dtype=float)
        half = len(vec) // 2
        g_half = vec[:half] / max(float(np.median(vec[:half])), 1e-12)
        u_half = vec[half : 2 * half] / max(float(np.median(vec[half : 2 * half])), 1e-12)
        corr_gu = float(np.corrcoef(g_half, u_half)[0, 1]) if half > 2 else 0.0
        xs = np.arange(half)
        ax_swiglu.plot(xs, g_half, color="#2563eb", lw=0.8, alpha=0.85, label=f"Gate [0..{half-1}]")
        ax_swiglu.plot(xs, -u_half, color="#dc2626", lw=0.8, alpha=0.85, label=f"Up [{half}..{2*half-1}] (mirrored)")
        ax_swiglu.axhline(0.0, color="#475569", lw=1.0)
        # Annotate top-3 twin peaks by combined magnitude
        twin_score = np.minimum(g_half, u_half)
        top_twins = np.argsort(twin_score)[-3:][::-1]
        for ti, j in enumerate(top_twins):
            j_i = int(j)
            ax_swiglu.plot([j_i, j_i], [-u_half[j_i], g_half[j_i]], color="#d97706", ls=":", lw=1.4)
            ax_swiglu.scatter([j_i, j_i], [g_half[j_i], -u_half[j_i]], color="#d97706", s=34, zorder=5)
            if ti < 2:
                ax_swiglu.text(j_i, g_half[j_i] * 1.04, f"#{j_i}↔{j_i+half}", ha="center", va="bottom", fontsize=7.6, color="#b45309", fontweight="bold")
        ymax_s = max(float(np.max(g_half)), float(np.max(u_half)), 2.0) * 1.25
        ax_swiglu.set_ylim(-ymax_s, ymax_s)
        ax_swiglu.set_xlabel(_txt(eff_lang, f"隐藏神经元索引 j (配对列 j 与 j+{half})", f"Neuron Index j (Twin Pair j & j+{half})"))
        ax_swiglu.set_ylabel(_txt(eff_lang, "Gate (+上) / Up (-下) 中位倍数", "Gate (+Up) / Up (-Down) / Median"))
        ax_swiglu.set_title(_txt(eff_lang, f"指纹 B · SwiGLU 梯度双胞胎成对爆炸 (r={corr_gu:.2f})", f"Fingerprint B: SwiGLU Gate/Up Twin Mirror (r={corr_gu:.2f})"))
        ax_swiglu.legend(loc="lower right", fontsize=7.8)
    else:
        ax_swiglu.text(0.5, 0.5, "No gate_up_proj grad", ha="center", va="center", transform=ax_swiglu.transAxes)
        ax_swiglu.set_title(_txt(eff_lang, "指纹 B · SwiGLU 双胞胎通道", "Fingerprint B: SwiGLU Twin Channels"))

    # 5C: Residual Stream Shared Channels across same hidden-dim modules (e.g. C=5120)
    by_dim: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in primary_records:
        c_dim = len(r.get("_col_rms_vec") or [])
        if c_dim >= 256:
            by_dim[c_dim].append(r)
    best_dim = max(by_dim.keys(), key=lambda d: (len(by_dim[d]), d)) if by_dim else 0
    shared_recs = by_dim.get(best_dim, [])
    # Prefer activations + down_proj weights that write back to residual stream
    shared_recs = [r for r in shared_recs if r["operand"] == "activation" or ("down" in r["module"] and r["operand"] == "weights")][:4]
    if len(shared_recs) >= 2:
        cand_counts: Dict[int, float] = defaultdict(float)
        for r in shared_recs:
            for d in (r.get("top_channel_details") or [])[:8]:
                cand_counts[int(d["col"])] += 10.0 + float(d["rms_over_med"])
        top_shared_chs = [c for c, _ in sorted(cand_counts.items(), key=lambda kv: kv[1], reverse=True)[:6]]
        x_ch = np.arange(len(top_shared_chs))
        w_b = 0.78 / len(shared_recs)
        cols_res = ["#2563eb", "#059669", "#d97706", "#7c3aed"]
        for si, r in enumerate(shared_recs):
            vec = np.array(r["_col_rms_vec"], dtype=float)
            med_v = max(float(np.median(vec)), 1e-12)
            vals = [float(vec[c]) / med_v for c in top_shared_chs]
            off = (si - (len(shared_recs) - 1) / 2.0) * w_b
            ax_res.bar(x_ch + off, vals, width=w_b * 0.9, color=cols_res[si % len(cols_res)], alpha=0.88, label=r["label"])
        ax_res.axhline(1.0, color="#64748b", ls="--", lw=1.0)
        ax_res.set_xticks(x_ch)
        ax_res.set_xticklabels([f"ch#{c}" for c in top_shared_chs])
        ax_res.set_ylabel(_txt(eff_lang, "通道 RMS / 整张量中位数 (倍数)", "Channel RMS / Tensor Median"))
        ax_res.set_title(_txt(eff_lang, f"指纹 C · {best_dim} 维残差流跨模块共享“超级通道”", f"Fingerprint C: Shared {best_dim}-dim Residual Super-Channels"))
        ax_res.legend(loc="upper right", fontsize=7.8)
    else:
        ax_res.text(0.5, 0.5, "Need >=2 modules sharing hidden dim", ha="center", va="center", transform=ax_res.transAxes)
        ax_res.set_title(_txt(eff_lang, "指纹 C · 残差流共享通道", "Fingerprint C: Shared Residual Channels"))

    # 5D: DC Sign Consistency (|mean|/rms) of Top-6 channels on strongest DC activation (e.g. wq_b | act)
    act_recs = [r for r in primary_records if r["operand"] == "activation" and r.get("top_channel_details")]
    dc_rec = max(act_recs, key=lambda r: max(d["sign_consistency"] for d in r["top_channel_details"][:5])) if act_recs else None
    if dc_rec is not None:
        dets = dc_rec["top_channel_details"][:6]
        y_dc = np.arange(len(dets))[::-1]
        sc_vals = [d["sign_consistency"] for d in dets]
        sc_cols = ["#059669" if d["mean_sign"] == "+" else "#ea580c" for d in dets]
        ax_dc.barh(y_dc, sc_vals, color=sc_cols, alpha=0.88, height=0.58)
        for idx_d, d in enumerate(dets):
            ax_dc.text(sc_vals[idx_d] + 0.015, y_dc[idx_d], f"{d['mean_sign']}{sc_vals[idx_d]:.3f} ({d['rms_over_med']}×)", va="center", fontsize=8.2, fontweight="bold", color=sc_cols[idx_d])
        ax_dc.axvline(0.9, color="#dc2626", ls="--", lw=1.1, alpha=0.7)
        ax_dc.set_xlim(0, 1.28)
        ax_dc.set_yticks(y_dc)
        ax_dc.set_yticklabels([f"ch#{d['col']}" for d in dets])
        ax_dc.set_xlabel(_txt(eff_lang, "符号一致性 |mean|/rms (接近 1.0 = 几乎恒正/恒负的直流偏置)", "DC Sign Consistency |mean|/rms (1.0 = Constant Bias)"))
        ax_dc.set_title(_txt(eff_lang, f"指纹 D · {dc_rec['label']} 恒定直流偏置通道 (绿=恒正, 橙=恒负)", f"Fingerprint D: {dc_rec['label']} Constant DC-Bias Channels"))
    else:
        ax_dc.axis("off")

    fig.suptitle(
        _txt(eff_lang, f"{model_name} 架构级空间指纹图谱（RoPE 周期 · SwiGLU 双胞胎 · 残差超级通道 · 直流偏置）", f"{model_name} Architectural Spatial Fingerprints"),
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    figs["S5"] = _save_fig(fig, os.path.join(out_dir, "figures", "S5_architecture_fingerprints_rope_swiglu_residual.png"), dpi)

    # --- Fig S6: Block-32 Lone-Wolf 90° Mirror Butterfly + Token-0 Burst Forward vs Backward ---
    non_wt = [r for r in primary_records if r["operand"] != "weights"]
    if non_wt:
        acts = [r for r in non_wt if r["operand"] == "activation"]
        grads = [r for r in non_wt if r["operand"] != "activation"]
        ordered_nw = acts + grads
        fig, (ax_bf, ax_t0) = plt.subplots(1, 2, figsize=(15.0, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

        y_nw = np.arange(len(ordered_nw))[::-1]
        s1 = np.array([r["block32_clustering"]["axis_neg1"]["solo_pct"] for r in ordered_nw])
        s2 = np.array([r["block32_clustering"]["axis_neg2"]["solo_pct"] for r in ordered_nw])
        ax_bf.barh(y_nw, -s1, color="#dc2626", alpha=0.88, height=0.62, label=_txt(eff_lang, "← 横着切块 ax=-1 块内单点独大率 (%)", "<- ax=-1 Single-Outlier Block %"))
        ax_bf.barh(y_nw, s2, color="#f59e0b", alpha=0.88, height=0.62, label=_txt(eff_lang, "竖着切块 ax=-2 块内单点独大率 (%) →", "ax=-2 Single-Outlier Block % ->"))
        ax_bf.axvline(0.0, color="#0f172a", lw=1.2)
        if acts and grads:
            split_y = len(grads) - 0.5
            ax_bf.axhline(split_y, color="#64748b", ls="--", lw=1.2)
            ax_bf.text(-108, split_y + 0.18, _txt(eff_lang, "▲ 前向激活（怕横着切块 ax=-1）", "^ Forward (ax=-1 risk)"), fontsize=8.0, color="#b91c1c", fontweight="bold")
            ax_bf.text(108, split_y - 0.35, _txt(eff_lang, "▼ 反向梯度（怕竖着切块 ax=-2）", "v Backward (ax=-2 risk)"), ha="right", fontsize=8.0, color="#b45309", fontweight="bold")
        for i in range(len(ordered_nw)):
            ax_bf.text(-s1[i] - 2.0, y_nw[i], f"{s1[i]:.0f}%", ha="right", va="center", fontsize=8.0, color="#b91c1c", fontweight="bold")
            ax_bf.text(s2[i] + 2.0, y_nw[i], f"{s2[i]:.0f}%", ha="left", va="center", fontsize=8.0, color="#b45309", fontweight="bold")
        ax_bf.set_xlim(-118, 118)
        ax_bf.set_xticks([-100, -50, 0, 50, 100])
        ax_bf.set_xticklabels(["100%", "50%", "0%", "50%", "100%"])
        ax_bf.set_yticks(y_nw)
        ax_bf.set_yticklabels([r["label"] for r in ordered_nw])
        ax_bf.set_xlabel(_txt(eff_lang, "含大数的 32 元素块中“只有 1 个大数”的占比 (%)", "Single-Outlier Block-32 Share (%)"))
        ax_bf.set_title(_txt(eff_lang, "前反向每 32 个数块内单点独大率 90° 反转对比", "Block-32 Single-Outlier 90-Deg Mirror Butterfly"))
        ax_bf.legend(loc="lower center", fontsize=8.0, ncol=2)

        # Right: Token-0 Burst Factor
        t0_vals = [r["row_position"]["row0_over_med"] for r in ordered_nw]
        t0_cols = ["#2563eb" if r["operand"] == "activation" else "#dc2626" for r in ordered_nw]
        ax_t0.barh(y_nw, t0_vals, color=t0_cols, alpha=0.88, height=0.62)
        ax_t0.axvline(1.0, color="#64748b", ls="--", lw=1.2, label=_txt(eff_lang, "常规均匀基准 (1.0×)", "Uniform Baseline (1.0x)"))
        if acts and grads:
            ax_t0.axhline(len(grads) - 0.5, color="#64748b", ls="--", lw=1.2)
        for i, v in enumerate(t0_vals):
            ax_t0.text(v + max(t0_vals) * 0.02, y_nw[i], f"{v:.2f}×", va="center", fontsize=8.3, fontweight="bold", color=t0_cols[i])
        ax_t0.set_xlim(0, max(t0_vals + [2.0]) * 1.22)
        ax_t0.set_yticks(y_nw)
        ax_t0.set_yticklabels([r["label"] for r in ordered_nw])
        ax_t0.set_xlabel(_txt(eff_lang, "第 0 行 RMS / 中位数行 RMS (第 0 个词首行放大倍数)", "Row-0 RMS / Median Row RMS"))
        ax_t0.set_title(_txt(eff_lang, "第 0 行（首词）爆发：前向平稳 (~1×) vs 反向显著放大", "Token-0 Burst: Forward (~1x) vs Backward"))
        ax_t0.legend(loc="lower right", fontsize=8.0)

        fig.suptitle(
            _txt(eff_lang, f"{model_name} 前反向空间方向 90° 翻转与首行爆发图谱", f"{model_name} Forward vs Backward Spatial Flip & Token-0 Burst"),
            fontsize=13.5,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        figs["S6"] = _save_fig(fig, os.path.join(out_dir, "figures", "S6_forward_vs_backward_mirror_and_token0.png"), dpi)

    return figs


_SPATIAL_GALLERY_META: List[Tuple[str, str, str]] = [
    (
        "S5_architecture_fingerprints_rope_swiglu_residual.png",
        "图 S5 · 四大架构指纹（MLA Q-rope 192/223 周期 · SwiGLU 成对通道 · 残差共用大数列 · 直流偏置）",
        "一图定格实测最显著的四项架构规律：wq_b 离群集中在 Q-rope 边界位、gate_up 梯度按 +2304 成对爆炸、5120 维三模块共享大数列、wq_b 激活呈恒定正负号偏置。",
    ),
    (
        "S6_forward_vs_backward_mirror_and_token0.png",
        "图 S6 · 前反向 Block-32 方向 90° 反转对比 & 反向第 0 行首词爆发",
        "直观对比前向激活（怕横着切块 ax=-1，单点独大占比高）与反向梯度（怕竖着切块 ax=-2，且第 0 行首词普遍暴涨数倍至十余倍）。",
    ),
    (
        "S1_outlier_decomposition_and_clustering.png",
        "图 S1 · 离群点 2D 空间归因（固定列 / 爆发行 / 交点 / 随机孤立点）与 Block-32 聚集性",
        "展示 Top 0.1% 极端点精确坐标归属：证明 wq_a/wq_b 97.5%~100% 为固定列、反向梯度 62%~100% 为爆发行、moe.down 激活是唯一 77.7% 随机孤立点主导的前向张量。",
    ),
    (
        "S2_channel_persistence_and_periodicity.png",
        "图 S2 · 跨步 / 跨卡 / 跨精度 / 跨层通道持久性热力图 & 列方向周期自相关谱",
        "证实 BF16 与 MXFP8 离群通道高度锁死（Jaccard 0.77~1.00），并直接抓出 wq_b 权重/梯度的 lag=32 超强周期自相关（r=0.84）。",
    ),
    (
        "S3_row_position_and_expert_profile.png",
        "图 S3 · 行方向归一化位置剖面 & 单 Attention Head 折叠剖面",
        "检验离群点在行方向从头部（0%）到尾部（100%）的分布密度，以及单 Head 内部通道幅值起伏。",
    ),
    (
        "S4_outlier_2d_location_map.png",
        "图 S4 · 核心张量 Top 0.1% 离群点精确 2D 坐标分布图",
        "将真实矩阵中的极端离群坐标直接画在 [Row, Col] 平面上，肉眼区分竖条纹、横条纹与散点分布。",
    ),
]


def _write_spatial_gallery(model_name: str, out_dir: str, fig_paths: Dict[str, str]) -> str:
    """Write a clean offline HTML gallery bundling all generated spatial PNGs (S1..S6) with Chinese takeaways."""
    avail = {os.path.basename(p) for p in fig_paths.values()}
    cards: List[str] = []
    for fname, title, desc in _SPATIAL_GALLERY_META:
        if avail and fname not in avail:
            continue
        cards.append(
            f'<article class="card">'
            f'<h3>{html.escape(title)}</h3>'
            f'<p>{html.escape(desc)}</p>'
            f'<img src="figures/{html.escape(fname)}" alt="{html.escape(title)}" loading="lazy" />'
            f'</article>'
        )
    page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{html.escape(model_name)} 空间与离群位置特征可视化画廊</title>
<style>
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Microsoft YaHei", "PingFang SC", sans-serif; background: #f1f5f9; color: #0f172a; }}
  .wrap {{ max-width: 1200px; margin: 0 auto; padding: 24px 16px 48px; }}
  .hdr {{ background: #0f172a; color: #fff; border-radius: 14px; padding: 22px 26px; margin-bottom: 20px; }}
  .hdr h1 {{ margin: 0 0 6px; font-size: 22px; }}
  .hdr p {{ margin: 0; font-size: 13px; color: #cbd5e1; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 18px 20px; margin-bottom: 18px; box-shadow: 0 2px 10px rgba(15,23,42,0.04); }}
  .card h3 {{ margin: 0 0 6px; font-size: 16px; color: #1e293b; }}
  .card p {{ margin: 0 0 12px; font-size: 13px; color: #475569; line-height: 1.55; }}
  .card img {{ width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 8px; display: block; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <h1>{html.escape(model_name)} 空间、方向与离群位置特征图谱（S1–S6）</h1>
    <p>配套文字报告：spatial_patterns_report.md · 数值表：tables/spatial_outlier_summary.csv</p>
  </div>
  {''.join(cards) if cards else '<div class="card"><p>未生成 PNG 图表（--no-plots 模式）。</p></div>'}
</div>
</body>
</html>
"""
    g_path = os.path.join(out_dir, "spatial_gallery.html")
    with open(g_path, "w", encoding="utf-8") as f:
        f.write(page)
    return g_path


# ---------------------------------------------------------------------------
# End-to-End Spatial Analysis Driver
# ---------------------------------------------------------------------------


def _parse_int_id(val: Any) -> int:
    if isinstance(val, int):
        return val
    s = str(val)
    digits = "".join(ch for ch in s if ch.isdigit())
    return int(digits) if digits else 0


def run_spatial_analysis(
    root: str,
    out_dir: str,
    fmt: str = "auto",
    precisions: Optional[List[str]] = None,
    steps: Optional[List[str]] = None,
    ranks: Optional[List[str]] = None,
    layers: Optional[List[str]] = None,
    entry_snapshot: Optional[str] = None,
    device: str = "cpu",
    lang: str = "auto",
    dpi: int = 300,
    no_plots: bool = False,
) -> Dict[str, Any]:
    """Scan raw dump tensors, extract spatial/positional/periodic outlier patterns, and export report + figures."""
    from .metrics import normalize_device

    dev = normalize_device(device)
    adapter = detect_adapter(
        root=root,
        fmt=fmt,
        entry_snapshot=entry_snapshot,
        precisions=precisions,
        steps=steps,
        ranks=ranks,
        layers=layers,
    )
    model_name = adapter.model_name()
    units = adapter.discover_units()
    print(f"[spatial] Format={adapter.format_name} | Model={model_name} | Scanning {len(units)} units on {dev}")

    records_by_sig: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    seen_primary_role: Dict[Tuple[Any, ...], int] = {}
    role_prio = {"forward": 0, "dgrad_and_wgrad": 1, "dgrad": 2, "wgrad": 3}

    for u in units:
        for item in adapter.iter_unit_tensors(u, device=dev):
            ident = item.identity
            sig = (
                str(ident.get("precision", "bf16")),
                _parse_int_id(ident.get("step", 0)),
                _parse_int_id(ident.get("layer", 0)),
                _parse_int_id(ident.get("rank", 0)),
                str(ident.get("module", "unknown")),
                str(ident.get("operand", "unknown")),
            )
            rp = role_prio.get(str(ident.get("consumer_role", "forward")), 9)
            if sig in seen_primary_role and rp >= seen_primary_role[sig]:
                continue
            seen_primary_role[sig] = rp

            feats = analyze_tensor_spatial_features(item.tensor, group_ends=item.group_ends)
            records_by_sig[sig] = {
                "precision": sig[0],
                "step": sig[1],
                "layer": sig[2],
                "rank": sig[3],
                "module": sig[4],
                "operand": sig[5],
                "label": short_label(sig[4], sig[5]),
                **feats,
            }

    all_records = list(records_by_sig.values())
    persistence = compute_cross_slice_persistence(all_records)

    # Choose primary slice (prefer bf16 or first precision, latest step, lowest layer/rank) for summary table & S1..S4 plots
    precs_avail = sorted({r["precision"] for r in all_records})
    p_prec = "bf16" if "bf16" in precs_avail else (precs_avail[0] if precs_avail else "bf16")
    prec_recs = [r for r in all_records if r["precision"] == p_prec]
    p_step = max((r["step"] for r in prec_recs), default=0)
    step_recs = [r for r in prec_recs if r["step"] == p_step]

    # Pick one canonical record per (module, operand) (prefer lowest rank, lowest layer)
    by_mo: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in sorted(step_recs, key=lambda x: (x["rank"], x["layer"])):
        k = (r["module"], r["operand"])
        if k not in by_mo:
            by_mo[k] = r
    op_ord = {"activation": 0, "activation_grad": 1, "weights": 2}
    primary_recs = sorted(by_mo.values(), key=lambda x: (op_ord.get(x["operand"], 9), x["module"]))

    summary_rows: List[Dict[str, Any]] = []
    for r in primary_recs:
        d = r["outlier_decomposition"]
        cp = r["column_periodicity"]
        rp_info = r["row_position"]
        b32 = r["block32_clustering"]
        zr = r["zero_row_spatial"]
        summary_rows.append(
            {
                "label": r["label"],
                "module": r["module"],
                "operand": r["operand"],
                "shape": str(r["shape_analyzed"]),
                "col_driven_pct": d["total_column_driven_pct"],
                "row_driven_pct": d["total_row_driven_pct"],
                "intersection_pct": d["intersection_pct"],
                "isolated_pct": d["isolated_point_pct"],
                "solo_blk_neg1_pct": b32["axis_neg1"]["solo_pct"],
                "solo_blk_neg2_pct": b32["axis_neg2"]["solo_pct"],
                "adj_col_corr": b32["adjacent_col_abs_corr"],
                "adj_row_corr": b32["adjacent_row_abs_corr"],
                "row0_over_med": rp_info["row0_over_med"],
                "head4_over_med": rp_info["head4_max_over_med"],
                "dominant_period": cp["dominant_period"],
                "dominant_period_corr": cp["dominant_period_corr"],
                "front_vs_back_rms_ratio": cp["front_vs_back_rms_ratio"],
                "front_half_outlier_pct": cp["front_half_outlier_pct"],
                "head_fold_dim": cp["head_fold_dim"],
                "head_fold_max_over_min": cp["head_fold_max_over_min"],
                "zero_row_pct": zr["zero_row_pct"],
                "zero_row_loc": zr["location_tag"],
                "top5_channels": ",".join(str(x) for x in r["top_channel_ids"][:5]),
                "top_channel_details": r["top_channel_details"],
            }
        )

    os.makedirs(os.path.join(out_dir, "tables"), exist_ok=True)
    csv_path = os.path.join(out_dir, "tables", "spatial_outlier_summary.csv")
    csv_cols = [
        "label", "module", "operand", "shape", "col_driven_pct", "row_driven_pct",
        "intersection_pct", "isolated_pct", "solo_blk_neg1_pct", "solo_blk_neg2_pct",
        "adj_col_corr", "adj_row_corr", "row0_over_med", "head4_over_med",
        "dominant_period", "dominant_period_corr", "front_vs_back_rms_ratio",
        "front_half_outlier_pct", "head_fold_dim", "head_fold_max_over_min",
        "zero_row_pct", "zero_row_loc", "top5_channels",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        for row in summary_rows:
            w.writerow(row)

    md_path = os.path.join(out_dir, "spatial_patterns_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_spatial_markdown(model_name, summary_rows, persistence))

    # Save stripped JSON (omit heavy internal scatter & full channel vectors)
    clean_records = [
        {k: v for k, v in rec.items() if not k.startswith("_")}
        for rec in all_records
    ]
    json_path = os.path.join(out_dir, "spatial_patterns.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": model_name,
                "primary_slice": {"precision": p_prec, "step": p_step},
                "summary": summary_rows,
                "persistence": persistence,
                "records": clean_records,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    fig_paths: Dict[str, str] = {}
    if not no_plots:
        fig_paths = _plot_spatial_figures(model_name, primary_recs, persistence, out_dir, lang=lang, dpi=dpi)
    gallery_path = _write_spatial_gallery(model_name, out_dir, fig_paths)

    print(
        f"[spatial] Done! Analyzed {len(all_records)} tensor slices:\n"
        f"  - Gallery : {gallery_path}\n"
        f"  - Report  : {md_path}\n"
        f"  - JSON    : {json_path}\n"
        f"  - CSV     : {csv_path}\n"
        f"  - Figures : {len(fig_paths)} PNGs in {os.path.join(out_dir, 'figures')}"
    )
    return {
        "gallery_html": gallery_path,
        "report_md": md_path,
        "json_path": json_path,
        "csv_path": csv_path,
        "figures": fig_paths,
    }


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description="Analyze directional, positional, periodic, Block-32 clustering, and cross-slice outlier patterns."
    )
    ap.add_argument("--root", required=True, help="Dump root directory (DeepSeek dsv41 or Qwen ctlab_manifest)")
    ap.add_argument("--out-dir", default="./output/spatial_analysis", help="Output directory for report, CSV, JSON, and figures")
    ap.add_argument("--format", default="auto", choices=["auto", "dsv41", "ctlab_manifest", "kimi_gmm", "generic"])
    ap.add_argument("--precisions", nargs="+", default=None, help="Filter precisions (e.g. bf16 mxfp8)")
    ap.add_argument("--steps", nargs="+", default=None, help="Filter steps (e.g. step_0001 step_0015 step_0030)")
    ap.add_argument("--ranks", nargs="+", default=None, help="Filter ranks (e.g. rank_0 rank_1)")
    ap.add_argument("--layers", nargs="+", default=None, help="Filter layers (e.g. layer_00 layer_04 layer_09)")
    ap.add_argument("--entry-snapshot", default=None, help="Optional entry_snapshot dir for DeepSeek .pt dumps")
    ap.add_argument("--device", default="cuda", help="Compute device (cuda / cuda:0 / cpu)")
    ap.add_argument("--lang", default="auto", choices=["auto", "zh", "en"])
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--no-plots", action="store_true", help="Export only Markdown/CSV/JSON without matplotlib figures")
    args = ap.parse_args(argv)

    run_spatial_analysis(
        root=args.root,
        out_dir=args.out_dir,
        fmt=args.format,
        precisions=args.precisions,
        steps=args.steps,
        ranks=args.ranks,
        layers=args.layers,
        entry_snapshot=args.entry_snapshot,
        device=args.device,
        lang=args.lang,
        dpi=args.dpi,
        no_plots=args.no_plots,
    )


if __name__ == "__main__":
    main()
