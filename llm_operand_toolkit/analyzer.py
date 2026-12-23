"""Unified multi-GPU LLM operand distribution analyzer (supports DeepSeek V4.1, Qwen ctlab, and generic dumps).

Extracts global distribution statistics, directional (row/col/block-32) structure,
BF16 precision metrics, bidirectional MXFP8 metrics, FP8-grid weight detection,
MoE routing stats, and automatic distribution archetype tags.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from .adapters import DeepSeekV41Adapter, detect_adapter
from .matmul_sim import quick_spatial_metrics
from .metrics import (
    FP8_SPECS,
    Q_GRID_CORE,
    Q_GRID_STRUCT,
    classify_distribution_tags,
    eval_bf16_metrics,
    eval_mxfp8_axis_metrics,
    fast_quantiles,
    normalize_device,
    safe_rms,
)
from .spatial_analyzer import summarize_zero_row_runs


def _moments(x: torch.Tensor) -> Tuple[float, float, float, float]:
    """Return ``(mean, std, skewness, excess_kurtosis)`` safely without FP32 overflow/underflow."""
    flat = x.reshape(-1).float()
    flat = flat[torch.isfinite(flat)]
    if flat.numel() == 0:
        return 0.0, 0.0, 0.0, 0.0
    scale = float(flat.abs().max().item())
    if not math.isfinite(scale) or scale == 0.0:
        return 0.0, 0.0, 0.0, 0.0
    fn = flat / scale
    mean_n = fn.mean()
    diff_n = fn - mean_n
    var_n = diff_n.pow(2).mean()
    std_n = var_n.sqrt()
    sn = float(std_n.item())
    mean_val = float(mean_n.item()) * scale
    std_val = sn * scale
    if sn < 1e-12 or std_val < 1e-38:
        return mean_val, std_val, 0.0, 0.0
    z = diff_n / std_n
    zm = float(z.abs().max().item())
    if not math.isfinite(zm) or zm == 0.0:
        return mean_val, std_val, 0.0, 0.0
    zn = z / zm
    skew = float(zn.pow(3).mean().item()) * (zm ** 3)
    kurt = float(zn.pow(4).mean().item()) * (zm ** 4) - 3.0
    if not math.isfinite(skew):
        skew = 0.0
    if not math.isfinite(kurt):
        kurt = 0.0
    return mean_val, std_val, skew, kurt


def _two_level_log_scale(log_s: torch.Tensor, block_size: int = 32) -> Dict[str, Any]:
    """Decompose log-scale ``[E, L]`` into 32-element block medians + local intra-block residuals."""
    assert log_s.ndim == 2
    E, L = log_s.shape
    if L >= block_size:
        n_blk = L // block_size
        trimmed = log_s[:, : n_blk * block_size].reshape(E, n_blk, block_size)
        blk_med = trimmed.median(dim=-1).values
        local = trimmed - blk_med.unsqueeze(-1)
        return {
            "block_size": block_size,
            "block_quantiles": [round(v, 6) for v in fast_quantiles(blk_med, Q_GRID_STRUCT)],
            "local_quantiles": [round(v, 6) for v in fast_quantiles(local, Q_GRID_STRUCT)],
        }
    return {
        "block_size": block_size,
        "block_quantiles": [0.0 for _ in Q_GRID_STRUCT],
        "local_quantiles": [round(v, 6) for v in fast_quantiles(log_s, Q_GRID_STRUCT)],
    }


def _extract_spatial_model(
    X_fit: torch.Tensor,
    X_full: torch.Tensor,
    row_is_zero: torch.Tensor,
    g_rms: float,
    eps: float = 1e-12,
) -> Dict[str, Any]:
    """Extract lightweight 2D spatial structure for faithful synthesis (attribution, spikes, DC bias, periodicity, twins)."""
    E, M, C = int(X_full.shape[0]), int(X_full.shape[1]), int(X_full.shape[2])
    z_loc = (
        summarize_zero_row_runs([bool(v) for v in row_is_zero[0].cpu().tolist()])["location_tag"]
        if (E == 1 and M > 1)
        else ("scattered" if bool(row_is_zero.any()) else "none")
    )
    default_sm: Dict[str, Any] = {
        "outlier_pattern": "uniform",
        "col_driven_pct": 0.0,
        "row_driven_pct": 0.0,
        "intersection_pct": 0.0,
        "isolated_point_pct": 0.0,
        "isolated_spike_rate": 0.0,
        "isolated_spike_pos_prob": 0.5,
        "isolated_spike_abs_over_rms_q": [0.0, 0.0, 0.0, 0.0, 0.0],
        "dc_col_ratio": 0.0,
        "dc_col_mean_strength": 0.0,
        "dc_col_pos_prob": 0.5,
        "periodic_col_stride": None,
        "periodic_col_offsets": [],
        "periodic_col_mult": 1.0,
        "periodic_col_corr": 0.0,
        "twin_col_corr": 0.0,
        "zero_row_location": z_loc,
    }
    x2_act = X_fit.reshape(-1, C)
    x2_full = X_full.reshape(-1, C)
    if x2_act.shape[0] < 2 or C < 2:
        return default_sm

    qsm = quick_spatial_metrics(x2_full)
    sm = dict(default_sm)
    sm.update(
        {
            "outlier_pattern": qsm["outlier_pattern"],
            "col_driven_pct": qsm["col_driven_pct"],
            "row_driven_pct": qsm["row_driven_pct"],
            "intersection_pct": qsm["intersection_pct"],
            "isolated_point_pct": qsm["isolated_point_pct"],
            "zero_row_location": z_loc,
        }
    )

    # 1. Isolated spike residual profile on active rows
    abs_act = x2_act.abs()
    col_rms = safe_rms(x2_act, dim=0)
    row_rms = safe_rms(x2_act, dim=1)
    flat_abs = abs_act.reshape(-1)
    n_el = flat_abs.numel()
    if n_el > 2_000_000:
        thresh = float(torch.quantile(flat_abs[:: max(1, n_el // 2_000_000)], 0.999).item())
    else:
        thresh = float(torch.quantile(flat_abs, 0.999).item())
    thresh = max(thresh, eps)
    out_mask = abs_act >= thresh
    k_c = max(1, int(math.ceil(C * 0.01)))
    k_r = max(1, int(math.ceil(int(x2_act.shape[0]) * 0.01)))
    hot_c = torch.zeros(C, dtype=torch.bool, device=x2_act.device)
    hot_c[torch.topk(col_rms, k=min(k_c, C)).indices] = True
    hot_r = torch.zeros(int(x2_act.shape[0]), dtype=torch.bool, device=x2_act.device)
    hot_r[torch.topk(row_rms, k=min(k_r, int(x2_act.shape[0]))).indices] = True
    iso_mask = out_mask & ~hot_c.unsqueeze(0) & ~hot_r.unsqueeze(1)
    n_iso = int(iso_mask.sum().item())
    if n_iso >= 4 and g_rms > eps:
        iso_vals = x2_act[iso_mask]
        sm["isolated_spike_rate"] = round(n_iso / max(n_el, 1), 6)
        sm["isolated_spike_pos_prob"] = round(float((iso_vals > 0).float().mean().item()), 4)
        sm["isolated_spike_abs_over_rms_q"] = [
            round(v, 4) for v in fast_quantiles(iso_vals.abs() / max(g_rms, eps), [0.1, 0.25, 0.5, 0.75, 0.95])
        ]

    # 2. DC same-sign consistency on hot columns
    col_mean = x2_act.mean(dim=0)
    col_sign_cons = (col_mean.abs() / col_rms.clamp_min(eps)).clamp(0.0, 1.0)
    col_rms_med = float(col_rms.median().item()) + eps
    dc_mask = (col_sign_cons >= 0.75) & (col_rms >= 1.5 * col_rms_med)
    if bool(dc_mask.any()):
        sm["dc_col_ratio"] = round(float(dc_mask.float().mean().item()), 6)
        sm["dc_col_mean_strength"] = round(float(col_sign_cons[dc_mask].mean().item()), 4)
        sm["dc_col_pos_prob"] = round(float((col_mean[dc_mask] >= 0).float().mean().item()), 4)

    # 3. Column periodicity (RoPE / head-folded peaks) & SwiGLU +H twin correlation
    log_c = torch.log(col_rms.clamp_min(eps))
    centered = log_c - log_c.mean()
    var = float((centered * centered).sum().item())
    if var > 1e-18:
        best_p: Optional[int] = None
        best_corr = 0.0
        for lag in (32, 64, 128, 256):
            if lag * 2 <= C:
                corr = float((centered[:-lag] * centered[lag:]).sum().item()) / var
                if corr > best_corr:
                    best_corr = corr
                    best_p = lag
        if best_p is not None and best_corr >= 0.30:
            fold_d = next((d for d in (256, 128, 64, 32) if C >= 2 * d and C % d == 0 and d >= best_p), best_p)
            if C % fold_d == 0 and C >= 2 * fold_d:
                fold_prof = col_rms.reshape(-1, fold_d).mean(dim=0)
                f_med = float(fold_prof.median().item()) + eps
                ratios = fold_prof / f_med
                peak_idx = torch.nonzero(ratios >= 1.5, as_tuple=False).reshape(-1)
                if peak_idx.numel() > 0:
                    order = torch.argsort(ratios[peak_idx], descending=True)[:4]
                    sel_off = [int(peak_idx[i].item()) for i in order]
                    sm["periodic_col_stride"] = int(fold_d)
                    sm["periodic_col_offsets"] = sel_off
                    sm["periodic_col_mult"] = round(float(ratios[peak_idx[order]].mean().item()), 3)
                    sm["periodic_col_corr"] = round(best_corr, 4)

        if C >= 64 and C % 2 == 0:
            half = C // 2
            a = log_c[:half] - log_c[:half].mean()
            b = log_c[half:] - log_c[half:].mean()
            denom = math.sqrt(float((a * a).sum().item()) * float((b * b).sum().item()))
            if denom > 1e-18:
                sm["twin_col_corr"] = round(max(0.0, float((a * b).sum().item()) / denom), 4)

    return sm


def factorize_tensor(x_active: torch.Tensor, eps: float = 1e-12) -> Dict[str, Any]:
    """2-level algebraic factorization: ``X = (Z * s_r) * s_c + b_c`` on ``[E, M, C]``."""
    x_f = x_active.float()
    orig_ndim = x_f.ndim
    if orig_ndim == 1:
        X = x_f.unsqueeze(0).unsqueeze(0)
    elif orig_ndim == 2:
        X = x_f.unsqueeze(0)
    elif orig_ndim == 3:
        X = x_f
    else:
        X = x_f.reshape(-1, x_f.shape[-2], x_f.shape[-1])

    nonfinite_mask = ~torch.isfinite(X)
    nonfinite_ratio = float(nonfinite_mask.float().mean().item())
    if nonfinite_ratio > 0.0:
        X = torch.where(nonfinite_mask, torch.zeros_like(X), X)

    E, M, C = X.shape

    col_is_zero = X.abs().amax(dim=-2) == 0
    row_is_zero = X.abs().amax(dim=-1) == 0
    zero_col_ratio = float(col_is_zero.float().mean().item())
    zero_row_ratio = float(row_is_zero.float().mean().item())

    zero_row_contiguous_ratio = 0.0
    if E == 1 and M > 1:
        rz = row_is_zero[0]
        n_zr = int(rz.sum().item())
        if n_zr >= 2:
            adj_same = int((rz[:-1] & rz[1:]).sum().item())
            zero_row_contiguous_ratio = adj_same / max(n_zr - 1, 1)

    if E == 1 and 0 < int(row_is_zero[0].sum().item()) < M:
        X_fit = X[:, ~row_is_zero[0], :]
    else:
        X_fit = X

    E_f, M_f, _ = X_fit.shape
    if M_f > 1:
        b_c = X_fit.mean(dim=-2, keepdim=True)
        X_c = X_fit - b_c
        s_c = safe_rms(X_c, dim=-2, keepdim=True).clamp_min(eps)
        b_c_norm = b_c / s_c
        Y = X_c / s_c
    else:
        # 1D tensors (e.g. bias/dbias) or single-active-row slices have no intra-column variance,
        # but preserving their block-32 RMS envelope along C keeps MXFP8 E8M0 scales & SQNR aligned.
        b_c = torch.zeros_like(X_fit)
        b_c_norm = torch.zeros_like(X_fit)
        if C >= 32:
            n_full = C // 32
            blks = X_fit[:, :, : n_full * 32].reshape(E_f, 1, n_full, 32)
            blk_rms = safe_rms(blks, dim=-1).clamp_min(eps)
            s_c_full = blk_rms.repeat_interleave(32, dim=-1)
            if C > n_full * 32:
                tail_rms = safe_rms(X_fit[:, :, n_full * 32 :], dim=-1, keepdim=True).clamp_min(eps)
                s_c = torch.cat([s_c_full, tail_rms.expand(E_f, 1, C - n_full * 32)], dim=-1)
            else:
                s_c = s_c_full
            Y = X_fit / s_c
        else:
            s_c = torch.ones_like(X_fit)
            Y = X_fit
    s_r = safe_rms(Y, dim=-1, keepdim=True).clamp_min(eps)
    Z = Y / s_r

    chan_absmax = X_fit.abs().amax(dim=-2).reshape(-1)
    chan_rms = safe_rms(X_fit, dim=-2).reshape(-1)
    row_rms = safe_rms(X_fit, dim=-1).reshape(-1)

    chan_absmax_med = float(chan_absmax.median().item()) + eps
    chan_rms_med = float(chan_rms.median().item()) + eps
    row_rms_med = float(row_rms.median().item()) + eps

    row0_scale_ratio = 1.0
    if E_f == 1 and M_f > 1:
        s_r_1d = s_r[0, :, 0]
        row0_scale_ratio = float((s_r_1d[0] / s_r_1d.median().clamp_min(eps)).item())

    z_mean, z_std, z_skew, z_kurt = _moments(Z)
    g_mean, g_std, g_skew, g_kurt = _moments(X)
    g_rms = float(safe_rms(X).item())
    g_min = float(X.min().item())
    g_max = float(X.max().item())
    g_absmax = max(abs(g_min), abs(g_max))
    zero_ratio = float((X == 0).float().mean().item())
    zero_ratio_active = float((X_fit == 0).float().mean().item())
    near_zero_ratio = float((X.abs() < 1e-6).float().mean().item())
    neg_ratio = float((X < 0).float().mean().item())
    pos_neg_ratio = (max(g_max, 0.0) + eps) / (max(-g_min, 0.0) + eps)

    z_abs = (X - g_mean).abs() / max(g_std, eps)
    out_6s = float((z_abs > 6.0).float().mean().item())
    out_10s = float((z_abs > 10.0).float().mean().item())

    nz = X.reshape(-1)
    nz = nz[(nz != 0) & torch.isfinite(nz)].abs()
    if nz.numel() > 0:
        exps = torch.floor(torch.log2(nz)).to(torch.int64)
        uniq_e, cnt_e = torch.unique(exps, return_counts=True)
        tot_e = int(cnt_e.sum().item())
        exp_hist = {int(u.item()): round(float(c.item()) / tot_e, 6) for u, c in zip(uniq_e, cnt_e)}
        exp_span = [int(uniq_e[0].item()), int(uniq_e[-1].item())]
    else:
        exp_hist, exp_span = {}, [0, 0]

    expert_rms = safe_rms(X, dim=(-2, -1))
    expert_rms_ratio = float((expert_rms.max() / expert_rms.min().clamp_min(eps)).item()) if E > 1 else 1.0

    canon_shape = [int(E), int(M), int(C)] if orig_ndim == 3 else ([int(C)] if orig_ndim == 1 else [int(M), int(C)])
    spatial_model = _extract_spatial_model(X_fit, X, row_is_zero, g_rms=g_rms, eps=eps)

    return {
        "canonical_shape": canon_shape,
        "global": {
            "mean": round(g_mean, 8),
            "std": round(g_std, 8),
            "rms": round(g_rms, 8),
            "min": round(g_min, 8),
            "max": round(g_max, 8),
            "absmax": round(g_absmax, 8),
            "skewness": round(g_skew, 4),
            "excess_kurtosis": round(g_kurt, 4),
            "nonfinite_ratio": round(nonfinite_ratio, 6),
            "exact_zero_ratio": round(zero_ratio, 6),
            "near_zero_ratio": round(near_zero_ratio, 6),
            "zero_col_ratio": round(zero_col_ratio, 6),
            "zero_row_ratio": round(zero_row_ratio, 6),
            "neg_ratio": round(neg_ratio, 6),
            "pos_neg_absmax_ratio": round(pos_neg_ratio, 4),
            "outlier_6sigma_ratio": round(out_6s, 6),
            "outlier_10sigma_ratio": round(out_10s, 6),
            "exp_span": exp_span,
            "exp_hist": exp_hist,
            "summary_quantiles_p": [0.0001, 0.001, 0.01, 0.5, 0.99, 0.999, 0.9999, 1.0],
            "summary_quantiles_v": [
                round(v, 8)
                for v in fast_quantiles(X, [0.0001, 0.001, 0.01, 0.5, 0.99, 0.999, 0.9999, 1.0])
            ],
        },
        "structure": {
            "chan_absmax_max_over_med": round(float(chan_absmax.max().item()) / chan_absmax_med, 4),
            "chan_rms_max_over_med": round(float(chan_rms.max().item()) / chan_rms_med, 4),
            "row_rms_max_over_med": round(float(row_rms.max().item()) / row_rms_med, 4),
            "massive_row_5x_ratio": round(float((row_rms > 5.0 * row_rms_med).float().mean().item()), 6),
            "row0_scale_ratio": round(row0_scale_ratio, 4),
            "expert_rms_max_over_min": round(expert_rms_ratio, 4),
        },
        "generative_model": {
            "q_grid_core": Q_GRID_CORE,
            "q_grid_struct": Q_GRID_STRUCT,
            "chan_log_scale": _two_level_log_scale(torch.log(s_c.squeeze(1)), block_size=32),
            "chan_norm_bias_quantiles": [round(v, 6) for v in fast_quantiles(b_c_norm, Q_GRID_STRUCT)],
            "row_log_scale": _two_level_log_scale(torch.log(s_r.squeeze(-1)), block_size=32),
            "row0_scale_ratio": round(row0_scale_ratio, 4),
            "z_core_quantiles": [round(v, 6) for v in fast_quantiles(Z, Q_GRID_CORE)],
            "global_core_quantiles": [round(v, 8) for v in fast_quantiles(X_fit, Q_GRID_CORE)],
            "z_stats": {
                "mean": round(z_mean, 6),
                "std": round(z_std, 6),
                "skew": round(z_skew, 4),
                "excess_kurtosis": round(z_kurt, 4),
            },
            "exact_zero_ratio": round(zero_ratio, 6),
            "exact_zero_ratio_active": round(zero_ratio_active, 6),
            "zero_col_ratio": round(zero_col_ratio, 6),
            "zero_row_ratio": round(zero_row_ratio, 6),
            "zero_row_contiguous_ratio": round(zero_row_contiguous_ratio, 4),
            "spatial_model": spatial_model,
        },
    }


def detect_fp8_grid_init(
    x_active: torch.Tensor,
    mxfp8_neg1: Dict[str, Any],
    fp8_dtype_name: str = "float8_e4m3fn",
) -> Dict[str, Any]:
    """Detect whether a BF16/FP32 tensor sits on (or slightly perturbed from) a global power-of-2 FP8 grid."""
    sqnr = float(mxfp8_neg1.get("sqnr_db", 0.0))
    if not math.isfinite(sqnr) or sqnr < 36.0 or x_active.numel() == 0:
        return {
            "enabled": False,
            "grid_sqnr_db": round(sqnr, 4) if math.isfinite(sqnr) else 0.0,
            "moved_ratio": 1.0,
            "moved_rms": 0.0,
            "no_clip_mantissa": False,
        }

    x_f = x_active.float()
    if not bool(torch.isfinite(x_f).all()):
        x_f = torch.where(torch.isfinite(x_f), x_f, torch.zeros_like(x_f))
    absmax = float(x_f.abs().max().item())
    if not math.isfinite(absmax) or absmax <= 0.0:
        return {
            "enabled": False,
            "grid_sqnr_db": round(sqnr, 4),
            "moved_ratio": 0.0,
            "moved_rms": 0.0,
            "no_clip_mantissa": False,
        }

    spec = FP8_SPECS[fp8_dtype_name]
    no_clip_mantissa = float(mxfp8_neg1.get("clipped_rate", 1.0)) < 1e-5
    g_scale = 2.0 ** (math.floor(math.log2(absmax)) - spec["max_exp"])
    torch_dt = getattr(torch, fp8_dtype_name)
    q_fp8 = (x_f / g_scale).clamp(-spec["max_val"], spec["max_val"]).to(torch_dt)
    if no_clip_mantissa and fp8_dtype_name == "float8_e4m3fn":
        q_u8 = q_fp8.view(torch.uint8)
        bad_m = ((q_u8 & 0x78) != 0) & ((q_u8 & 0x07) == 0x07)
        q_fp8 = torch.where(bad_m, q_u8 - 1, q_u8).view(torch_dt)
    x_snap = q_fp8.float() * g_scale
    err = x_f - x_snap
    moved = err.abs() > 1e-12
    moved_ratio = float(moved.float().mean().item())
    moved_rms = float(safe_rms(err[moved]).item()) if bool(moved.any()) else 0.0
    return {
        "enabled": True,
        "fp8_dtype": fp8_dtype_name,
        "no_clip_mantissa": no_clip_mantissa,
        "grid_sqnr_db": round(sqnr, 4),
        "moved_ratio": round(moved_ratio, 6),
        "moved_rms": round(moved_rms, 8),
    }


def analyze_single_tensor(
    x: torch.Tensor,
    identity: Dict[str, Any],
    sim_scale_rule: str = "ocp_floor",
    fp8_dtype: str = "float8_e4m3fn",
    group_ends: Optional[List[int]] = None,
    moe_info: Optional[Dict[str, Any]] = None,
    raw_mxfp8_hw: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute a complete numerical profile (global + directional + BF16 + MXFP8 + tags) for one tensor."""
    prof = factorize_tensor(x)
    prof["identity"] = identity
    prof["moe"] = moe_info
    prof["sim_scale_rule"] = sim_scale_rule
    prof["bf16_metrics"] = eval_bf16_metrics(x)
    prof["mxfp8_axis_neg1"] = eval_mxfp8_axis_metrics(
        x, axis=-1, fp8_dtype_name=fp8_dtype, scale_rule=sim_scale_rule, group_ends=None
    )
    ax2 = -2 if x.ndim >= 2 else 0
    prof["mxfp8_axis_neg2"] = eval_mxfp8_axis_metrics(
        x,
        axis=ax2,
        fp8_dtype_name=fp8_dtype,
        scale_rule=sim_scale_rule,
        group_ends=group_ends if (x.ndim == 2 and group_ends is not None) else None,
    )
    if identity.get("precision") in ("bf16", "fp32", "fp16") and x.ndim >= 2 and x.numel() >= 1024:
        prof["fp8_grid_init"] = detect_fp8_grid_init(x, prof["mxfp8_axis_neg1"], fp8_dtype)
    else:
        prof["fp8_grid_init"] = {
            "enabled": False,
            "grid_sqnr_db": 0.0,
            "moved_ratio": 1.0,
            "moved_rms": 0.0,
            "no_clip_mantissa": False,
        }
    if raw_mxfp8_hw is not None:
        prof["raw_mxfp8_hw"] = raw_mxfp8_hw
    prof["distribution_tags"] = classify_distribution_tags(prof)
    return prof


def aggregate_profiles(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Average quantile curves & summary metrics across layers/ranks to form a pooled profile."""
    assert entries
    base = json.loads(json.dumps(entries[0]))

    def _avg_list(getter) -> List[float]:
        lists = [getter(e) for e in entries]
        n = len(lists[0])
        return [round(sum(lst[i] for lst in lists) / len(lists), 8) for i in range(n)]

    def _avg_scalar(getter) -> float:
        vals = [getter(e) for e in entries]
        return round(sum(vals) / len(vals), 6)

    gm = base["generative_model"]
    gm["chan_log_scale"]["block_quantiles"] = _avg_list(lambda e: e["generative_model"]["chan_log_scale"]["block_quantiles"])
    gm["chan_log_scale"]["local_quantiles"] = _avg_list(lambda e: e["generative_model"]["chan_log_scale"]["local_quantiles"])
    gm["chan_norm_bias_quantiles"] = _avg_list(lambda e: e["generative_model"]["chan_norm_bias_quantiles"])
    gm["row_log_scale"]["block_quantiles"] = _avg_list(lambda e: e["generative_model"]["row_log_scale"]["block_quantiles"])
    gm["row_log_scale"]["local_quantiles"] = _avg_list(lambda e: e["generative_model"]["row_log_scale"]["local_quantiles"])
    gm["z_core_quantiles"] = _avg_list(lambda e: e["generative_model"]["z_core_quantiles"])
    if "global_core_quantiles" in gm:
        gm["global_core_quantiles"] = _avg_list(lambda e: e["generative_model"]["global_core_quantiles"])
    gm["row0_scale_ratio"] = _avg_scalar(lambda e: e["generative_model"]["row0_scale_ratio"])
    gm["exact_zero_ratio"] = _avg_scalar(lambda e: e["generative_model"]["exact_zero_ratio"])
    gm["exact_zero_ratio_active"] = _avg_scalar(lambda e: e["generative_model"].get("exact_zero_ratio_active", 0.0))
    gm["zero_col_ratio"] = _avg_scalar(lambda e: e["generative_model"]["zero_col_ratio"])
    gm["zero_row_ratio"] = _avg_scalar(lambda e: e["generative_model"]["zero_row_ratio"])
    gm["zero_row_contiguous_ratio"] = _avg_scalar(lambda e: e["generative_model"].get("zero_row_contiguous_ratio", 0.0))

    sm_entries = [e["generative_model"]["spatial_model"] for e in entries if e["generative_model"].get("spatial_model")]
    if sm_entries:
        n_sm = len(sm_entries)

        def _sm_avg(key: str, default: float = 0.0) -> float:
            return round(sum(float(s.get(key, default)) for s in sm_entries) / n_sm, 6)

        pat_votes = Counter(str(s.get("outlier_pattern", "uniform")) for s in sm_entries)
        zloc_votes = Counter(str(s.get("zero_row_location", "none")) for s in sm_entries)
        p_entries = [s for s in sm_entries if s.get("periodic_col_stride") and s.get("periodic_col_offsets")]
        if p_entries and len(p_entries) * 2 >= n_sm:
            stride_vote = Counter(int(s["periodic_col_stride"]) for s in p_entries).most_common(1)[0][0]
            same_s = [s for s in p_entries if int(s["periodic_col_stride"]) == stride_vote]
            off_cnt = Counter(int(o) for s in same_s for o in s["periodic_col_offsets"])
            top_offs = [o for o, _ in off_cnt.most_common(4)]
            p_stride: Optional[int] = stride_vote
            p_mult = round(sum(float(s.get("periodic_col_mult", 1.0)) for s in same_s) / len(same_s), 3)
            p_corr = round(sum(float(s.get("periodic_col_corr", 0.0)) for s in same_s) / len(same_s), 4)
        else:
            p_stride, top_offs, p_mult, p_corr = None, [], 1.0, 0.0

        iso_q_len = len(sm_entries[0].get("isolated_spike_abs_over_rms_q", [0.0] * 5))
        iso_q_avg = [
            round(
                sum(float(s.get("isolated_spike_abs_over_rms_q", [0.0] * iso_q_len)[i]) for s in sm_entries) / n_sm,
                4,
            )
            for i in range(iso_q_len)
        ]
        gm["spatial_model"] = {
            "outlier_pattern": pat_votes.most_common(1)[0][0],
            "col_driven_pct": _sm_avg("col_driven_pct"),
            "row_driven_pct": _sm_avg("row_driven_pct"),
            "intersection_pct": _sm_avg("intersection_pct"),
            "isolated_point_pct": _sm_avg("isolated_point_pct"),
            "isolated_spike_rate": _sm_avg("isolated_spike_rate"),
            "isolated_spike_pos_prob": _sm_avg("isolated_spike_pos_prob", 0.5),
            "isolated_spike_abs_over_rms_q": iso_q_avg,
            "dc_col_ratio": _sm_avg("dc_col_ratio"),
            "dc_col_mean_strength": _sm_avg("dc_col_mean_strength"),
            "dc_col_pos_prob": _sm_avg("dc_col_pos_prob", 0.5),
            "periodic_col_stride": p_stride,
            "periodic_col_offsets": top_offs,
            "periodic_col_mult": p_mult,
            "periodic_col_corr": p_corr,
            "twin_col_corr": _sm_avg("twin_col_corr"),
            "zero_row_location": zloc_votes.most_common(1)[0][0],
        }

    for k in (
        "mean", "std", "rms", "absmax", "skewness", "excess_kurtosis", "exact_zero_ratio",
        "zero_col_ratio", "zero_row_ratio", "neg_ratio", "pos_neg_absmax_ratio",
        "outlier_6sigma_ratio", "outlier_10sigma_ratio",
    ):
        base["global"][k] = _avg_scalar(lambda e, key=k: e["global"][key])

    for k in (
        "chan_absmax_max_over_med", "chan_rms_max_over_med", "row_rms_max_over_med",
        "massive_row_5x_ratio", "row0_scale_ratio", "expert_rms_max_over_min",
    ):
        base["structure"][k] = _avg_scalar(lambda e, key=k: e["structure"][key])

    if "bf16_metrics" in base and all("bf16_metrics" in e for e in entries):
        for k in ("sqnr_db", "cos_sim", "rel_l2", "max_abs_err", "zero_flush_rate", "subnormal_rate", "overflow_rate", "already_bf16_exact_rate"):
            base["bf16_metrics"][k] = _avg_scalar(lambda e, key=k: e["bf16_metrics"][key])

    for ax_key in ("mxfp8_axis_neg1", "mxfp8_axis_neg2"):
        if ax_key in base and all(ax_key in e for e in entries):
            for k in ("sqnr_db", "cos_sim", "rel_l2", "zero_flush_rate", "subnormal_rate", "sat_rate", "clipped_rate"):
                base[ax_key][k] = _avg_scalar(lambda e, ak=ax_key, key=k: e[ak][key])
            base[ax_key]["crest_p50_p90_p99_max"] = _avg_list(lambda e, ak=ax_key: e[ak]["crest_p50_p90_p99_max"])
            base[ax_key]["intra_dr_bits_p50_p90_p99_max"] = _avg_list(
                lambda e, ak=ax_key: e[ak]["intra_dr_bits_p50_p90_p99_max"]
            )

    grid_entries = [e["fp8_grid_init"] for e in entries if e.get("fp8_grid_init", {}).get("enabled")]
    pooled_sqnr = float((base.get("mxfp8_axis_neg1") or {}).get("sqnr_db", 0.0))
    if grid_entries and len(grid_entries) * 2 >= len(entries) and pooled_sqnr >= 36.0:
        base["fp8_grid_init"] = {
            "enabled": True,
            "fp8_dtype": grid_entries[0].get("fp8_dtype", "float8_e4m3fn"),
            "no_clip_mantissa": sum(1 for g in grid_entries if g.get("no_clip_mantissa")) * 2 >= len(grid_entries),
            "grid_sqnr_db": round(sum(g["grid_sqnr_db"] for g in grid_entries) / len(grid_entries), 4),
            "moved_ratio": round(sum(g["moved_ratio"] for g in grid_entries) / len(grid_entries), 6),
            "moved_rms": round(sum(g["moved_rms"] for g in grid_entries) / len(grid_entries), 8),
        }
    else:
        base["fp8_grid_init"] = {
            "enabled": False,
            "grid_sqnr_db": 0.0,
            "moved_ratio": 1.0,
            "moved_rms": 0.0,
            "no_clip_mantissa": False,
        }

    moe_entries = [e["moe"] for e in entries if e.get("moe")]
    if moe_entries:
        pooled_lengths = [l for m in moe_entries for l in m["group_lengths"]]
        base["moe"] = {
            "num_groups": moe_entries[0]["num_groups"],
            "pooled_group_lengths_quantiles": [
                round(v, 2) for v in fast_quantiles(torch.tensor(pooled_lengths, dtype=torch.float32), Q_GRID_STRUCT)
            ],
            "mean_imbalance_max_over_mean": round(
                sum(m["imbalance_max_over_mean"] for m in moe_entries) / len(moe_entries), 4
            ),
            "mean_capacity_tail": round(sum(m["capacity_tail"] for m in moe_entries) / len(moe_entries), 2),
            "non_mult32_rate": round(sum(m["non_mult32_groups"] for m in moe_entries) / max(len(pooled_lengths), 1), 4),
            "non_mult64_rate": round(sum(m["non_mult64_groups"] for m in moe_entries) / max(len(pooled_lengths), 1), 4),
            "zero_len_rate": round(sum(m["zero_len_groups"] for m in moe_entries) / max(len(pooled_lengths), 1), 4),
            "sample_group_lengths": moe_entries[0]["group_lengths"],
        }

    exp_spans = [e["global"]["exp_span"] for e in entries if e["global"].get("exp_span")]
    if exp_spans:
        base["global"]["exp_span"] = [min(s[0] for s in exp_spans), max(s[1] for s in exp_spans)]
    base["global"]["absmax_max"] = round(max(e["global"]["absmax"] for e in entries), 8)

    base["aggregated_from_layers"] = sorted({e["identity"]["layer"] for e in entries})
    base["aggregated_from_ranks"] = sorted({e["identity"]["rank"] for e in entries})
    base["identity"]["layer"] = (
        base["aggregated_from_layers"][0] if len(base["aggregated_from_layers"]) == 1 else "all"
    )
    if len(base["aggregated_from_ranks"]) > 1:
        base["identity"]["rank"] = "all"
    base["distribution_tags"] = classify_distribution_tags(base)
    return base


def write_markdown_report(
    out_path: str,
    model_name: str,
    agg_profiles: Dict[str, Dict[str, Any]],
    detected_rules: Dict[str, int],
    per_layer_profiles: Optional[Dict[str, Dict[str, Any]]] = None,
) -> None:
    """Write a concise BF16 + MXFP8 numerical characterization Markdown summary."""
    lines = [
        f"# {model_name} BF16 / MXFP8 Operand Numerical Analysis Report",
        "",
        f"- Detected E8M0 scale rule votes: `{detected_rules}`",
        "",
        "## Summary by (Precision, Step, Module, Operand, Role) [Aggregated Across Layers]",
        "",
        "| Key | Shape | RMS | AbsMax | Kurt | Skew | ChanMax/Med | RowMax/Med | BF16 SQNR | MXFP8(-1/-2) | CrestP99(-1/-2) | Tags |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for key in sorted(agg_profiles.keys()):
        p = agg_profiles[key]
        g = p["global"]
        st = p["structure"]
        bf = p.get("bf16_metrics", {})
        m1 = p.get("mxfp8_axis_neg1", {})
        m2 = p.get("mxfp8_axis_neg2", {})
        c1 = m1.get("crest_p50_p90_p99_max", [0, 0, 0, 0])[2]
        c2 = m2.get("crest_p50_p90_p99_max", [0, 0, 0, 0])[2]
        tags = ", ".join(p.get("distribution_tags", []))
        lines.append(
            f"| `{key}` | `{p['canonical_shape']}` | {g['rms']:.3e} | {g['absmax']:.3e} | "
            f"{g['excess_kurtosis']:.1f} | {g['skewness']:.2f} | "
            f"{st['chan_absmax_max_over_med']:.1f} | {st['row_rms_max_over_med']:.1f} | "
            f"{bf.get('sqnr_db', 0.0):.1f} dB | {m1.get('sqnr_db', 0.0):.2f} / {m2.get('sqnr_db', 0.0):.2f} dB | "
            f"{c1:.2f} / {c2:.2f} | `{tags}` |"
        )

    if per_layer_profiles and len(per_layer_profiles) <= 48 and len(per_layer_profiles) > len(agg_profiles):
        lines += [
            "",
            "## Per-Layer Breakdown",
            "",
            "| Key | Policy | Shape | RMS | AbsMax | Kurt | Skew | ChanMax/Med | RowMax/Med | MXFP8(-1/-2) | CrestP99(-1/-2) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for key in sorted(per_layer_profiles.keys()):
            p = per_layer_profiles[key]
            ident = p.get("identity", {})
            g = p["global"]
            st = p["structure"]
            m1 = p.get("mxfp8_axis_neg1", {})
            m2 = p.get("mxfp8_axis_neg2", {})
            c1 = m1.get("crest_p50_p90_p99_max", [0, 0, 0, 0])[2]
            c2 = m2.get("crest_p50_p90_p99_max", [0, 0, 0, 0])[2]
            if "mx_enabled" in ident:
                policy = "MXFP8" if ident["mx_enabled"] else "BF16"
            else:
                policy = str(ident.get("precision", "-")).upper()
            lines.append(
                f"| `{key}` | `{policy}` | `{p['canonical_shape']}` | {g['rms']:.3e} | {g['absmax']:.3e} | "
                f"{g['excess_kurtosis']:.1f} | {g['skewness']:.2f} | "
                f"{st['chan_absmax_max_over_med']:.1f} | {st['row_rms_max_over_med']:.1f} | "
                f"{m1.get('sqnr_db', 0.0):.2f} / {m2.get('sqnr_db', 0.0):.2f} dB | {c1:.2f} / {c2:.2f} |"
            )

    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _process_shard(
    worker_id: int,
    adapter_cfg: Dict[str, Any],
    units: List[str],
    sim_scale_rule: str,
    device_str: str,
    multi_rank: bool,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, int]]:
    device_str = normalize_device(device_str)
    if device_str.startswith("cuda"):
        torch.cuda.set_device(device_str)
    adapter = detect_adapter(**adapter_cfg)

    local_per_layer: Dict[str, Dict[str, Any]] = {}
    local_votes: Dict[str, int] = defaultdict(int)
    t0 = time.time()

    for idx, unit in enumerate(units, 1):
        for item in adapter.iter_unit_tensors(unit, device=device_str):
            prof = analyze_single_tensor(
                item.tensor,
                identity=item.identity,
                sim_scale_rule=sim_scale_rule,
                fp8_dtype=item.fp8_dtype,
                group_ends=item.group_ends,
                moe_info=item.moe_info,
                raw_mxfp8_hw=item.raw_mxfp8_hw,
            )
            if item.raw_mxfp8_hw and item.raw_mxfp8_hw.get("detected_scale_rule", "unknown") != "unknown":
                local_votes[item.raw_mxfp8_hw["detected_scale_rule"]] += 1

            ident = item.identity
            rank_tag = f"|rank_{ident['rank']}" if multi_rank else ""
            layer_key = (
                f"{ident['precision']}|step_{ident['step']:04d}|layer_{ident['layer']:02d}{rank_tag}"
                f"|{ident['module']}|{ident['operand']}|{ident['consumer_role']}"
            )
            local_per_layer[layer_key] = prof
            del item

        if device_str.startswith("cuda") and idx % 5 == 0:
            torch.cuda.empty_cache()

        if idx % 10 == 0 or idx == len(units):
            print(f"[worker {worker_id} @ {device_str}] {idx}/{len(units)} units ({time.time() - t0:.1f}s)", flush=True)

    return local_per_layer, dict(local_votes)


def compute_module_coupling_from_profiles(
    per_layer_profiles: Dict[str, Dict[str, Any]],
    entry_snapshot: Optional[str] = None,
    device: str = "cpu",
) -> Dict[str, Dict[str, float]]:
    """Measure cross-operand subspace alignment gains ``(gamma_fwd, gamma_dgrad)`` per module from source dumps.

    Returns both per-layer keys ``prec|step_XXXX|layer_XX|module`` and layer-averaged ``prec|step_XXXX|layer_all|module``.
    """
    from .adapters import load_dsv41_reader
    from .matmul_sim import compute_spectral_gain
    from .validator import _align_weight_to_in_out, _load_real_tensor_for_profile

    device = normalize_device(device)
    groups: Dict[Tuple[str, int, int, int, str], Dict[str, List[Tuple[str, Dict[str, Any]]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for k, prof in sorted(per_layer_profiles.items()):
        ident = prof.get("identity") or {}
        op = str(ident.get("operand", ""))
        if op in ("activation", "weights", "activation_grad"):
            sig = (
                str(ident.get("precision", "")),
                int(ident.get("step", 0)),
                int(ident.get("layer", 0)),
                int(ident.get("rank", 0)),
                str(ident.get("module", "")),
            )
            groups[sig][op].append((k, prof))

    # Keep only complete (X, W, dY) module groups (at most 1 rank per layer/module to stay fast)
    complete: List[Tuple[Tuple[str, int, int, int, str], Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
    seen_layer_mod: set[Tuple[str, int, int, str]] = set()

    def _pick(cands: List[Tuple[str, Dict[str, Any]]], pref: Tuple[str, ...]) -> Optional[Dict[str, Any]]:
        for r in pref:
            for _, p in cands:
                if str((p.get("identity") or {}).get("consumer_role", "")) == r:
                    return p
        return cands[0][1] if cands else None

    for sig, buckets in sorted(groups.items()):
        lm_key = (sig[0], sig[1], sig[2], sig[4])
        if lm_key in seen_layer_mod:
            continue
        px = _pick(buckets["activation"], ("forward", "wgrad"))
        pw = _pick(buckets["weights"], ("forward", "dgrad"))
        pdy = _pick(buckets["activation_grad"], ("dgrad_and_wgrad", "dgrad", "wgrad"))
        if px and pw and pdy:
            seen_layer_mod.add(lm_key)
            complete.append((sig, px, pw, pdy))

    if not complete:
        return {}

    needs_dsv41 = any(
        (px.get("identity") or {}).get("source_format", "dsv41") == "dsv41"
        and not str((px.get("identity") or {}).get("source_file", "")).endswith(".npy")
        and Path(str((px.get("identity") or {}).get("source_file", ""))).name != "index.json"
        for _, px, _, _ in complete
    )
    read_operands = restore = None
    if needs_dsv41:
        snap = entry_snapshot
        if not snap:
            for _, px, _, _ in complete:
                src = str((px.get("identity") or {}).get("source_file", ""))
                for parent in Path(src).parents:
                    cand = parent / "entry_snapshot"
                    if cand.is_dir():
                        snap = str(cand)
                        break
                if snap:
                    break
        if snap and os.path.isdir(snap):
            read_operands, restore = load_dsv41_reader(snap)
        else:
            return {}

    kimi_cache: Dict[str, Dict[Tuple[int, str, str, str], Tuple[torch.Tensor, Optional[List[int]]]]] = {}
    coupling: Dict[str, Dict[str, float]] = {}
    agg_lists: Dict[str, List[Tuple[float, float]]] = defaultdict(list)

    for sig, px, pw, pdy in complete:
        try:
            X_r, ends_x = _load_real_tensor_for_profile(px, device, read_operands, restore, kimi_cache)
            W_raw, _ = _load_real_tensor_for_profile(pw, device, read_operands, restore, kimi_cache)
            dY_r, ends_dy = _load_real_tensor_for_profile(pdy, device, read_operands, restore, kimi_cache)
            if X_r.ndim != 2 or dY_r.ndim != 2 or X_r.shape[0] != dY_r.shape[0]:
                continue
            W_r = _align_weight_to_in_out(W_raw, int(X_r.shape[1]), int(dY_r.shape[1]))
            if W_r is None:
                continue
            ge = ends_x if ends_x is not None else ends_dy
            sg = compute_spectral_gain(X_r, W_r, dY_r, group_ends=ge, weight_layout="in_out")
            per_k = f"{sig[0]}|step_{sig[1]:04d}|layer_{sig[2]:02d}|{sig[4]}"
            agg_k = f"{sig[0]}|step_{sig[1]:04d}|layer_all|{sig[4]}"
            coupling[per_k] = {"gamma_fwd": sg["fwd"], "gamma_dgrad": sg["dgrad"]}
            agg_lists[agg_k].append((sg["fwd"], sg["dgrad"]))
            del X_r, W_raw, W_r, dY_r
        except Exception:
            continue

    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    for agg_k, vals in agg_lists.items():
        coupling[agg_k] = {
            "gamma_fwd": round(sum(v[0] for v in vals) / len(vals), 4),
            "gamma_dgrad": round(sum(v[1] for v in vals) / len(vals), 4),
        }
    return coupling


def backfill_module_coupling(
    profiles_path: str,
    entry_snapshot: Optional[str] = None,
    device: str = "cpu",
) -> Dict[str, Dict[str, float]]:
    """Measure and write ``module_coupling`` (``gamma_fwd``, ``gamma_dgrad``) into an existing ``profiles.json`` in place."""
    with open(profiles_path, "r", encoding="utf-8") as f:
        db = json.load(f)
    per_layer = db.get("per_layer_profiles") or {}
    coupling = compute_module_coupling_from_profiles(per_layer, entry_snapshot=entry_snapshot, device=device)
    db["module_coupling"] = coupling
    with open(profiles_path, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2)
    return coupling


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description="Unified LLM BF16/MXFP8 operand analyzer (DeepSeek V4.1, Qwen ctlab manifest.json, Kimi-K3 GMM, generic dirs)."
    )
    ap.add_argument("--root", default=None, help="Dump directory or manifest.json path")
    ap.add_argument(
        "--backfill-coupling",
        default=None,
        help="Fast path: measure & write cross-operand module_coupling (gamma_fwd/gamma_dgrad) into an existing profiles.json",
    )
    ap.add_argument(
        "--format",
        default="auto",
        choices=["auto", "dsv41", "ctlab_manifest", "kimi_gmm", "generic"],
        help="Input dump format (default: auto-detect)",
    )
    ap.add_argument("--model-name", default=None, help="Optional explicit model label recorded in profiles.json")
    ap.add_argument("--entry-snapshot", default=None, help="[dsv41] Path to entry_snapshot dir")
    ap.add_argument("--out-dir", default="./output", help="Output directory for profiles.json and analysis_report.md")
    ap.add_argument(
        "--precisions",
        nargs="+",
        default=None,
        help="Optional precision filter (default: all discovered, or bf16+mxfp8 for dsv41)",
    )
    ap.add_argument(
        "--steps",
        nargs="+",
        default=None,
        help="Optional step filter (default: all discovered steps, or step_0001/0015/0030 for dsv41)",
    )
    ap.add_argument(
        "--ranks",
        nargs="+",
        default=None,
        help="Optional rank filter (default: all discovered ranks, or rank_0 for dsv41)",
    )
    ap.add_argument("--layers", nargs="*", default=None, help="Optional layer subset, e.g. layer_00 layer_01")
    ap.add_argument("--no-extra-linear", action="store_true", help="[ctlab] Only analyze A/W/dY (skip Y/dA/dW/bias)")
    ap.add_argument("--no-attention", action="store_true", help="[ctlab] Skip 4D self_attn tensors")
    ap.add_argument("--no-module-coupling", action="store_true", help="Skip measuring cross-operand gamma_fwd/gamma_dgrad")
    ap.add_argument(
        "--scale-rule",
        default="auto",
        choices=["auto", "ocp_floor", "ceil"],
        help="MXFP8 simulation E8M0 rule ('auto' detects from raw MXFP8 bytes or defaults to ocp_floor)",
    )
    ap.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:<idx>")
    ap.add_argument("--num-gpus", type=int, default=1, help="Number of CUDA GPUs for parallel sharding")
    args = ap.parse_args(argv)

    if args.backfill_coupling:
        t0 = time.time()
        cpl = backfill_module_coupling(args.backfill_coupling, entry_snapshot=args.entry_snapshot, device=args.device)
        print(f"[analyze] Backfilled {len(cpl)} module_coupling entries into {args.backfill_coupling} in {time.time() - t0:.1f}s")
        for ck, cv in sorted(cpl.items()):
            if "|layer_all|" in ck:
                print(f"  {ck:60s} γ_fwd={cv['gamma_fwd']:.2f}x  γ_dgrad={cv['gamma_dgrad']:.2f}x")
        return

    if not args.root:
        ap.error("--root is required unless --backfill-coupling is specified.")

    os.makedirs(args.out_dir, exist_ok=True)
    adapter_cfg = {
        "root": args.root,
        "fmt": args.format,
        "entry_snapshot": args.entry_snapshot,
        "precisions": args.precisions,
        "steps": args.steps,
        "ranks": args.ranks,
        "layers": args.layers,
        "include_extra_linear": not args.no_extra_linear,
        "include_attention": not args.no_attention,
        "model_name": args.model_name,
    }
    adapter = detect_adapter(**adapter_cfg)
    model_name = args.model_name or adapter.model_name()
    units = adapter.discover_units()
    print(f"[analyze] Format={adapter.format_name} | Model={model_name} | Found {len(units)} units under {args.root}")
    if not units:
        sys.exit(1)

    detected_votes: Dict[str, int] = defaultdict(int)
    sim_scale_rule = args.scale_rule
    if sim_scale_rule == "auto":
        if isinstance(adapter, DeepSeekV41Adapter):
            sim_scale_rule, probe_votes = adapter.probe_scale_rule(units)
            for k, v in probe_votes.items():
                detected_votes[k] += v
            print(f"[analyze] Auto-detected Ascend E8M0 scale_rule = '{sim_scale_rule}' (votes={dict(detected_votes)})")
        else:
            sim_scale_rule = "ocp_floor"

    t0 = time.time()
    multi_rank = isinstance(adapter, DeepSeekV41Adapter) and len(adapter.ranks) > 1
    per_layer_profiles: Dict[str, Dict[str, Any]] = {}

    device_str = normalize_device(args.device)
    use_multi_gpu = device_str.startswith("cuda") and args.num_gpus > 1 and torch.cuda.is_available() and len(units) > 1
    if use_multi_gpu:
        n_gpu = min(args.num_gpus, torch.cuda.device_count(), len(units))
        print(f"[analyze] Launching {n_gpu} GPU workers (cuda:0..cuda:{n_gpu - 1})")
        if all(os.path.isfile(u) for u in units):
            units_sorted = sorted(units, key=lambda p: os.path.getsize(p), reverse=True)
        else:
            units_sorted = units
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_gpu, mp_context=ctx) as ex:
            futs = [
                ex.submit(_process_shard, wid, adapter_cfg, units_sorted[wid::n_gpu], sim_scale_rule, f"cuda:{wid}", multi_rank)
                for wid in range(n_gpu)
            ]
            for fut in futs:
                loc_prof, loc_votes = fut.result()
                per_layer_profiles.update(loc_prof)
                for k, v in loc_votes.items():
                    detected_votes[k] += v
    else:
        loc_prof, loc_votes = _process_shard(0, adapter_cfg, units, sim_scale_rule, device_str, multi_rank)
        per_layer_profiles.update(loc_prof)
        for k, v in loc_votes.items():
            detected_votes[k] += v

    agg_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    layer_rank_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for prof in per_layer_profiles.values():
        ident = prof["identity"]
        agg_key = (
            f"{ident['precision']}|step_{ident['step']:04d}|layer_all"
            f"|{ident['module']}|{ident['operand']}|{ident['consumer_role']}"
        )
        lr_key = (
            f"{ident['precision']}|step_{ident['step']:04d}|layer_{ident['layer']:02d}|rank_all"
            f"|{ident['module']}|{ident['operand']}|{ident['consumer_role']}"
        )
        agg_buckets[agg_key].append(prof)
        layer_rank_buckets[lr_key].append(prof)

    agg_profiles = {k: aggregate_profiles(v) for k, v in agg_buckets.items()}
    layer_rank_all_profiles = {k: aggregate_profiles(v) for k, v in layer_rank_buckets.items()}
    module_coupling = (
        {}
        if args.no_module_coupling
        else compute_module_coupling_from_profiles(per_layer_profiles, entry_snapshot=args.entry_snapshot, device=device_str)
    )
    payload = {
        "schema": "llm_operand_profiles_v3",
        "model_name": model_name,
        "source_format": adapter.format_name,
        "detected_scale_rule": sim_scale_rule,
        "detected_scale_rule_votes": dict(detected_votes),
        "module_coupling": module_coupling,
        "aggregated_profiles": agg_profiles,
        "layer_rank_all_profiles": layer_rank_all_profiles,
        "per_layer_profiles": per_layer_profiles,
    }
    prof_path = os.path.join(args.out_dir, "profiles.json")
    with open(prof_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    rep_path = os.path.join(args.out_dir, "analysis_report.md")
    write_markdown_report(rep_path, model_name, agg_profiles, dict(detected_votes), per_layer_profiles)
    print(
        f"[analyze] Done in {time.time() - t0:.1f}s! Wrote:\n"
        f"  - {prof_path} ({len(per_layer_profiles)} per-layer, "
        f"{len(layer_rank_all_profiles)} layer_XX|rank_all, {len(agg_profiles)} layer_all, {len(module_coupling)} coupling)\n"
        f"  - {rep_path}"
    )


if __name__ == "__main__":
    main()
