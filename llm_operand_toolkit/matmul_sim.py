"""Three-MatMul (Fwd / dgrad / wgrad) execution, BF16/MXFP8 precision simulation, and fast 2D spatial diagnostics.

Supports both:
  - Dense 2D linear layers: ``X [M, C_in]``, ``W [C_in, C_out]`` (or ``[C_out, C_in]``), ``dY [M, C_out]``
  - MoE 3D grouped layers:  ``X [M, C_in]``, ``W [E, C_in, C_out]``, ``dY [M, C_out]``, ``group_ends [E]``

Contraction-axis quantization mapping (matching Ascend MXFP8 dual-axis & grouped-quant runtime):
  - ``fwd``   (``Y  = X @ W``):     ``X`` along ``axis=-1`` (``C_in``), ``W`` along ``axis=-2`` (``C_in``)
  - ``dgrad`` (``dX = dY @ W^T``):  ``dY`` along ``axis=-1`` (``C_out``), ``W`` along ``axis=-1`` (``C_out``)
  - ``wgrad`` (``dW = X^T @ dY``):  ``X`` along ``axis=-2`` (``M``, grouped if MoE), ``dY`` along ``axis=-2`` (``M``, grouped if MoE)
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

from .metrics import pack_ascend_mxfp8, safe_bias_variance_metrics, safe_rms, safe_sqnr_metrics


def classify_2d_outlier_pattern(
    col_driven_pct: float,
    row_driven_pct: float,
    isolated_point_pct: float,
    chan_max_over_med: float,
    row_max_over_med: float,
    crest_p99_max: float = 0.0,
) -> str:
    """Classify a tensor into the unified 5-type taxonomy: ``col``, ``row``, ``dual``, ``isolated``, or ``uniform``."""
    col_strong = col_driven_pct >= 30.0 or chan_max_over_med >= 5.0
    row_strong = row_driven_pct >= 30.0 or row_max_over_med >= 5.0
    if col_strong and row_strong:
        return "dual"
    if col_strong:
        return "col"
    if row_strong:
        return "row"
    if isolated_point_pct >= 50.0 and crest_p99_max >= 4.2:
        return "isolated"
    return "uniform"


def quick_spatial_metrics(
    tensor: torch.Tensor,
    group_ends: Optional[Sequence[int]] = None,
    outlier_quantile: float = 0.999,
) -> Dict[str, Any]:
    """Fast GPU/CPU 2D spatial diagnostics matching ``spatial_analyzer.py`` Top-0.1% attribution."""
    xf = tensor.detach().float()
    if xf.ndim == 1:
        xf = xf.unsqueeze(0)
    elif xf.ndim >= 3:
        xf = xf.reshape(-1, xf.shape[-1])

    m, c = int(xf.shape[0]), int(xf.shape[1])
    if m == 0 or c == 0:
        return {
            "chan_max_over_med": 1.0,
            "row_max_over_med": 1.0,
            "row0_ratio": 1.0,
            "zero_row_pct": 0.0,
            "col_driven_pct": 0.0,
            "row_driven_pct": 0.0,
            "intersection_pct": 0.0,
            "isolated_point_pct": 0.0,
            "outlier_pattern": "uniform",
        }

    if group_ends:
        last_end = max(0, min(m, int(group_ends[-1])))
        if 0 < last_end < m:
            xf = xf[:last_end]
            m = last_end

    finite = torch.isfinite(xf)
    if not bool(finite.all()):
        xf = torch.where(finite, xf, torch.zeros_like(xf))

    abs_x = xf.abs()
    row_rms = safe_rms(xf, dim=1)
    row_absmax = abs_x.amax(dim=1)
    is_zero_row = row_absmax == 0
    zero_row_pct = float(is_zero_row.float().mean().item()) * 100.0

    active_rows = ~is_zero_row
    n_active = int(active_rows.sum().item())
    x_act = xf[active_rows] if 0 < n_active < m else xf
    abs_act = x_act.abs()

    col_rms = safe_rms(x_act, dim=0)
    col_absmax = abs_act.amax(dim=0)
    col_absmax_med = float(col_absmax.median().item()) + 1e-12
    chan_max_over_med = float(col_absmax.max().item()) / col_absmax_med

    act_row_rms = row_rms[active_rows] if n_active > 0 else row_rms
    row_rms_med = float(act_row_rms.median().item()) + 1e-12
    row_max_over_med = float(act_row_rms.max().item()) / row_rms_med if act_row_rms.numel() > 0 else 1.0
    row0_ratio = float(row_rms[0].item()) / row_rms_med if m > 0 else 1.0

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

    if n_out == 0:
        col_driven = row_driven = inter_pct = iso_pct = 0.0
    else:
        k_hot_c = max(1, int(math.ceil(c * 0.01)))
        k_hot_r = max(1, int(math.ceil(max(n_active, 1) * 0.01)))
        hot_c_idx = torch.topk(col_rms, k=min(k_hot_c, c)).indices
        hot_r_idx = torch.topk(row_rms, k=min(k_hot_r, m)).indices

        hot_c_mask = torch.zeros(c, dtype=torch.bool, device=xf.device)
        hot_c_mask[hot_c_idx] = True
        hot_r_mask = torch.zeros(m, dtype=torch.bool, device=xf.device)
        hot_r_mask[hot_r_idx] = True

        in_c = out_mask & hot_c_mask.unsqueeze(0)
        in_r = out_mask & hot_r_mask.unsqueeze(1)
        inter_cnt = int((in_c & in_r).sum().item())
        col_only = int((in_c & ~in_r).sum().item())
        row_only = int((in_r & ~in_c).sum().item())
        iso_cnt = max(0, n_out - inter_cnt - col_only - row_only)
        denom = float(max(n_out, 1))
        col_driven = (inter_cnt + col_only) / denom * 100.0
        row_driven = (inter_cnt + row_only) / denom * 100.0
        inter_pct = inter_cnt / denom * 100.0
        iso_pct = iso_cnt / denom * 100.0

    # Quick max block-32 CrestP99 proxy along axis=-1 to distinguish isolated spikes from uniform
    crest_proxy = 0.0
    n_blk_c = c // 32
    if n_blk_c > 0 and x_act.shape[0] > 0:
        blks = x_act[:, : n_blk_c * 32].reshape(-1, 32)
        bmax = blks.abs().amax(dim=-1)
        brms = blks.pow(2).mean(dim=-1).sqrt()
        valid_b = brms > 1e-12
        if bool(valid_b.any()):
            cr = bmax[valid_b] / brms[valid_b]
            if cr.numel() > 500_000:
                cr = cr[:: max(1, cr.numel() // 500_000)]
            crest_proxy = float(torch.quantile(cr, 0.99).item())

    pattern = classify_2d_outlier_pattern(
        col_driven_pct=col_driven,
        row_driven_pct=row_driven,
        isolated_point_pct=iso_pct,
        chan_max_over_med=chan_max_over_med,
        row_max_over_med=row_max_over_med,
        crest_p99_max=crest_proxy,
    )
    return {
        "chan_max_over_med": round(chan_max_over_med, 3),
        "row_max_over_med": round(row_max_over_med, 3),
        "row0_ratio": round(row0_ratio, 3),
        "zero_row_pct": round(zero_row_pct, 3),
        "col_driven_pct": round(col_driven, 2),
        "row_driven_pct": round(row_driven, 2),
        "intersection_pct": round(inter_pct, 2),
        "isolated_point_pct": round(iso_pct, 2),
        "outlier_pattern": pattern,
    }


def _to_in_out_weight(W: torch.Tensor, weight_layout: str) -> torch.Tensor:
    if weight_layout == "in_out":
        return W
    if weight_layout == "out_in":
        return W.transpose(-2, -1).contiguous()
    raise ValueError(f"Unknown weight_layout '{weight_layout}'; expected 'in_out' or 'out_in'.")


def _exec_three_matmul_float(
    X_fwd: torch.Tensor,
    W_fwd: torch.Tensor,
    dY_dgrad: torch.Tensor,
    W_dgrad: torch.Tensor,
    X_wgrad: torch.Tensor,
    dY_wgrad: torch.Tensor,
    group_ends: Optional[Sequence[int]] = None,
    accum_dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute Fwd, dgrad, and wgrad matmuls (dense 2D or MoE 3D grouped) in ``accum_dtype``."""
    M, C_in = int(X_fwd.shape[0]), int(X_fwd.shape[1])
    C_out = int(dY_dgrad.shape[1])
    device = X_fwd.device

    if W_fwd.ndim == 2:
        Y = torch.matmul(X_fwd.to(accum_dtype), W_fwd.to(accum_dtype))
        dX = torch.matmul(dY_dgrad.to(accum_dtype), W_dgrad.to(accum_dtype).transpose(0, 1))
        dW = torch.matmul(X_wgrad.to(accum_dtype).transpose(0, 1), dY_wgrad.to(accum_dtype))
        return Y, dX, dW

    if W_fwd.ndim != 3:
        raise ValueError(f"Expected 2D or 3D weight tensor, got shape {tuple(W_fwd.shape)}")
    E = int(W_fwd.shape[0])
    if group_ends is None:
        # Even fallback split across experts if group_ends omitted
        step = max(M // E, 1)
        ends = [min(M, (i + 1) * step) for i in range(E - 1)] + [M]
    else:
        ends = [max(0, min(M, int(e))) for e in group_ends]
        if len(ends) != E:
            raise ValueError(f"group_ends length {len(ends)} must match W.shape[0]={E}")

    Y = torch.zeros((M, C_out), dtype=accum_dtype, device=device)
    dX = torch.zeros((M, C_in), dtype=accum_dtype, device=device)
    dW = torch.zeros((E, C_in, C_out), dtype=accum_dtype, device=device)

    start = 0
    for e, end in enumerate(ends):
        if end > start:
            Y[start:end] = torch.matmul(X_fwd[start:end].to(accum_dtype), W_fwd[e].to(accum_dtype))
            dX[start:end] = torch.matmul(dY_dgrad[start:end].to(accum_dtype), W_dgrad[e].to(accum_dtype).transpose(0, 1))
            dW[e] = torch.matmul(X_wgrad[start:end].to(accum_dtype).transpose(0, 1), dY_wgrad[start:end].to(accum_dtype))
        start = end
    return Y, dX, dW


@torch.no_grad()
def compute_spectral_gain(
    X: torch.Tensor,
    W: torch.Tensor,
    dY: torch.Tensor,
    group_ends: Optional[Sequence[int]] = None,
    weight_layout: str = "in_out",
) -> Dict[str, float]:
    """Compute dimensionless subspace alignment gain ``gamma`` for Fwd and dgrad.

    For independent isotropic ``(X, W)``, ``gamma = ||X W||_F / (||X||_F ||W||_F / sqrt(C_in)) ~ 1.0``.
    Real trained layers where ``W`` aligns with ``X``'s dominant low-rank singular subspace exhibit ``gamma > 1.0``
    (e.g. ``1.6-2.0`` -> ``+4 to +6 dB`` output signal energy boost over isotropic quantization noise).
    """
    W_io = _to_in_out_weight(W, weight_layout).float()
    Xf = X.float()
    dYf = dY.float()
    C_in = max(int(Xf.shape[1]), 1)
    C_out = max(int(dYf.shape[1]), 1)

    if W_io.ndim == 2:
        Y = torch.matmul(Xf, W_io)
        dX = torch.matmul(dYf, W_io.transpose(0, 1))
        x_n = float(torch.linalg.vector_norm(Xf).item())
        w_n = float(torch.linalg.vector_norm(W_io).item())
        dy_n = float(torch.linalg.vector_norm(dYf).item())
        y_n = float(torch.linalg.vector_norm(Y).item())
        dx_n = float(torch.linalg.vector_norm(dX).item())
        g_fwd = y_n / max(x_n * w_n / math.sqrt(C_in), 1e-30)
        g_dg = dx_n / max(dy_n * w_n / math.sqrt(C_out), 1e-30)
        return {"fwd": round(g_fwd, 4), "dgrad": round(g_dg, 4)}

    E = int(W_io.shape[0])
    M = int(Xf.shape[0])
    if group_ends is None:
        step = max(M // E, 1)
        ends = [min(M, (i + 1) * step) for i in range(E - 1)] + [M]
    else:
        ends = [max(0, min(M, int(e))) for e in group_ends]

    y_pow = dx_pow = iso_fwd_pow = iso_dg_pow = 0.0
    start = 0
    for e, end in enumerate(ends):
        if end > start:
            xe = Xf[start:end]
            dye = dYf[start:end]
            we = W_io[e]
            ye = torch.matmul(xe, we)
            dxe = torch.matmul(dye, we.transpose(0, 1))
            w_p = float(we.pow(2).sum().item())
            y_pow += float(ye.pow(2).sum().item())
            dx_pow += float(dxe.pow(2).sum().item())
            iso_fwd_pow += float(xe.pow(2).sum().item()) * w_p / C_in
            iso_dg_pow += float(dye.pow(2).sum().item()) * w_p / C_out
        start = end
    g_fwd = math.sqrt(y_pow / max(iso_fwd_pow, 1e-30))
    g_dg = math.sqrt(dx_pow / max(iso_dg_pow, 1e-30))
    return {"fwd": round(g_fwd, 4), "dgrad": round(g_dg, 4)}


def make_hadamard_matrix(
    size: int = 32,
    device: str | torch.device = "cpu",
    seed: Optional[int] = 42,
) -> torch.Tensor:
    """Return an orthonormal Sylvester Hadamard matrix ``Q`` of shape ``[size, size]`` (``Q @ Q.T = Q.T @ Q = I``).

    When ``seed`` is set, applies a balanced Rademacher sign flip ``Q = diag(s) @ H`` (equal +1/-1 counts)
    so both single spikes (Crest -> 1.0) and DC-biased blocks flatten cleanly without slot-0 pile-up.
    """
    if size < 1 or (size & (size - 1)) != 0:
        raise ValueError(f"Hadamard size must be a positive power of 2, got {size}")
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    while h.shape[0] < size:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / math.sqrt(float(size))
    if seed is not None and size >= 2:
        g = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)
        half = size // 2
        base = torch.cat([torch.ones(half, dtype=torch.float32), -torch.ones(half, dtype=torch.float32)])
        perm = torch.randperm(size, generator=g)
        signs = base[perm].to(device=device)
        h = signs.unsqueeze(1) * h
    return h


def block_hadamard_transform(
    x: torch.Tensor,
    axis: int,
    q_mat: torch.Tensor,
    group_ends: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Apply orthonormal block transform ``v -> v @ q_mat`` along ``axis`` (per-expert if ``group_ends`` is given).

    Tail elements shorter than ``q_mat.shape[0]`` are left untouched (identity), preserving exact ``(A Q)(Q^T B) = A B``.
    """
    xf = x.float()
    bsize = int(q_mat.shape[0])
    ax = axis % xf.ndim
    q = q_mat.to(device=xf.device, dtype=torch.float32)

    if group_ends is not None:
        if xf.ndim != 2 or ax != 0:
            raise ValueError("Grouped block_hadamard_transform requires 2D tensor with axis=0")
        out = xf.clone()
        start = 0
        for end in group_ends:
            end_i = max(start, min(int(end), int(xf.shape[0])))
            length = end_i - start
            n_full = length // bsize
            if n_full > 0:
                seg = xf[start : start + n_full * bsize]  # [n_full * B, C]
                seg_t = seg.reshape(n_full, bsize, xf.shape[1]).transpose(1, 2)  # [n_full, C, B]
                rot = torch.matmul(seg_t, q).transpose(1, 2).reshape(n_full * bsize, xf.shape[1])
                out[start : start + n_full * bsize] = rot
            start = end_i
        return out

    moved = xf.movedim(ax, -1).contiguous()
    dim_len = int(moved.shape[-1])
    n_full = dim_len // bsize
    if n_full == 0:
        return xf
    out_m = moved.clone()
    head = moved[..., : n_full * bsize].reshape(*moved.shape[:-1], n_full, bsize)
    out_m[..., : n_full * bsize] = torch.matmul(head, q).reshape(*moved.shape[:-1], n_full * bsize)
    return out_m.movedim(-1, ax).contiguous()


@torch.no_grad()
def simulate_three_matmul(
    X: torch.Tensor,
    W: torch.Tensor,
    dY: torch.Tensor,
    group_ends: Optional[Sequence[int]] = None,
    weight_layout: str = "in_out",
    quant_mode: str = "fp32",
    fp8_dtype: str = "float8_e4m3fn",
    grad_fp8_dtype: Optional[str] = None,
    scale_rule: str = "ocp_floor",
    block_size: int = 32,
    rounding_mode: str = "rne",
    bwd_rounding_mode: Optional[str] = None,
    hadamard_block_size: Optional[int] = None,
    hadamard_seed: int = 42,
    sr_seed: int = 0,
) -> Dict[str, torch.Tensor]:
    """Run Fwd (``Y``), dgrad (``dX``), and wgrad (``dW``) in ``fp32``, ``fp64``, ``bf16``, or simulated ``mxfp8``.

    Supports mixed FP8 formats (``fp8_dtype`` for activations/weights, ``grad_fp8_dtype`` for ``dY``),
    separate backward rounding (``bwd_rounding_mode="sr"``), and exact orthogonal block Hadamard rotation
    along each matmul's contraction axis (``hadamard_block_size=32``).

    Returns ``{"Y": ..., "dX": ..., "dW": ...}`` where ``dW`` matches ``W``'s layout (``in_out`` or ``out_in``).
    """
    W_io = _to_in_out_weight(W, weight_layout)
    is_moe = W_io.ndim == 3
    ge_list = [int(e) for e in group_ends] if (is_moe and group_ends is not None) else None
    mode = quant_mode.lower()
    eff_grad_fp8 = grad_fp8_dtype or fp8_dtype
    eff_bwd_round = bwd_rounding_mode or rounding_mode

    if hadamard_block_size is not None and int(hadamard_block_size) > 1:
        q_had = make_hadamard_matrix(int(hadamard_block_size), device=X.device, seed=hadamard_seed)
        X_fwd_in = block_hadamard_transform(X, axis=-1, q_mat=q_had)
        W_fwd_in = block_hadamard_transform(W_io, axis=-2, q_mat=q_had)
        dY_dg_in = block_hadamard_transform(dY, axis=-1, q_mat=q_had)
        W_dg_in = block_hadamard_transform(W_io, axis=-1, q_mat=q_had)
        X_wg_in = block_hadamard_transform(X, axis=-2, q_mat=q_had, group_ends=ge_list)
        dY_wg_in = block_hadamard_transform(dY, axis=-2, q_mat=q_had, group_ends=ge_list)
    else:
        X_fwd_in, W_fwd_in = X, W_io
        dY_dg_in, W_dg_in = dY, W_io
        X_wg_in, dY_wg_in = X, dY

    if mode in ("fp32", "float32"):
        Y, dX, dW_io = _exec_three_matmul_float(
            X_fwd_in, W_fwd_in, dY_dg_in, W_dg_in, X_wg_in, dY_wg_in, group_ends=ge_list, accum_dtype=torch.float32
        )
    elif mode in ("fp64", "float64"):
        Y, dX, dW_io = _exec_three_matmul_float(
            X_fwd_in, W_fwd_in, dY_dg_in, W_dg_in, X_wg_in, dY_wg_in, group_ends=ge_list, accum_dtype=torch.float64
        )
    elif mode in ("bf16", "bfloat16"):
        Y, dX, dW_io = _exec_three_matmul_float(
            X_fwd_in.to(torch.bfloat16).float(),
            W_fwd_in.to(torch.bfloat16).float(),
            dY_dg_in.to(torch.bfloat16).float(),
            W_dg_in.to(torch.bfloat16).float(),
            X_wg_in.to(torch.bfloat16).float(),
            dY_wg_in.to(torch.bfloat16).float(),
            group_ends=ge_list,
            accum_dtype=torch.float32,
        )
    elif mode in ("fp16", "float16"):
        Y, dX, dW_io = _exec_three_matmul_float(
            X_fwd_in.to(torch.float16).float(),
            W_fwd_in.to(torch.float16).float(),
            dY_dg_in.to(torch.float16).float(),
            W_dg_in.to(torch.float16).float(),
            X_wg_in.to(torch.float16).float(),
            dY_wg_in.to(torch.float16).float(),
            group_ends=ge_list,
            accum_dtype=torch.float32,
        )
    elif mode == "mxfp8":
        # Contraction-axis Ascend MXFP8 quantization for all 6 operands
        X_fwd_q = pack_ascend_mxfp8(
            X_fwd_in, axis=-1, fp8_dtype_name=fp8_dtype, block_size=block_size, scale_rule=scale_rule, rounding_mode=rounding_mode, sr_seed=sr_seed + 1
        )["dequantized"]
        W_fwd_q = pack_ascend_mxfp8(
            W_fwd_in, axis=-2, fp8_dtype_name=fp8_dtype, block_size=block_size, scale_rule=scale_rule, rounding_mode=rounding_mode, sr_seed=sr_seed + 2
        )["dequantized"]

        dY_dg_q = pack_ascend_mxfp8(
            dY_dg_in, axis=-1, fp8_dtype_name=eff_grad_fp8, block_size=block_size, scale_rule=scale_rule, rounding_mode=eff_bwd_round, sr_seed=sr_seed + 3
        )["dequantized"]
        W_dg_q = pack_ascend_mxfp8(
            W_dg_in, axis=-1, fp8_dtype_name=fp8_dtype, block_size=block_size, scale_rule=scale_rule, rounding_mode=eff_bwd_round, sr_seed=sr_seed + 4
        )["dequantized"]

        X_wg_q = pack_ascend_mxfp8(
            X_wg_in, axis=-2, fp8_dtype_name=fp8_dtype, block_size=block_size, scale_rule=scale_rule, group_ends=ge_list, rounding_mode=eff_bwd_round, sr_seed=sr_seed + 5
        )["dequantized"]
        dY_wg_q = pack_ascend_mxfp8(
            dY_wg_in, axis=-2, fp8_dtype_name=eff_grad_fp8, block_size=block_size, scale_rule=scale_rule, group_ends=ge_list, rounding_mode=eff_bwd_round, sr_seed=sr_seed + 6
        )["dequantized"]

        Y, dX, dW_io = _exec_three_matmul_float(
            X_fwd_q, W_fwd_q, dY_dg_q, W_dg_q, X_wg_q, dY_wg_q, group_ends=ge_list, accum_dtype=torch.float32
        )
    else:
        raise ValueError(f"Unsupported quant_mode '{quant_mode}'; expected fp32, fp64, bf16, fp16, or mxfp8.")

    dW = dW_io if weight_layout == "in_out" else dW_io.transpose(-2, -1).contiguous()
    return {"Y": Y, "dX": dX, "dW": dW}


@torch.no_grad()
def eval_three_matmul_precision(
    X: torch.Tensor,
    W: torch.Tensor,
    dY: torch.Tensor,
    group_ends: Optional[Sequence[int]] = None,
    weight_layout: str = "in_out",
    fp8_dtype: str = "float8_e4m3fn",
    grad_fp8_dtype: Optional[str] = None,
    scale_rule: str = "ocp_floor",
    eval_bf16: bool = True,
    rounding_mode: str = "rne",
    bwd_rounding_mode: Optional[str] = None,
    hadamard_block_size: Optional[int] = None,
    hadamard_seed: int = 42,
    sr_seed: int = 0,
    ref_override: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate end-to-end Fwd, dgrad, and wgrad precision (SQNR, Rel-L2, bias/variance, spectral gain)."""
    ref = (
        ref_override
        if ref_override is not None
        else simulate_three_matmul(X, W, dY, group_ends=group_ends, weight_layout=weight_layout, quant_mode="fp32")
    )
    mx = simulate_three_matmul(
        X,
        W,
        dY,
        group_ends=group_ends,
        weight_layout=weight_layout,
        quant_mode="mxfp8",
        fp8_dtype=fp8_dtype,
        grad_fp8_dtype=grad_fp8_dtype,
        scale_rule=scale_rule,
        rounding_mode=rounding_mode,
        bwd_rounding_mode=bwd_rounding_mode,
        hadamard_block_size=hadamard_block_size,
        hadamard_seed=hadamard_seed,
        sr_seed=sr_seed,
    )
    bf = (
        simulate_three_matmul(X, W, dY, group_ends=group_ends, weight_layout=weight_layout, quant_mode="bf16")
        if eval_bf16
        else None
    )
    spec_gain = compute_spectral_gain(X, W, dY, group_ends=group_ends, weight_layout=weight_layout)

    out: Dict[str, Dict[str, Any]] = {}
    for mm_name, out_key in (("fwd", "Y"), ("dgrad", "dX"), ("wgrad", "dW")):
        sq_mx, rl2_mx, cos_mx = safe_sqnr_metrics(ref[out_key], mx[out_key])
        bv_mx = safe_bias_variance_metrics(ref[out_key], mx[out_key])
        entry: Dict[str, Any] = {
            "mxfp8_sqnr_db": round(sq_mx, 4),
            "mxfp8_rel_l2": round(rl2_mx, 6),
            "mxfp8_cos_err": round(max(0.0, 1.0 - cos_mx), 8),
            "mxfp8_rel_bias": bv_mx["rel_bias"],
            "mxfp8_scale_bias_pct": bv_mx["scale_bias_pct"],
            "mxfp8_bias_energy_pct": bv_mx["bias_energy_pct"],
            "ref_rms": round(float(safe_rms(ref[out_key]).item()), 8),
        }
        if mm_name in spec_gain:
            entry["spectral_gain"] = spec_gain[mm_name]
        if bf is not None:
            sq_bf, rl2_bf, cos_bf = safe_sqnr_metrics(ref[out_key], bf[out_key])
            entry["bf16_sqnr_db"] = round(sq_bf, 4)
            entry["bf16_rel_l2"] = round(rl2_bf, 6)
            entry["bf16_cos_err"] = round(max(0.0, 1.0 - cos_bf), 8)
        out[mm_name] = entry
    return out
