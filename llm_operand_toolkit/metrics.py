"""Unified numerical metrics, BF16 precision evaluation, and Ascend MXFP8 packing/evaluation utilities.

Supports:
  - BF16 round-trip precision diagnostics (FP32 -> BF16 SQNR, rel_l2, subnormal, zero-flush, overflow)
  - Ascend MXFP8 bit-exact packing & expansion matching ``read_operands.expand_scale``:
      * Standard non-grouped E8M0 scale shape: ``[..., ceil(dim_axis / 64), ..., 2]``
      * Grouped MoE E8M0 scale layout (``axis=0``, 2D): ``offset = start // 64 + group_id``, ``pairs = ceil(length / 64)``
  - Tail-dense empirical quantiles (down to ``1e-6``), inverse-CDF sampling, Empirical Copula alignment,
    1D Wasserstein distance, and automatic distribution archetype tagging.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch

BF16_MIN_NORMAL = 2.0 ** -126
BF16_MIN_SUBNORMAL = 2.0 ** -133
BF16_MAX_VAL = 3.3895313892515355e38

FP8_SPECS: Dict[str, Dict[str, Any]] = {
    "float8_e4m3fn": {
        "max_val": 448.0,
        "max_exp": 8,          # floor(log2(448)) = 8
        "min_normal": 2.0 ** -6,
        "min_subnormal": 2.0 ** -9,
        "exp_mask": 0x78,
        "mant_mask": 0x07,
        "max_abs_code": 0x7E,  # 448.0 in E4M3FN
    },
    "float8_e5m2": {
        "max_val": 57344.0,
        "max_exp": 15,         # floor(log2(57344)) = 15
        "min_normal": 2.0 ** -14,
        "min_subnormal": 2.0 ** -16,
        "exp_mask": 0x7C,
        "mant_mask": 0x03,
        "max_abs_code": 0x7B,  # 57344.0 in E5M2
    },
}

Q_GRID_CORE: List[float] = sorted(set(
    [0.0, 1e-6, 5e-6, 1e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3]
    + [round(i * 0.01, 4) for i in range(1, 100)]
    + [0.995, 0.998, 0.999, 0.9995, 0.9998, 0.9999, 0.99995, 0.99999, 0.999995, 0.999999, 1.0]
))

Q_GRID_STRUCT: List[float] = sorted(set(
    [0.0, 1e-3, 5e-3, 0.01, 0.02, 0.05]
    + [round(i * 0.05, 4) for i in range(2, 19)]
    + [0.95, 0.98, 0.99, 0.995, 0.999, 1.0]
))


def fast_quantiles(
    x: torch.Tensor,
    probs: List[float],
    max_samples: int = 2_000_000,
    seed: int = 2026,
) -> List[float]:
    """Compute exact min/max + high-precision empirical quantiles without hitting torch.quantile 2^24 limit."""
    flat = x.reshape(-1).float()
    flat = flat[torch.isfinite(flat)]
    n = flat.numel()
    if n == 0:
        return [0.0 for _ in probs]
    exact_min = float(flat.min().item())
    exact_max = float(flat.max().item())
    if n > max_samples:
        g = torch.Generator(device=flat.device)
        g.manual_seed(seed)
        idx = torch.randint(0, n, (max_samples,), generator=g, device=flat.device)
        sample = flat[idx]
    else:
        sample = flat
    s, _ = torch.sort(sample)
    m = s.numel()
    out: List[float] = []
    for p in probs:
        if p <= 0.0:
            out.append(exact_min)
        elif p >= 1.0:
            out.append(exact_max)
        else:
            pos = p * (m - 1)
            lo = int(math.floor(pos))
            hi = min(lo + 1, m - 1)
            frac = pos - lo
            out.append(float((s[lo] * (1.0 - frac) + s[hi] * frac).item()))
    return out


def sample_empirical_cdf(
    shape: Tuple[int, ...],
    probs: List[float],
    quantiles: List[float],
    generator: Optional[torch.Generator] = None,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Inverse-CDF sampling using piecewise-linear interpolation on a ``(probs, quantiles)`` table."""
    u = torch.rand(shape, generator=generator, device=device, dtype=torch.float32)
    p_t = torch.tensor(probs, device=device, dtype=torch.float32)
    q_t = torch.tensor(quantiles, device=device, dtype=torch.float32)
    idx = torch.searchsorted(p_t, u, right=True).clamp(1, len(probs) - 1)
    p_lo = p_t[idx - 1]
    p_hi = p_t[idx]
    q_lo = q_t[idx - 1]
    q_hi = q_t[idx]
    t = (u - p_lo) / (p_hi - p_lo).clamp_min(1e-12)
    return q_lo + t * (q_hi - q_lo)


def align_marginal_quantiles(
    x: torch.Tensor,
    probs: List[float],
    target_quantiles: List[float],
    max_samples: int = 2_000_000,
) -> torch.Tensor:
    """Fast strictly-monotone quantile-to-quantile marginal alignment (Empirical Copula calibration)."""
    x_f = x.float()
    if x_f.numel() == 0:
        return x_f
    src_q = fast_quantiles(x_f, probs, max_samples=max_samples)
    xp = torch.tensor(src_q, device=x_f.device, dtype=torch.float32)
    fp = torch.tensor(target_quantiles, device=x_f.device, dtype=torch.float32)
    idx = torch.searchsorted(xp, x_f, right=True).clamp(1, xp.numel() - 1)
    x_lo = xp[idx - 1]
    x_hi = xp[idx]
    f_lo = fp[idx - 1]
    f_hi = fp[idx]
    span = x_hi - x_lo
    t = torch.where(span > 1e-12, (x_f - x_lo) / span.clamp_min(1e-12), torch.zeros_like(x_f)).clamp(0.0, 1.0)
    return f_lo + t * (f_hi - f_lo)


def normalize_device(device: str | torch.device) -> str:
    """Normalize bare ``'cuda'`` to ``'cuda:0'`` so ``torch.cuda.set_device`` and ``torch.Generator`` always succeed."""
    s = str(device)
    return "cuda:0" if s == "cuda" else s


def safe_rms(
    x: torch.Tensor,
    dim: Optional[int | Tuple[int, ...]] = None,
    keepdim: bool = False,
) -> torch.Tensor:
    """Overflow/underflow-safe RMS via max-abs normalization (handles 1e-35..3.4e38 without FP32 squaring overflow)."""
    xf = x.float()
    if xf.numel() == 0:
        return torch.zeros((), dtype=torch.float32, device=xf.device)
    if dim is None:
        s = xf.abs().max()
        sv = float(s.item())
        if not math.isfinite(sv) or sv == 0.0:
            return torch.zeros((), dtype=torch.float32, device=xf.device)
        return (xf / s).pow(2).mean().sqrt() * s
    s = xf.abs().amax(dim=dim, keepdim=True)
    valid = (s > 0) & torch.isfinite(s)
    safe_s = torch.where(valid, s, torch.ones_like(s))
    scaled = torch.where(valid, xf / safe_s, torch.zeros_like(xf))
    rms = scaled.pow(2).mean(dim=dim, keepdim=True).sqrt() * torch.where(valid, s, torch.zeros_like(s))
    if not keepdim:
        if isinstance(dim, int):
            rms = rms.squeeze(dim)
        else:
            for d in sorted((d % xf.ndim for d in dim), reverse=True):
                rms = rms.squeeze(d)
    return rms


def safe_sqnr_metrics(ref: torch.Tensor, approx: torch.Tensor) -> Tuple[float, float, float]:
    """Compute ``(sqnr_db, rel_l2, cos_sim)`` via max-abs normalization to prevent FP32 overflow/underflow."""
    rf = ref.float()
    af = approx.float()
    if rf.numel() == 0:
        return 0.0, 0.0, 1.0
    scale = max(float(rf.abs().max().item()), float(af.abs().max().item()))
    if not math.isfinite(scale) or scale == 0.0:
        return 0.0, 0.0, 1.0
    rn = rf / scale
    an = af / scale
    diff_n = rn - an
    sig_pow = float(rn.pow(2).sum().item())
    err_pow = float(diff_n.pow(2).sum().item())
    sqnr_db = 10.0 * math.log10((sig_pow + 1e-30) / (err_pow + 1e-30))
    rel_l2 = math.sqrt(err_pow / (sig_pow + 1e-30))
    denom = math.sqrt(sig_pow) * math.sqrt(float(an.pow(2).sum().item())) + 1e-30
    cos_sim = float((rn * an).sum().item()) / denom
    return sqnr_db, rel_l2, cos_sim


def safe_bias_variance_metrics(ref: torch.Tensor, approx: torch.Tensor) -> Dict[str, float]:
    """Decompose quantization error ``approx - ref`` into additive bias, multiplicative scale drift, and bias energy share."""
    rf = ref.float()
    af = approx.float()
    if rf.numel() == 0:
        return {"rel_bias": 0.0, "scale_bias_pct": 0.0, "bias_energy_pct": 0.0}
    scale = max(float(rf.abs().max().item()), float(af.abs().max().item()))
    if not math.isfinite(scale) or scale == 0.0:
        return {"rel_bias": 0.0, "scale_bias_pct": 0.0, "bias_energy_pct": 0.0}
    rn = rf / scale
    an = af / scale
    diff = an - rn
    mean_err = float(diff.mean().item())
    err_mse = float(diff.pow(2).mean().item())
    sig_mse = float(rn.pow(2).mean().item())
    sig_rms = math.sqrt(sig_mse)
    rel_bias = mean_err / max(sig_rms, 1e-30)
    bias_energy_pct = (mean_err * mean_err) / max(err_mse, 1e-30) * 100.0 if err_mse > 1e-30 else 0.0
    dot_ra = float((rn * an).mean().item())
    scale_bias_pct = ((dot_ra / max(sig_mse, 1e-30)) - 1.0) * 100.0 if sig_mse > 1e-30 else 0.0
    return {
        "rel_bias": round(rel_bias, 6),
        "scale_bias_pct": round(scale_bias_pct, 4),
        "bias_energy_pct": round(min(max(bias_energy_pct, 0.0), 100.0), 4),
    }


def eval_bf16_metrics(x: torch.Tensor) -> Dict[str, Any]:
    """Evaluate BF16 precision & boundary metrics (FP32 -> BF16 round-trip + subnormal/underflow/overflow)."""
    xf = x.float()
    if xf.numel() == 0:
        return {
            "sqnr_db": 0.0,
            "cos_sim": 1.0,
            "rel_l2": 0.0,
            "max_abs_err": 0.0,
            "zero_flush_rate": 0.0,
            "subnormal_rate": 0.0,
            "overflow_rate": 0.0,
            "already_bf16_exact_rate": 1.0,
        }

    xb = xf.to(torch.bfloat16)
    xb_f = xb.float()
    finite_mask = torch.isfinite(xf)
    overflow_rate = float((finite_mask & ~torch.isfinite(xb_f)).float().mean().item())

    valid = finite_mask & torch.isfinite(xb_f)
    xv = xf[valid]
    bv = xb_f[valid]
    if xv.numel() == 0:
        return {
            "sqnr_db": 0.0,
            "cos_sim": 0.0,
            "rel_l2": 1.0,
            "max_abs_err": 0.0,
            "zero_flush_rate": 0.0,
            "subnormal_rate": 0.0,
            "overflow_rate": round(overflow_rate, 6),
            "already_bf16_exact_rate": 0.0,
        }

    diff = xv - bv
    sqnr_db, rel_l2, cos_sim = safe_sqnr_metrics(xv, bv)
    max_abs_err = float(diff.abs().max().item())

    nz_mask = xv != 0
    nz_cnt = int(nz_mask.sum().item())
    zero_flush_rate = float((nz_mask & (bv == 0)).sum().item()) / max(nz_cnt, 1)
    ab = bv.abs()
    subnormal_rate = float(((ab > 0) & (ab < BF16_MIN_NORMAL)).float().mean().item())
    exact_rate = float((diff == 0).float().mean().item())

    return {
        "sqnr_db": round(sqnr_db, 4),
        "cos_sim": round(cos_sim, 6),
        "rel_l2": round(rel_l2, 6),
        "max_abs_err": round(max_abs_err, 8),
        "zero_flush_rate": round(zero_flush_rate, 6),
        "subnormal_rate": round(subnormal_rate, 6),
        "overflow_rate": round(overflow_rate, 6),
        "already_bf16_exact_rate": round(exact_rate, 6),
    }


def compute_e8m0_codes(
    block_absmax: torch.Tensor,
    fp8_dtype_name: str = "float8_e4m3fn",
    scale_rule: str = "ocp_floor",
) -> torch.Tensor:
    """Compute uint8 E8M0 shared exponent codes (0..254; 0 for all-zero blocks)."""
    spec = FP8_SPECS[fp8_dtype_name]
    nonzero = (block_absmax > 0) & torch.isfinite(block_absmax)
    safe_max = torch.where(nonzero, block_absmax.float(), torch.ones_like(block_absmax, dtype=torch.float32))
    if scale_rule == "ocp_floor":
        shared_exp = torch.floor(torch.log2(safe_max)) - spec["max_exp"]
    elif scale_rule == "ceil":
        shared_exp = torch.ceil(torch.log2(safe_max / spec["max_val"]))
    else:
        raise ValueError(f"Unknown scale_rule: {scale_rule}")
    codes = (shared_exp + 127.0).clamp(0.0, 254.0).to(torch.uint8)
    return torch.where(nonzero, codes, torch.zeros_like(codes))


def _cast_to_fp8_uint8(
    scaled: torch.Tensor,
    fp8_dtype_name: str,
    rounding_mode: str = "rne",
    sr_seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cast scaled float32 tensor to FP8 (``rne`` or unbiased stochastic ``sr``), returning ``(raw_uint8, dequant_fp32)``."""
    spec = FP8_SPECS[fp8_dtype_name]
    clamped = scaled.clamp(-spec["max_val"], spec["max_val"])
    torch_dt = getattr(torch, fp8_dtype_name)
    mode = rounding_mode.lower()
    if mode == "rne":
        q = clamped.to(torch_dt)
        return q.view(torch.uint8), q.float()
    if mode != "sr":
        raise ValueError(f"Unsupported rounding_mode '{rounding_mode}'; expected 'rne' or 'sr'.")

    # Exact unbiased FP8 stochastic rounding (normal & subnormal codes): E[q_sr] == clamped
    q_near = clamped.to(torch_dt)
    v_near = q_near.float()
    u_near = q_near.view(torch.uint8)
    mag = (u_near & 0x7F).to(torch.int16)
    sgn_bit = u_near & 0x80
    abs_c = clamped.abs()
    abs_n = v_near.abs()
    step_dir = torch.where(abs_c > abs_n, torch.ones_like(mag), torch.where(abs_c < abs_n, -torch.ones_like(mag), torch.zeros_like(mag)))
    mag_adj = (mag + step_dir).clamp(0, int(spec["max_abs_code"])).to(torch.uint8)
    u_adj = sgn_bit | mag_adj
    # Handle crossing zero when abs_c > 0 and v_near == 0 with negative sign
    zero_neg = (u_near == 0) & (clamped < 0)
    u_adj = torch.where(zero_neg, torch.full_like(u_adj, 0x81), u_adj)
    v_adj = u_adj.view(torch_dt).float()

    gap = (v_adj - v_near).abs()
    prob = torch.where(gap > 0, (clamped - v_near).abs() / gap.clamp_min(1e-30), torch.zeros_like(clamped)).clamp(0.0, 1.0)
    sr_gen = torch.Generator(device=clamped.device)
    sr_gen.manual_seed(int(sr_seed) & 0x7FFFFFFF)
    u_rand = torch.rand(clamped.shape, generator=sr_gen, device=clamped.device, dtype=torch.float32)
    q_u8 = torch.where(u_rand < prob, u_adj, u_near)
    return q_u8, q_u8.view(torch_dt).float()


def expand_ascend_e8m0_scale(
    codes: torch.Tensor,
    shape: Tuple[int, ...],
    axis: int,
    block_size: int = 32,
    group_ends: Optional[List[int]] = None,
) -> torch.Tensor:
    """Exact mirror of Ascend's ``read_operands.expand_scale`` for round-trip verification & dequantization."""
    axis %= len(shape)
    if group_ends is not None:
        assert len(shape) == 2 and axis == 0
        result = torch.zeros(shape, dtype=torch.float32, device=codes.device)
        start = 0
        for group_id, end in enumerate(group_ends):
            length = end - start
            pairs = math.ceil(length / (2 * block_size))
            offset = start // (2 * block_size) + group_id
            if length > 0:
                s = codes[offset : offset + pairs].permute(0, 2, 1).reshape(pairs * 2, shape[1])
                s = s.repeat_interleave(block_size, dim=0)[:length]
                assert not bool((s == 255).any()), "NaN E8M0 in active expert range"
                result[start:end] = torch.exp2(s.float() - 127.0)
            start = end
        return result

    expected = [math.ceil(s / (2 * block_size)) if i == axis else s for i, s in enumerate(shape)] + [2]
    assert list(codes.shape) == expected, f"Scale shape mismatch: {list(codes.shape)} vs {expected}"
    axes = list(range(len(shape)))
    axes.insert(axis + 1, len(shape))
    scale = codes.permute(axes).contiguous()
    packed = list(shape)
    packed[axis] = scale.shape[axis] * 2
    scale = scale.reshape(packed).repeat_interleave(block_size, dim=axis)
    scale = scale.narrow(axis, 0, shape[axis])
    assert not bool((scale == 255).any()), "NaN E8M0 in active range"
    return torch.exp2(scale.float() - 127.0)


def pack_ascend_mxfp8(
    x: torch.Tensor,
    axis: int = -1,
    fp8_dtype_name: str = "float8_e4m3fn",
    block_size: int = 32,
    scale_rule: str = "ocp_floor",
    group_ends: Optional[List[int]] = None,
    rounding_mode: str = "rne",
    sr_seed: int = 0,
) -> Dict[str, Any]:
    """Quantize float tensor into Ascend-compatible MXFP8 (payload_uint8, scale_e8m0_uint8, dequantized_fp32)."""
    x_f = x.float().contiguous()
    if not bool(torch.isfinite(x_f).all()):
        x_f = torch.where(torch.isfinite(x_f), x_f, torch.zeros_like(x_f))
    shape = tuple(x_f.shape)
    ndim = len(shape)
    axis %= ndim
    spec = FP8_SPECS[fp8_dtype_name]

    if group_ends is not None:
        assert ndim == 2 and axis == 0, "Grouped MXFP8 requires 2D tensor with axis=0"
        M, C = shape
        if group_ends:
            assert all(group_ends[i] >= group_ends[i - 1] for i in range(1, len(group_ends))), (
                f"group_ends must be cumulative & non-decreasing, got {group_ends}"
            )
            assert group_ends[-1] <= M, f"group_ends[-1]={group_ends[-1]} exceeds M={M}"
        total_pairs = math.ceil(M / (2 * block_size)) + len(group_ends)
        codes = torch.zeros((total_pairs, C, 2), dtype=torch.uint8, device=x_f.device)
        payload_u8 = torch.zeros((M, C), dtype=torch.uint8, device=x_f.device)
        deq = torch.zeros((M, C), dtype=torch.float32, device=x_f.device)
        clipped_count = 0
        active_elems = 0
        start = 0
        for group_id, end in enumerate(group_ends):
            length = end - start
            if length > 0:
                pairs = math.ceil(length / (2 * block_size))
                offset = start // (2 * block_size) + group_id
                padded_len = pairs * 2 * block_size
                xg = x_f[start:end]
                if padded_len > length:
                    pad = torch.zeros((padded_len - length, C), dtype=torch.float32, device=x_f.device)
                    xg_pad = torch.cat([xg, pad], dim=0)
                else:
                    xg_pad = xg
                xg_blk = xg_pad.reshape(pairs, 2, block_size, C)
                bmax = xg_blk.abs().amax(dim=2)
                e8m0_g = compute_e8m0_codes(bmax, fp8_dtype_name, scale_rule)
                codes[offset : offset + pairs] = e8m0_g.permute(0, 2, 1)

                scale_g = torch.where(bmax > 0, torch.exp2(e8m0_g.float() - 127.0), torch.ones_like(bmax))
                scaled_g = torch.where(
                    bmax.unsqueeze(2) > 0,
                    xg_blk / scale_g.unsqueeze(2),
                    torch.zeros_like(xg_blk),
                ).reshape(padded_len, C)[:length]
                clipped_count += int((scaled_g.abs() > spec["max_val"]).sum().item())
                active_elems += length * C

                q_u8, q_f = _cast_to_fp8_uint8(
                    scaled_g, fp8_dtype_name, rounding_mode=rounding_mode, sr_seed=sr_seed + group_id
                )
                payload_u8[start:end] = q_u8
                scale_full = torch.where(
                    bmax.reshape(pairs * 2, C) > 0,
                    torch.exp2(e8m0_g.reshape(pairs * 2, C).float() - 127.0),
                    torch.zeros((pairs * 2, C), dtype=torch.float32, device=x_f.device),
                ).repeat_interleave(block_size, dim=0)[:length]
                deq[start:end] = q_f * scale_full
            start = end
        return {
            "payload_u8": payload_u8,
            "scale_u8": codes,
            "dequantized": deq,
            "clipped_rate": clipped_count / max(active_elems, 1),
        }

    dim_len = shape[axis]
    pairs = math.ceil(dim_len / (2 * block_size))
    padded_len = pairs * 2 * block_size
    if padded_len > dim_len:
        pad_shape = list(shape)
        pad_shape[axis] = padded_len - dim_len
        x_pad = torch.cat([x_f, torch.zeros(pad_shape, dtype=torch.float32, device=x_f.device)], dim=axis)
    else:
        x_pad = x_f

    blk_shape = list(shape[:axis]) + [pairs, 2, block_size] + list(shape[axis + 1 :])
    x_blk = x_pad.reshape(blk_shape)
    bmax = x_blk.abs().amax(dim=axis + 2)
    e8m0 = compute_e8m0_codes(bmax, fp8_dtype_name, scale_rule)

    perm = list(range(ndim + 1))
    two_dim = perm.pop(axis + 1)
    perm.append(two_dim)
    codes = e8m0.permute(perm).contiguous()

    scale_blk = torch.where(bmax > 0, torch.exp2(e8m0.float() - 127.0), torch.ones_like(bmax))
    scaled_blk = torch.where(
        bmax.unsqueeze(axis + 2) > 0,
        x_blk / scale_blk.unsqueeze(axis + 2),
        torch.zeros_like(x_blk),
    )
    padded_shape = list(shape)
    padded_shape[axis] = padded_len
    scaled = scaled_blk.reshape(padded_shape).narrow(axis, 0, dim_len).contiguous()
    clipped_rate = float((scaled.abs() > spec["max_val"]).float().mean().item())

    q_u8, q_f = _cast_to_fp8_uint8(scaled, fp8_dtype_name, rounding_mode=rounding_mode, sr_seed=sr_seed)
    scale_full = torch.where(
        bmax > 0,
        torch.exp2(e8m0.float() - 127.0),
        torch.zeros_like(bmax),
    )
    scale_full = scale_full.reshape(
        list(shape[:axis]) + [pairs * 2] + list(shape[axis + 1 :])
    ).repeat_interleave(block_size, dim=axis).narrow(axis, 0, dim_len)
    deq = q_f * scale_full
    return {
        "payload_u8": q_u8,
        "scale_u8": codes,
        "dequantized": deq,
        "clipped_rate": clipped_rate,
    }


def eval_mxfp8_axis_metrics(
    x: torch.Tensor,
    axis: int = -1,
    fp8_dtype_name: str = "float8_e4m3fn",
    block_size: int = 32,
    scale_rule: str = "ocp_floor",
    group_ends: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Compute block-32 Crest Factor, intra-block DR, E8M0 distribution, SQNR, Cosine, Zero-Flush, Subnormal, Clipping."""
    x_f = x.float()
    if not bool(torch.isfinite(x_f).all()):
        x_f = torch.where(torch.isfinite(x_f), x_f, torch.zeros_like(x_f))
    if x_f.ndim == 1:
        axis = 0
    spec = FP8_SPECS[fp8_dtype_name]
    packed = pack_ascend_mxfp8(
        x_f,
        axis=axis,
        fp8_dtype_name=fp8_dtype_name,
        block_size=block_size,
        scale_rule=scale_rule,
        group_ends=group_ends,
    )
    q_u8 = packed["payload_u8"]
    deq = packed["dequantized"]

    if group_ends is not None:
        active_end = group_ends[-1] if group_ends else 0
        xa = x_f[:active_end]
        da = deq[:active_end]
        qa = q_u8[:active_end]
    else:
        xa, da, qa = x_f, deq, q_u8

    if xa.numel() == 0:
        return {
            "axis": axis % x_f.ndim,
            "fp8_dtype": fp8_dtype_name,
            "scale_rule": scale_rule,
            "sqnr_db": 0.0,
            "cos_sim": 1.0,
            "rel_l2": 0.0,
            "zero_flush_rate": 0.0,
            "subnormal_rate": 0.0,
            "sat_rate": 0.0,
            "clipped_rate": 0.0,
            "crest_p50_p90_p99_max": [0.0, 0.0, 0.0, 0.0],
            "intra_dr_bits_p50_p90_p99_max": [0.0, 0.0, 0.0, 0.0],
            "e8m0_span": [0, 0],
            "e8m0_hist": {},
            "headroom_near_pow2_edge_rate": 0.0,
        }

    sqnr_db, rel_l2, cos_sim = safe_sqnr_metrics(xa, da)

    nz_mask = xa != 0
    nz_cnt = int(nz_mask.sum().item())
    zero_flush_rate = float((nz_mask & (da == 0)).sum().item()) / max(nz_cnt, 1)
    subnormal_mask = ((qa & spec["exp_mask"]) == 0) & ((qa & spec["mant_mask"]) != 0)
    subnormal_rate = float(subnormal_mask.float().mean().item())
    sat_mask = (qa & 0x7F) == spec["max_abs_code"]
    sat_rate = float(sat_mask.float().mean().item())

    crest_vals: List[torch.Tensor] = []
    dr_vals: List[torch.Tensor] = []
    e8m0_vals: List[torch.Tensor] = []
    headroom_vals: List[torch.Tensor] = []

    def _collect_blocks(tensor_blk: torch.Tensor, valid_len: Optional[int] = None) -> None:
        ab = tensor_blk.abs() if valid_len is None else tensor_blk[:, :valid_len].abs()
        bmax = ab.amax(dim=-1)
        valid = (bmax > 0) & torch.isfinite(bmax)
        if not bool(valid.any()):
            return
        ab_v = ab[valid]
        bmax_v = bmax[valid]
        e8m0_vals.append(compute_e8m0_codes(bmax_v, fp8_dtype_name, scale_rule).to(torch.int64))
        log2_max = torch.log2(bmax_v)
        headroom_vals.append(log2_max - torch.floor(log2_max))
        if valid_len is None or valid_len >= 8:
            norm_rms = (ab_v / bmax_v.unsqueeze(-1)).pow(2).mean(dim=-1).sqrt().clamp_min(1e-12)
            crest_vals.append(1.0 / norm_rms)
            bmed_v = ab_v.median(dim=-1).values
            dr_vals.append(-torch.log2((bmed_v / bmax_v).clamp_min(1e-12)))

    ax = axis % xa.ndim
    if group_ends is not None:
        start = 0
        for end in group_ends:
            length = end - start
            n_full = length // block_size
            if n_full > 0:
                seg = x_f[start : start + n_full * block_size].reshape(n_full, block_size, x_f.shape[1])
                _collect_blocks(seg.permute(0, 2, 1).reshape(-1, block_size))
            rem = length - n_full * block_size
            if rem > 0:
                tail = x_f[start + n_full * block_size : end].transpose(0, 1)
                _collect_blocks(tail, valid_len=rem)
            start = end
    else:
        moved = xa.movedim(ax, -1).contiguous()
        dim_len = moved.shape[-1]
        n_full = dim_len // block_size
        if n_full > 0:
            _collect_blocks(moved[..., : n_full * block_size].reshape(-1, block_size))
        rem = dim_len - n_full * block_size
        if rem > 0:
            _collect_blocks(moved[..., n_full * block_size :].reshape(-1, rem), valid_len=rem)

    if crest_vals:
        crest_q = fast_quantiles(torch.cat(crest_vals), [0.5, 0.9, 0.99, 1.0], max_samples=500_000)
        dr_q = fast_quantiles(torch.cat(dr_vals), [0.5, 0.9, 0.99, 1.0], max_samples=500_000)
    else:
        crest_q = [0.0, 0.0, 0.0, 0.0]
        dr_q = [0.0, 0.0, 0.0, 0.0]

    if e8m0_vals:
        e8m0_all = torch.cat(e8m0_vals)
        hr_all = torch.cat(headroom_vals)
        uniq, cnts = torch.unique(e8m0_all, return_counts=True)
        total_b = int(cnts.sum().item())
        e8m0_hist = {int(u.item()): round(float(c.item()) / total_b, 6) for u, c in zip(uniq, cnts)}
        e8m0_min, e8m0_max = int(uniq[0].item()), int(uniq[-1].item())
        headroom_near_edge = float(((hr_all > 0.80) | (hr_all < 0.05)).float().mean().item())
    else:
        e8m0_hist, e8m0_min, e8m0_max = {}, 0, 0
        headroom_near_edge = 0.0

    return {
        "axis": ax,
        "fp8_dtype": fp8_dtype_name,
        "scale_rule": scale_rule,
        "sqnr_db": round(sqnr_db, 4),
        "cos_sim": round(cos_sim, 6),
        "rel_l2": round(rel_l2, 6),
        "zero_flush_rate": round(zero_flush_rate, 6),
        "subnormal_rate": round(subnormal_rate, 6),
        "sat_rate": round(sat_rate, 6),
        "clipped_rate": round(float(packed["clipped_rate"]), 6),
        "crest_p50_p90_p99_max": [round(v, 4) for v in crest_q],
        "intra_dr_bits_p50_p90_p99_max": [round(v, 4) for v in dr_q],
        "e8m0_span": [e8m0_min, e8m0_max],
        "e8m0_hist": e8m0_hist,
        "headroom_near_pow2_edge_rate": round(headroom_near_edge, 6),
    }


def wasserstein_1d(a: torch.Tensor, b: torch.Tensor, max_samples: int = 200_000) -> float:
    """Fast 1D Wasserstein-1 (Earth Mover's) distance in pure PyTorch."""
    qs = [i / 999.0 for i in range(1000)]
    qa = torch.tensor(fast_quantiles(a, qs, max_samples=max_samples), dtype=torch.float32)
    qb = torch.tensor(fast_quantiles(b, qs, max_samples=max_samples), dtype=torch.float32)
    return float((qa - qb).abs().mean().item())


def classify_distribution_tags(prof: Dict[str, Any]) -> List[str]:
    """Assign human-readable distribution archetype tags to an analyzed operand profile."""
    g = prof.get("global", {})
    st = prof.get("structure", {})
    m1 = prof.get("mxfp8_axis_neg1", {})
    m2 = prof.get("mxfp8_axis_neg2", {})
    tags: List[str] = []

    kurt = float(g.get("excess_kurtosis", 0.0))
    skew = float(g.get("skewness", 0.0))
    rms = float(g.get("rms", 0.0))
    z_row = float(g.get("zero_row_ratio", 0.0))

    if kurt > 1000.0:
        tags.append("ultra_heavy_tail")
    elif kurt > 20.0:
        tags.append("heavy_tail")
    elif abs(kurt) < 2.0 and abs(skew) < 0.3:
        tags.append("near_gaussian")

    if skew > 3.0:
        tags.append("strong_pos_skew")
    elif skew < -0.5:
        tags.append("neg_skew")

    if float(st.get("chan_absmax_max_over_med", 1.0)) > 6.0:
        tags.append("channel_outliers")
    if float(st.get("row_rms_max_over_med", 1.0)) > 6.0:
        tags.append("row_bursts")
    if float(st.get("row0_scale_ratio", 1.0)) > 3.0:
        tags.append("token0_sink")
    if z_row > 0.10:
        tags.append("high_zero_rows")
    if 0.0 < rms < 1e-4:
        tags.append("tiny_magnitude")

    c1 = (m1.get("crest_p50_p90_p99_max") or [0, 0, 0, 0])[2]
    c2 = (m2.get("crest_p50_p90_p99_max") or [0, 0, 0, 0])[2]
    if max(c1, c2) > 4.8:
        tags.append("high_block32_crest")
    if (prof.get("fp8_grid_init") or {}).get("enabled"):
        tags.append("fp8_grid_weights")
    if prof.get("moe") is not None:
        tags.append("moe_grouped")
    return tags
