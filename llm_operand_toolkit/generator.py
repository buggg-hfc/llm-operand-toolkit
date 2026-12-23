"""Configurable multi-mode LLM operand & 3-MatMul triplet generator (BF16 / FP16 / FP32 / Ascend MXFP8).

Top-level Python API (default in-memory, no disk write unless ``out=...`` is specified):
  - ``gen_data(...)``: Returns a ``torch.Tensor`` directly for single-tensor synthesis, or a coherent
    3-MatMul triplet dict ``{"X", "W", "dY", "group_list", "fwd", "dgrad", "wgrad", ...}`` when
    ``mode="triplet"`` or ``preset`` is a triplet preset.
  - ``gen_matmul_data(...)``: Explicit wrapper for coherent 3-MatMul (``Fwd`` / ``dgrad`` / ``wgrad``) synthesis.

Engines:
  1. ``profile`` (alias ``realistic``): Profile-driven synthesis from any model's ``profiles.json``
     (DeepSeek-V4.1, Qwen2.5, Kimi-K3, etc.), preserving 1D distribution, 2D spatial attribution,
     DC-consistent columns, RoPE periodic columns, SwiGLU twin columns, isolated spikes, and MoE routing.
  2. ``triplet``: Coherent ``(X, W, dY, group_list)`` layer bundles for end-to-end ``Fwd`` / ``dgrad`` / ``wgrad``
     evaluation, supporting both profile-driven and preset/parametric generation.
  3. ``parametric``: Standalone engine with 10 base distributions, 5 unified spatial outlier patterns
     (``col`` / ``row`` / ``dual`` / ``isolated`` / ``uniform``), directional/architectural controls, and outlier injection.
  4. ``preset``: 30 single-tensor presets + 8 3-MatMul triplet presets (DeepSeek, Qwen2.5-3B, Kimi-K3, 5-type, stress).
  5. ``stress`` & ``cancel_pair`` + JSON/YAML batch suites.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .adapters import save_torch_as_npy
from .matmul_sim import simulate_three_matmul
from .metrics import (
    BF16_MIN_NORMAL,
    BF16_MIN_SUBNORMAL,
    FP8_SPECS,
    Q_GRID_STRUCT,
    align_marginal_quantiles,
    eval_bf16_metrics,
    eval_mxfp8_axis_metrics,
    normalize_device,
    pack_ascend_mxfp8,
    safe_rms,
    sample_empirical_cdf,
)
from .presets import (
    BASE_DISTRIBUTIONS,
    OUTLIER_PATTERNS,
    PRESETS,
    TRIPLET_PRESETS,
    expand_outlier_pattern,
    get_preset,
    get_triplet_preset,
    list_presets,
    list_triplet_presets,
)


def parse_shape(raw_shape: Optional[Sequence[str | int]]) -> Optional[Tuple[int, ...]]:
    """Parse shape tokens supporting both space-separated (``512 2304``) and comma/x-separated (``512,2304``)."""
    if not raw_shape:
        return None
    dims: List[int] = []
    for item in raw_shape:
        if isinstance(item, int):
            if item <= 0:
                raise ValueError(f"Shape dimensions must be positive, got {item}")
            dims.append(item)
        else:
            for part in str(item).replace("x", ",").split(","):
                part = part.strip()
                if part:
                    val = int(part)
                    if val <= 0:
                        raise ValueError(f"Shape dimensions must be positive, got {val}")
                    dims.append(val)
    return tuple(dims) if dims else None


def load_config_file(path: str) -> Dict[str, Any]:
    """Load a JSON or YAML batch generation configuration file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import-not-found]
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                f"YAML config '{path}' requires PyYAML (`pip install pyyaml`), or convert the config to .json."
            ) from exc
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a JSON/YAML object, got {type(data).__name__}")
    return data


def _sample_base_distribution(
    shape: Tuple[int, ...],
    dist: str,
    gen: torch.Generator,
    device: str | torch.device,
    mean: float = 0.0,
    std: float = 1.0,
    rms: Optional[float] = None,
    low: float = -1.0,
    high: float = 1.0,
    df: float = 3.0,
    skew: float = 0.0,
    bimodal_sep: float = 2.0,
    sparsity: float = 0.5,
) -> torch.Tensor:
    """Sample a base float32 tensor from one of the built-in parametric distributions."""
    dist = dist.lower()
    if dist == "normal":
        x = torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * std + mean
    elif dist == "uniform":
        u = torch.rand(shape, generator=gen, device=device, dtype=torch.float32)
        x = low + u * (high - low)
    elif dist == "laplace":
        u = torch.rand(shape, generator=gen, device=device, dtype=torch.float32).clamp(1e-7, 1.0 - 1e-7) - 0.5
        b = std / math.sqrt(2.0)
        x = mean - b * torch.sign(u) * torch.log1p(-2.0 * u.abs())
    elif dist == "student_t":
        # Student-t via Normal / sqrt(Chi2 / df) using Gamma(df/2, 1/2) approximation or integer/continuous sum
        z = torch.randn(shape, generator=gen, device=device, dtype=torch.float32)
        k = max(int(round(df)), 1)
        if abs(df - k) < 1e-6 and k <= 16:
            chi2 = torch.randn((*shape, k), generator=gen, device=device, dtype=torch.float32).pow(2).sum(dim=-1)
        else:
            # Wilson-Hilferty cube-root approximation for arbitrary continuous df > 0
            nu = max(df, 1.05)
            g_n = torch.randn(shape, generator=gen, device=device, dtype=torch.float32)
            a = 2.0 / (9.0 * nu)
            chi2 = nu * (1.0 - a + g_n * math.sqrt(a)).clamp_min(1e-3).pow(3)
        t_val = z / (chi2 / max(df, 1.05)).clamp_min(1e-6).sqrt()
        cur_std = t_val.std().clamp_min(1e-6)
        x = (t_val / cur_std) * std + mean
    elif dist == "lognormal":
        z = torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * max(abs(std), 0.1)
        x = torch.exp(z.clamp(-8.0, 8.0)) + mean
    elif dist == "skew_normal":
        # Azzalini skew-normal: delta = alpha / sqrt(1 + alpha^2); X = delta * |Z0| + sqrt(1 - delta^2) * Z1
        alpha = float(skew) if abs(skew) > 1e-6 else 3.0
        delta = alpha / math.sqrt(1.0 + alpha * alpha)
        z0 = torch.randn(shape, generator=gen, device=device, dtype=torch.float32)
        z1 = torch.randn(shape, generator=gen, device=device, dtype=torch.float32)
        raw = delta * z0.abs() + math.sqrt(max(1.0 - delta * delta, 1e-9)) * z1
        if df > 0.0 and df < 10.0:
            # Optional heavy-tail modulation for SwiGLU-like skewed heavy tails
            u_tail = torch.rand(shape, generator=gen, device=device, dtype=torch.float32).clamp(1e-6, 1.0)
            pareto = u_tail.pow(-1.0 / max(df, 1.5)).clamp(max=50.0)
            raw = raw * (0.65 + 0.35 * pareto)
        raw = (raw - raw.mean()) / raw.std().clamp_min(1e-6)
        x = raw * std + mean
    elif dist == "bimodal":
        signs = torch.randint(0, 2, shape, generator=gen, device=device).float() * 2.0 - 1.0
        noise = torch.randn(shape, generator=gen, device=device, dtype=torch.float32)
        raw = signs * bimodal_sep + noise
        x = (raw / raw.std().clamp_min(1e-6)) * std + mean
    elif dist == "exponential":
        u = torch.rand(shape, generator=gen, device=device, dtype=torch.float32).clamp(1e-7, 1.0)
        x = -torch.log(u) * std + mean
    elif dist == "sparse_normal":
        raw = torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * std + mean
        keep = torch.rand(shape, generator=gen, device=device, dtype=torch.float32) >= sparsity
        x = torch.where(keep, raw, torch.zeros_like(raw))
    elif dist == "constant":
        x = torch.full(shape, float(mean if mean != 0.0 else std), device=device, dtype=torch.float32)
    else:
        raise ValueError(f"Unknown base distribution '{dist}'. Supported: {BASE_DISTRIBUTIONS}")

    if rms is not None and rms > 0.0:
        cur_rms = x.pow(2).mean().sqrt().clamp_min(1e-12)
        x = x * (float(rms) / cur_rms)
    return x


def _apply_zero_rows(
    X: torch.Tensor,
    n_zr: int,
    mode: str,
    gen: torch.Generator,
    protect_row0: bool = False,
) -> torch.Tensor:
    """Zero out ``n_zr`` rows along dim=1 of ``X [E, M, C]`` using ``tail``, ``head``, ``bands``, or ``scattered``."""
    E, M, _ = X.shape
    if n_zr <= 0 or M <= 1:
        return X
    n_zr = min(n_zr, M - 1)
    m = mode.lower()
    if m in ("tail", "tail_concentrated"):
        X[:, M - n_zr :, :] = 0.0
    elif m in ("head", "head_concentrated"):
        X[:, :n_zr, :] = 0.0
    elif m in ("bands", "contiguous_bands") and n_zr >= 4:
        n_bands = min(3, max(2, n_zr // 4))
        base_len = n_zr // n_bands
        rem = n_zr - base_len * n_bands
        stride = max(M // n_bands, 1)
        for b in range(n_bands):
            blen = base_len + (1 if b < rem else 0)
            st = min(b * stride + max(0, (stride - blen) // 2), max(0, M - blen))
            if protect_row0 and st == 0 and M > blen:
                st = 1
            X[:, st : st + blen, :] = 0.0
    else:
        if protect_row0 and M > 2:
            n_pick = min(n_zr, M - 2)
            for e in range(E):
                perm = 1 + torch.randperm(M - 1, generator=gen, device=X.device)[:n_pick]
                X[e, perm, :] = 0.0
        else:
            for e in range(E):
                perm = torch.randperm(M, generator=gen, device=X.device)[:n_zr]
                X[e, perm, :] = 0.0
    return X


def _apply_directional_structure(
    x: torch.Tensor,
    gen: torch.Generator,
    col_scale_mode: str = "none",
    col_scale_sigma: float = 0.4,
    col_outlier_ratio: float = 0.02,
    col_outlier_mult: float = 10.0,
    col_bias_std: float = 0.0,
    col_dc_ratio: float = 0.0,
    col_dc_strength: float = 0.92,
    col_dc_sign: str = "both",
    periodic_col_stride: Optional[int] = None,
    periodic_col_offsets: Optional[Sequence[int]] = None,
    periodic_col_mult: float = 4.0,
    twin_col_corr: float = 0.0,
    row_scale_mode: str = "none",
    row_scale_sigma: float = 0.4,
    row_outlier_ratio: float = 0.02,
    row_outlier_mult: float = 10.0,
    row0_mult: float = 1.0,
    zero_row_ratio: float = 0.0,
    zero_row_contiguous: bool = True,
    zero_row_mode: Optional[str] = None,
    zero_col_ratio: float = 0.0,
    elem_zero_ratio: float = 0.0,
    block_crest_ratio: float = 0.0,
    block_crest_mult: float = 12.0,
    block_crest_axis: int = -1,
    isolated_spike_ratio: float = 0.0,
    isolated_spike_mult: float = 10.0,
    isolated_spike_sign: str = "both",
    block_size: int = 32,
) -> torch.Tensor:
    """Apply directional row/column/architectural/isolated-spike/block-level structural features to a 2D/3D float32 tensor."""
    if x.ndim < 2:
        return x
    orig_ndim = x.ndim
    X = x.unsqueeze(0).clone() if orig_ndim == 2 else x.clone()
    E, M, C = X.shape
    device = X.device

    # 1. Column (channel) directional scaling & architectural structures (twin / periodic / DC)
    if col_scale_mode != "none":
        if col_scale_mode == "lognormal":
            sc = torch.exp(torch.randn((E, 1, C), generator=gen, device=device) * col_scale_sigma)
        elif col_scale_mode == "pareto":
            u = torch.rand((E, 1, C), generator=gen, device=device).clamp(1e-4, 1.0)
            sc = u.pow(-col_scale_sigma).clamp(max=max(col_outlier_mult, 20.0))
        elif col_scale_mode == "outlier_cols":
            sc = torch.ones((E, 1, C), device=device)
            n_oc = max(1, int(round(C * col_outlier_ratio)))
            if twin_col_corr > 0.0 and C >= 4 and C % 2 == 0:
                half = C // 2
                n_half = max(1, n_oc // 2)
                n_pair = int(round(n_half * min(max(twin_col_corr, 0.0), 1.0)))
                for e in range(E):
                    f_idx = torch.randperm(half, generator=gen, device=device)[:n_half]
                    sc[e, 0, f_idx] = col_outlier_mult
                    if n_pair > 0:
                        sc[e, 0, f_idx[:n_pair] + half] = col_outlier_mult
                    rem_b = max(0, n_half - n_pair)
                    if rem_b > 0:
                        b_idx = half + torch.randperm(half, generator=gen, device=device)[:rem_b]
                        sc[e, 0, b_idx] = col_outlier_mult
            else:
                for e in range(E):
                    idx = torch.randperm(C, generator=gen, device=device)[:n_oc]
                    sc[e, 0, idx] = col_outlier_mult
        elif col_scale_mode == "gradient":
            ramp = torch.linspace(1.0 / max(col_outlier_mult, 1.0), max(col_outlier_mult, 1.0), C, device=device)
            sc = ramp.view(1, 1, C).expand(E, 1, C)
        else:
            raise ValueError(f"Unknown col_scale_mode: {col_scale_mode}")

        if twin_col_corr > 0.0 and col_scale_mode != "outlier_cols" and C >= 4 and C % 2 == 0:
            half = C // 2
            rho = min(max(float(twin_col_corr), 0.0), 0.99)
            log_f = torch.log(sc[:, :, :half].clamp_min(1e-12))
            log_b = torch.log(sc[:, :, half:].clamp_min(1e-12))
            mf = log_f.mean(dim=-1, keepdim=True)
            sf = log_f.std(dim=-1, keepdim=True).clamp_min(1e-6)
            mb = log_b.mean(dim=-1, keepdim=True)
            sb = log_b.std(dim=-1, keepdim=True).clamp_min(1e-6)
            zf = (log_f - mf) / sf
            zb = (log_b - mb) / sb
            z_mix = rho * zf + math.sqrt(max(1.0 - rho * rho, 0.0)) * zb
            sc[:, :, half:] = torch.exp((mb + sb * z_mix).clamp(-15.0, 15.0))

        X = X * sc

    if periodic_col_stride is not None and int(periodic_col_stride) >= 2 and C >= int(periodic_col_stride):
        stride_p = int(periodic_col_stride)
        offs = [int(o) % stride_p for o in (periodic_col_offsets if periodic_col_offsets else [0])]
        off_set = set(offs)
        p_idx = [c for c in range(C) if (c % stride_p) in off_set]
        if p_idx:
            p_t = torch.tensor(p_idx, dtype=torch.long, device=device)
            X[:, :, p_t] = X[:, :, p_t] * float(periodic_col_mult)

    if col_bias_std > 0.0:
        cur_rms = safe_rms(X).clamp_min(1e-12)
        bias = torch.randn((E, 1, C), generator=gen, device=device) * (col_bias_std * cur_rms)
        X = X + bias

    if col_dc_ratio > 0.0 and M > 1:
        rho_dc = min(max(float(col_dc_strength), 0.0), 0.995)
        n_dc = max(1, int(round(C * col_dc_ratio)))
        n_dc = min(n_dc, C)
        for e in range(E):
            if col_scale_mode != "none":
                col_r = safe_rms(X[e], dim=0)
                dc_idx = torch.topk(col_r, k=n_dc).indices
            else:
                dc_idx = torch.randperm(C, generator=gen, device=device)[:n_dc]
            cols = X[e, :, dc_idx]  # [M, n_dc]
            c_rms = safe_rms(cols, dim=0, keepdim=True).clamp_min(1e-12)
            c_cent = cols - cols.mean(dim=0, keepdim=True)
            c_std = safe_rms(c_cent, dim=0, keepdim=True).clamp_min(1e-12)
            c_unit = c_cent / c_std
            if col_dc_sign == "pos":
                sgn = torch.ones((1, n_dc), device=device, dtype=torch.float32)
            elif col_dc_sign == "neg":
                sgn = -torch.ones((1, n_dc), device=device, dtype=torch.float32)
            else:
                sgn = torch.randint(0, 2, (1, n_dc), generator=gen, device=device).float() * 2.0 - 1.0
            X[e, :, dc_idx] = sgn * (rho_dc * c_rms) + math.sqrt(max(1.0 - rho_dc * rho_dc, 0.0)) * c_rms * c_unit

    # 2. Row (token) directional scaling & explicit Token-0 burst
    if row_scale_mode != "none":
        if row_scale_mode == "lognormal":
            sr = torch.exp(torch.randn((E, M, 1), generator=gen, device=device) * row_scale_sigma)
        elif row_scale_mode == "pareto":
            u = torch.rand((E, M, 1), generator=gen, device=device).clamp(1e-4, 1.0)
            sr = u.pow(-row_scale_sigma).clamp(max=max(row_outlier_mult, 20.0))
        elif row_scale_mode == "outlier_rows":
            sr = torch.ones((E, M, 1), device=device)
            n_or = max(1, int(round(M * row_outlier_ratio)))
            for e in range(E):
                idx = torch.randperm(M, generator=gen, device=device)[:n_or]
                sr[e, idx, 0] = row_outlier_mult
        elif row_scale_mode == "first_row_burst":
            sr = torch.ones((E, M, 1), device=device)
            sr[:, 0, 0] = row_outlier_mult
            if row_outlier_ratio > 0.0 and M > 2:
                n_or = max(0, int(round((M - 1) * row_outlier_ratio)))
                if n_or > 0:
                    for e in range(E):
                        idx = 1 + torch.randperm(M - 1, generator=gen, device=device)[:n_or]
                        sr[e, idx, 0] = max(2.0, row_outlier_mult * 0.5)
        elif row_scale_mode == "gradient":
            ramp = torch.linspace(1.0 / max(row_outlier_mult, 1.0), max(row_outlier_mult, 1.0), M, device=device)
            sr = ramp.view(1, M, 1).expand(E, M, 1)
        else:
            raise ValueError(f"Unknown row_scale_mode: {row_scale_mode}")
        X = X * sr

    # 3. Isolated random 2D spikes (e.g. Kimi-K3 down_proj 93.9% isolated spikes)
    if isolated_spike_ratio > 0.0:
        base_rms = float(safe_rms(X).item())
        mag = max(base_rms, 1e-12) * float(isolated_spike_mult)
        n_per_e = max(1, int(round(M * C * isolated_spike_ratio)))
        n_per_e = min(n_per_e, M * C)
        for e in range(E):
            flat_e = X[e].reshape(-1)
            idx = torch.randint(0, M * C, (n_per_e,), generator=gen, device=device)
            jitter = 0.75 + 0.60 * torch.rand((n_per_e,), generator=gen, device=device)
            if isolated_spike_sign == "pos":
                sgn = torch.ones((n_per_e,), device=device, dtype=torch.float32)
            elif isolated_spike_sign == "neg":
                sgn = -torch.ones((n_per_e,), device=device, dtype=torch.float32)
            else:
                sgn = torch.randint(0, 2, (n_per_e,), generator=gen, device=device).float() * 2.0 - 1.0
            flat_e[idx] = sgn * mag * jitter

    # 4. Intra-block Crest Factor spikes along chosen axis
    if block_crest_ratio > 0.0:
        out_tmp = X.squeeze(0) if orig_ndim == 2 else X
        ax = block_crest_axis % out_tmp.ndim
        moved = out_tmp.movedim(ax, -1).contiguous()
        dim_len = moved.shape[-1]
        n_full = dim_len // block_size
        if n_full > 0:
            blks = moved[..., : n_full * block_size].reshape(-1, block_size)
            n_b = blks.shape[0]
            sel = torch.nonzero(torch.rand((n_b,), generator=gen, device=device) < block_crest_ratio, as_tuple=False).reshape(-1)
            if sel.numel() > 0:
                pos = torch.randint(0, block_size, (sel.numel(),), generator=gen, device=device)
                brms = blks[sel].pow(2).mean(dim=-1).sqrt().clamp_min(1e-12)
                signs = torch.randint(0, 2, (sel.numel(),), generator=gen, device=device).float() * 2.0 - 1.0
                blks[sel, pos] = signs * brms * block_crest_mult
                moved[..., : n_full * block_size] = blks.reshape(*moved.shape[:-1], n_full * block_size)
                out_tmp = moved.movedim(-1, ax).contiguous()
                X = out_tmp.unsqueeze(0) if orig_ndim == 2 else out_tmp

    # 4.5 Explicit Token-0 first-row burst calibrated against post-crest active median row RMS
    if row0_mult != 1.0 and M > 1:
        r_rms = safe_rms(X, dim=-1)
        for e in range(E):
            other = r_rms[e, 1:]
            pos = other[other > 1e-12]
            med_r = float(pos.median().item()) if pos.numel() > 0 else float(r_rms[e].median().item())
            cur_r0 = float(r_rms[e, 0].item())
            if med_r > 1e-12 and cur_r0 > 1e-12:
                X[e, 0, :] = X[e, 0, :] * ((med_r * float(row0_mult)) / cur_r0)
            else:
                X[e, 0, :] = X[e, 0, :] * float(row0_mult)

    # 5. Structural & element sparsity masks
    if zero_col_ratio > 0.0:
        n_zc = min(C - 1, max(1, int(round(C * zero_col_ratio)))) if C > 1 else 0
        if n_zc > 0:
            for e in range(E):
                perm = torch.randperm(C, generator=gen, device=device)[:n_zc]
                X[e, :, perm] = 0.0

    if zero_row_ratio > 0.0:
        n_zr = min(M - 1, max(1, int(round(M * zero_row_ratio)))) if M > 1 else 0
        eff_zmode = zero_row_mode or ("tail" if zero_row_contiguous else "scattered")
        X = _apply_zero_rows(
            X,
            n_zr,
            eff_zmode,
            gen,
            protect_row0=(row0_mult > 1.5 or row_scale_mode == "first_row_burst"),
        )

    if elem_zero_ratio > 0.0:
        mask = torch.rand(X.shape, generator=gen, device=device) < elem_zero_ratio
        X = X.masked_fill(mask, 0.0)

    return X.squeeze(0) if orig_ndim == 2 else X


def inject_outliers(
    x: torch.Tensor,
    gen: torch.Generator,
    outlier_mode: str = "none",
    outlier_ratio: float = 0.001,
    outlier_count: Optional[int] = None,
    outlier_mult: float = 15.0,
    outlier_abs: Optional[float] = None,
    outlier_sign: str = "both",
    block_size: int = 32,
    axis: int = -1,
) -> torch.Tensor:
    """Inject controllable outliers by element, row, column, or block position."""
    if outlier_mode == "none":
        return x
    out = x.float().clone()
    device = out.device
    base_rms = float(out.pow(2).mean().sqrt().item())
    mag = float(outlier_abs) if outlier_abs is not None else max(base_rms, 1e-6) * float(outlier_mult)

    def _signs(n: int) -> torch.Tensor:
        if outlier_sign == "pos":
            return torch.ones((n,), device=device, dtype=torch.float32)
        if outlier_sign == "neg":
            return -torch.ones((n,), device=device, dtype=torch.float32)
        return torch.randint(0, 2, (n,), generator=gen, device=device).float() * 2.0 - 1.0

    if outlier_mode == "element":
        flat = out.reshape(-1)
        n_tot = flat.numel()
        k = int(outlier_count) if outlier_count is not None else max(1, int(round(n_tot * outlier_ratio)))
        k = min(k, n_tot)
        idx = torch.randint(0, n_tot, (k,), generator=gen, device=device)
        jitter = 0.8 + 0.4 * torch.rand((k,), generator=gen, device=device)
        flat[idx] = _signs(k) * mag * jitter
        return flat.reshape(out.shape)

    if outlier_mode in ("row", "col") and out.ndim >= 2:
        dim = -2 if outlier_mode == "row" else -1
        L = out.shape[dim]
        k = int(outlier_count) if outlier_count is not None else max(1, int(round(L * outlier_ratio)))
        k = min(k, L)
        idx = torch.randperm(L, generator=gen, device=device)[:k]
        moved = out.movedim(dim, 0)
        if outlier_abs is not None:
            s = _signs(k).view(k, *([1] * (moved.ndim - 1)))
            moved[idx] = s * mag + torch.randn_like(moved[idx]) * (0.05 * mag)
        else:
            if outlier_sign == "pos":
                moved[idx] = moved[idx].abs() * outlier_mult
            elif outlier_sign == "neg":
                moved[idx] = -moved[idx].abs() * outlier_mult
            else:
                moved[idx] = moved[idx] * outlier_mult
        return moved.movedim(0, dim).contiguous()

    if outlier_mode in ("block_head", "block_random"):
        ax = axis % out.ndim
        moved = out.movedim(ax, -1).contiguous()
        n_full = moved.shape[-1] // block_size
        if n_full > 0:
            blks = moved[..., : n_full * block_size].reshape(-1, block_size)
            n_b = blks.shape[0]
            k = int(outlier_count) if outlier_count is not None else max(1, int(round(n_b * outlier_ratio)))
            k = min(k, n_b)
            sel = torch.randperm(n_b, generator=gen, device=device)[:k]
            pos = (
                torch.zeros((k,), dtype=torch.long, device=device)
                if outlier_mode == "block_head"
                else torch.randint(0, block_size, (k,), generator=gen, device=device)
            )
            jitter = 0.85 + 0.3 * torch.rand((k,), generator=gen, device=device)
            blks[sel, pos] = _signs(k) * mag * jitter
            moved[..., : n_full * block_size] = blks.reshape(*moved.shape[:-1], n_full * block_size)
            return moved.movedim(-1, ax).contiguous()
        return out

    raise ValueError(f"Unknown outlier_mode: {outlier_mode}")


class OperandGenerator:
    """Unified profile-driven, parametric, preset, and BF16/MXFP8 stress operand generator."""

    def __init__(self, profile_path: Optional[str] = None):
        self.profile_path = profile_path
        if profile_path is not None and os.path.isfile(profile_path):
            with open(profile_path, "r", encoding="utf-8") as f:
                self.db: Dict[str, Any] = json.load(f)
        else:
            self.db = {}
        self.default_scale_rule: str = self.db.get("detected_scale_rule", "ocp_floor")
        self.agg: Dict[str, Dict[str, Any]] = self.db.get("aggregated_profiles", {})
        self.layer_rank_all: Dict[str, Dict[str, Any]] = self.db.get("layer_rank_all_profiles", {})
        self.per_layer: Dict[str, Dict[str, Any]] = self.db.get("per_layer_profiles", {})
        self.module_coupling: Dict[str, Dict[str, float]] = self.db.get("module_coupling", {})

    def lookup_module_coupling(
        self,
        profile_key: Optional[str] = None,
        module: Optional[str] = None,
    ) -> Optional[Dict[str, float]]:
        """Look up recorded ``{'gamma_fwd': ..., 'gamma_dgrad': ...}`` for a profile key or module name."""
        if not self.module_coupling:
            return None
        if profile_key:
            parts = [p for p in str(profile_key).split("|") if not p.startswith("rank_")]
            if len(parts) >= 4:
                exact_k = "|".join(parts[:4])
                if exact_k in self.module_coupling:
                    return self.module_coupling[exact_k]
                agg_k = "|".join([parts[0], parts[1], "layer_all", parts[3]])
                if agg_k in self.module_coupling:
                    return self.module_coupling[agg_k]
                mod_name = parts[3]
                for k, v in sorted(self.module_coupling.items()):
                    if k.endswith(f"|{mod_name}"):
                        return v
        if module:
            for k, v in sorted(self.module_coupling.items()):
                if "|layer_all|" in k and k.endswith(f"|{module}"):
                    return v
            for k, v in sorted(self.module_coupling.items()):
                if k.endswith(f"|{module}"):
                    return v
        return None

    def list_keys(self, include_per_layer: bool = False, include_layer_rank_all: bool = False) -> List[str]:
        keys = sorted(self.agg.keys())
        if include_layer_rank_all:
            keys += sorted(self.layer_rank_all.keys())
        if include_per_layer:
            keys += sorted(self.per_layer.keys())
        return keys

    def get_profile(self, key: str, seed: int = 42, key_filter: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
        if key == "random":
            pool = sorted(self.agg.keys()) or sorted(self.per_layer.keys())
            if key_filter:
                pool = [k for k in pool if key_filter in k]
            if not pool:
                raise KeyError(f"No profile keys available for random sampling (filter={key_filter!r})")
            g = torch.Generator(device="cpu").manual_seed(seed)
            pick = pool[int(torch.randint(0, len(pool), (1,), generator=g).item())]
            return pick, self.agg.get(pick) or self.per_layer[pick]

        for store in (self.agg, self.layer_rank_all, self.per_layer):
            if key in store:
                return key, store[key]
        all_keys = list(self.agg.keys()) + list(self.layer_rank_all.keys()) + list(self.per_layer.keys())
        matches = [k for k in all_keys if key in k]
        if len(matches) == 1:
            m = matches[0]
            return m, self.agg.get(m) or self.layer_rank_all.get(m) or self.per_layer[m]
        raise KeyError(f"Profile key '{key}' not found. Matches={matches[:8]}")

    @staticmethod
    def _sample_two_level_scale(
        E: int,
        L: int,
        q_grid: List[float],
        spec: Dict[str, Any],
        gen: torch.Generator,
        device: str | torch.device,
    ) -> torch.Tensor:
        bs = int(spec.get("block_size", 32))
        n_blk = math.ceil(L / bs)
        log_blk = sample_empirical_cdf((E, n_blk), q_grid, spec["block_quantiles"], generator=gen, device=device)
        log_loc = sample_empirical_cdf((E, L), q_grid, spec["local_quantiles"], generator=gen, device=device)
        log_s = log_blk.repeat_interleave(bs, dim=-1)[:, :L] + log_loc
        return torch.exp(log_s.clamp(-35.0, 35.0))

    @staticmethod
    def _synthesize_moe_group_ends(
        M: int,
        moe_prof: Optional[Dict[str, Any]],
        q_grid: List[float],
        seed: int,
        stress_unaligned: bool = False,
        num_groups: Optional[int] = None,
    ) -> Tuple[List[int], int]:
        cpu_gen = torch.Generator(device="cpu")
        cpu_gen.manual_seed(seed + 1009)
        G = num_groups or (int(moe_prof["num_groups"]) if moe_prof else 4)
        if stress_unaligned:
            pattern = [0, 1, 31, 33, 63, 65, 32, 64, 95, 129]
            raw = [pattern[i % len(pattern)] for i in range(G)]
            cap_tail = min(max(17, M // 20), max(0, M - sum(raw)))
            if sum(raw) + cap_tail > M:
                scale = max(M - 17, 1) / max(sum(raw), 1)
                raw = [max(0, int(round(v * scale))) for v in raw]
                raw = [v if (v == 0 or v % 32 != 0) else max(1, v - 1) for v in raw]
            else:
                rem = M - cap_tail - sum(raw)
                if rem > 0:
                    raw[-1] += rem
                    if raw[-1] % 32 == 0 and raw[-1] > 1:
                        raw[-1] -= 1
                        cap_tail += 1
        else:
            if moe_prof and "pooled_group_lengths_quantiles" in moe_prof:
                sampled = sample_empirical_cdf(
                    (G,), q_grid, moe_prof["pooled_group_lengths_quantiles"], generator=cpu_gen, device="cpu"
                )
                raw_w = sampled.clamp_min(0.0).tolist()
                cap_tail = int(round(moe_prof.get("mean_capacity_tail", 0.0)))
                cap_tail = min(max(cap_tail, 0), M // 4)
            elif moe_prof and "group_lengths" in moe_prof:
                raw_w = [float(v) for v in moe_prof["group_lengths"][:G]]
                while len(raw_w) < G:
                    raw_w.append(raw_w[-1] if raw_w else float(M / G))
                cap_tail = min(int(moe_prof.get("capacity_tail", 0)), M // 4)
            else:
                raw_w = torch.rand((G,), generator=cpu_gen).pow(2).tolist()
                cap_tail = 0

            active_budget = max(M - cap_tail, 1)
            tot_w = sum(raw_w)
            raw = [active_budget // G] * G if tot_w <= 0 else [int(round(w / tot_w * active_budget)) for w in raw_w]
            diff = active_budget - sum(raw)
            if G > 0:
                raw[-1] = max(0, raw[-1] + diff)

        ends: List[int] = []
        acc = 0
        for length in raw:
            acc = min(M, acc + max(0, length))
            ends.append(acc)
        return ends, M - (ends[-1] if ends else 0)

    @staticmethod
    def _apply_stress(
        x: torch.Tensor,
        stress_kind: str,
        axis: int,
        fp8_dtype_name: str,
        gen: torch.Generator,
        block_size: int = 32,
        stress_fraction: float = 0.5,
    ) -> torch.Tensor:
        """Inject targeted BF16 or MXFP8 hardware boundary stress patterns along ``axis``."""
        x = x.float().clone()
        spec = FP8_SPECS[fp8_dtype_name]
        ax = axis % x.ndim
        moved = x.movedim(ax, -1).contiguous()
        orig_moved_shape = moved.shape
        dim_len = moved.shape[-1]
        n_full = dim_len // block_size
        if n_full == 0:
            return x

        blocks = moved[..., : n_full * block_size].reshape(-1, block_size)
        n_blk = blocks.shape[0]
        sel_mask = torch.rand((n_blk,), generator=gen, device=x.device) < stress_fraction
        sel_idx = torch.nonzero(sel_mask, as_tuple=False).reshape(-1)
        if sel_idx.numel() == 0:
            sel_idx = torch.arange(min(n_blk, 8), device=x.device)

        if stress_kind == "bf16_edge":
            # 4 BF16 corner quarters: subnormals (2^-133..2^-127), min normal (2^-126),
            # exact RNE tie midpoints (1.0 + (2k+1)*2^-8), and high dynamic range (1e18..1e35)
            k = sel_idx.numel()
            q0, q1, q2 = k // 4, k // 2, (3 * k) // 4
            signs_all = lambda n: torch.randint(0, 2, (n, block_size), generator=gen, device=x.device).float() * 2.0 - 1.0  # noqa: E731
            if q0 > 0:
                # BF16 subnormals: multiples of 2^-133 in [1, 127]
                mults = torch.randint(1, 128, (q0, block_size), generator=gen, device=x.device).float()
                blocks[sel_idx[:q0]] = signs_all(q0) * mults * BF16_MIN_SUBNORMAL
            if q1 > q0:
                # Around BF16 min normal 2^-126 (just below and just above)
                fac = 0.5 + torch.rand((q1 - q0, block_size), generator=gen, device=x.device) * 1.5
                blocks[sel_idx[q0:q1]] = signs_all(q1 - q0) * fac * BF16_MIN_NORMAL
            if q2 > q1:
                # Exact BF16 RNE tie-to-even midpoints at various exponents
                exps = torch.randint(-12, 12, (q2 - q1, block_size), generator=gen, device=x.device).float()
                mant_even = torch.randint(0, 128, (q2 - q1, block_size), generator=gen, device=x.device).float()
                # Midpoint between mant_even and mant_even+1 in 7-bit mantissa = +0.5 ULP = +2^-8
                blocks[sel_idx[q1:q2]] = signs_all(q2 - q1) * torch.exp2(exps) * (1.0 + (mant_even + 0.5) * (2.0 ** -7))
            if k > q2:
                # High dynamic range finite BF16 values (safe from Inf but stressing exponent range)
                hi_exps = torch.randint(30, 115, (k - q2, block_size), generator=gen, device=x.device).float()
                blocks[sel_idx[q2:]] = signs_all(k - q2) * torch.exp2(hi_exps) * (
                    1.0 + torch.rand((k - q2, block_size), generator=gen, device=x.device) * 0.9
                )

        elif stress_kind == "e8m0_boundary":
            sub = blocks[sel_idx]
            zero_blk = sub.abs().amax(dim=-1, keepdim=True) == 0
            if bool(zero_blk.any()):
                sub = torch.where(zero_blk, torch.randn_like(sub), sub)
            bmax = sub.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
            exps = torch.floor(torch.log2(bmax))
            base_mult = torch.where(
                torch.arange(sel_idx.numel(), device=x.device).unsqueeze(-1) % 2 == 0,
                torch.full_like(exps, spec["max_val"] / (2.0 ** spec["max_exp"])),
                torch.ones_like(exps),
            )
            eps_choices = torch.tensor([-1e-2, -1e-3, -1e-4, 0.0, 1e-4, 1e-3, 1e-2], device=x.device)
            pick = torch.randint(0, eps_choices.numel(), (sel_idx.numel(), 1), generator=gen, device=x.device)
            target_max = torch.exp2(exps) * base_mult * (1.0 + eps_choices[pick])
            blocks[sel_idx] = sub * (target_max / bmax)

        elif stress_kind == "high_crest":
            sub = blocks[sel_idx]
            pos = torch.randint(0, block_size, (sel_idx.numel(),), generator=gen, device=x.device)
            boost = torch.exp2(torch.empty((sel_idx.numel(),), device=x.device).uniform_(6.0, 10.0, generator=gen))
            brms = sub.pow(2).mean(dim=-1).sqrt().clamp_min(1e-6)
            sub = sub * 0.05
            signs = torch.randint(0, 2, (sel_idx.numel(),), generator=gen, device=x.device).float() * 2.0 - 1.0
            sub[torch.arange(sel_idx.numel(), device=x.device), pos] = signs * brms * boost
            blocks[sel_idx] = sub

        elif stress_kind == "zero_and_subnormal":
            k = sel_idx.numel()
            q0, q1, q2 = k // 4, k // 2, (3 * k) // 4
            blocks[sel_idx[:q0]] = 0.0
            blocks[sel_idx[q0:q1]] = torch.randn((q1 - q0, block_size), generator=gen, device=x.device) * (2.0 ** -125)
            sub2 = torch.randn((q2 - q1, block_size), generator=gen, device=x.device) * (2.0 ** -8)
            sub2[:, 0] = 256.0
            blocks[sel_idx[q1:q2]] = sub2
            sub3 = blocks[sel_idx[q2:]]
            if sub3.numel() > 0:
                bmax = sub3.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
                scale = torch.exp2(torch.floor(torch.log2(bmax)) - spec["max_exp"])
                blocks[sel_idx[q2:]] = torch.sign(sub3) * spec["max_val"] * scale

        elif stress_kind == "moe_unaligned_groups":
            pass
        else:
            raise ValueError(f"Unknown stress_kind: {stress_kind}")

        moved[..., : n_full * block_size] = blocks.reshape(*orig_moved_shape[:-1], n_full * block_size)
        return moved.movedim(-1, ax).contiguous()

    def _finalize_bundle(
        self,
        out: torch.Tensor,
        key: str,
        mode: str,
        dtype: str,
        pack_mxfp8: bool,
        quant_axis: int,
        fp8_dtype: str,
        scale_rule: str,
        group_ends: Optional[List[int]],
        capacity_tail: int,
    ) -> Dict[str, Any]:
        torch_dt = getattr(torch, dtype)
        tensor_out = out.to(torch_dt).contiguous()
        group_list_t = (
            torch.tensor(group_ends, dtype=torch.int64, device=tensor_out.device) if group_ends is not None else None
        )
        result: Dict[str, Any] = {
            "key": key,
            "mode": mode,
            "dtype": dtype,
            "shape": list(tensor_out.shape),
            "tensor": tensor_out,
            "group_ends": group_ends,
            "group_list": group_list_t,
            "capacity_tail": capacity_tail,
        }
        if pack_mxfp8:
            use_grouped = (group_ends is not None) and (quant_axis % tensor_out.ndim == 0) and (tensor_out.ndim == 2)
            packed = pack_ascend_mxfp8(
                tensor_out,
                axis=quant_axis,
                fp8_dtype_name=fp8_dtype,
                block_size=32,
                scale_rule=scale_rule,
                group_ends=group_ends if use_grouped else None,
            )
            result["mxfp8"] = {
                "axis": quant_axis % tensor_out.ndim,
                "fp8_dtype": fp8_dtype,
                "scale_rule": scale_rule,
                "grouped": use_grouped,
                "payload_u8": packed["payload_u8"],
                "scale_u8": packed["scale_u8"],
                "dequantized": packed["dequantized"],
                "clipped_rate": packed["clipped_rate"],
            }
        return result

    def generate_parametric(
        self,
        shape: Tuple[int, ...] = (512, 2048),
        dist: str = "normal",
        dtype: str = "bfloat16",
        seed: int = 42,
        device: str = "cpu",
        mean: float = 0.0,
        std: float = 1.0,
        rms: Optional[float] = None,
        low: float = -1.0,
        high: float = 1.0,
        df: float = 3.0,
        skew: float = 0.0,
        bimodal_sep: float = 2.0,
        sparsity: float = 0.5,
        col_scale_mode: str = "none",
        col_scale_sigma: float = 0.4,
        col_outlier_ratio: float = 0.02,
        col_outlier_mult: float = 10.0,
        col_bias_std: float = 0.0,
        col_dc_ratio: float = 0.0,
        col_dc_strength: float = 0.92,
        col_dc_sign: str = "both",
        periodic_col_stride: Optional[int] = None,
        periodic_col_offsets: Optional[Sequence[int]] = None,
        periodic_col_mult: float = 4.0,
        twin_col_corr: float = 0.0,
        row_scale_mode: str = "none",
        row_scale_sigma: float = 0.4,
        row_outlier_ratio: float = 0.02,
        row_outlier_mult: float = 10.0,
        row0_mult: float = 1.0,
        zero_row_ratio: float = 0.0,
        zero_row_contiguous: bool = True,
        zero_row_mode: Optional[str] = None,
        zero_col_ratio: float = 0.0,
        elem_zero_ratio: float = 0.0,
        block_crest_ratio: float = 0.0,
        block_crest_mult: float = 12.0,
        block_crest_axis: int = -1,
        isolated_spike_ratio: float = 0.0,
        isolated_spike_mult: float = 10.0,
        isolated_spike_sign: str = "both",
        outlier_mode: str = "none",
        outlier_ratio: float = 0.001,
        outlier_count: Optional[int] = None,
        outlier_mult: float = 15.0,
        outlier_abs: Optional[float] = None,
        outlier_sign: str = "both",
        with_moe_groups: bool = False,
        num_groups: int = 4,
        pack_mxfp8: bool = False,
        quant_axis: int = -1,
        fp8_dtype: str = "float8_e4m3fn",
        scale_rule: str = "ocp_floor",
        label: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate a custom parametric tensor with directional, architectural, and controllable outlier features."""
        device = normalize_device(device)
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

        out = _sample_base_distribution(
            shape=shape,
            dist=dist,
            gen=gen,
            device=device,
            mean=mean,
            std=std,
            rms=rms,
            low=low,
            high=high,
            df=df,
            skew=skew,
            bimodal_sep=bimodal_sep,
            sparsity=sparsity,
        )
        out = _apply_directional_structure(
            out,
            gen=gen,
            col_scale_mode=col_scale_mode,
            col_scale_sigma=col_scale_sigma,
            col_outlier_ratio=col_outlier_ratio,
            col_outlier_mult=col_outlier_mult,
            col_bias_std=col_bias_std,
            col_dc_ratio=col_dc_ratio,
            col_dc_strength=col_dc_strength,
            col_dc_sign=col_dc_sign,
            periodic_col_stride=periodic_col_stride,
            periodic_col_offsets=periodic_col_offsets,
            periodic_col_mult=periodic_col_mult,
            twin_col_corr=twin_col_corr,
            row_scale_mode=row_scale_mode,
            row_scale_sigma=row_scale_sigma,
            row_outlier_ratio=row_outlier_ratio,
            row_outlier_mult=row_outlier_mult,
            row0_mult=row0_mult,
            zero_row_ratio=zero_row_ratio,
            zero_row_contiguous=zero_row_contiguous,
            zero_row_mode=zero_row_mode,
            zero_col_ratio=zero_col_ratio,
            elem_zero_ratio=elem_zero_ratio,
            block_crest_ratio=block_crest_ratio,
            block_crest_mult=block_crest_mult,
            block_crest_axis=block_crest_axis,
            isolated_spike_ratio=isolated_spike_ratio,
            isolated_spike_mult=isolated_spike_mult,
            isolated_spike_sign=isolated_spike_sign,
        )
        if outlier_mode != "none":
            zr_mask = (out.abs().amax(dim=-1, keepdim=True) == 0) if (zero_row_ratio > 0.0 and out.ndim >= 2) else None
            zc_mask = (out.abs().amax(dim=-2, keepdim=True) == 0) if (zero_col_ratio > 0.0 and out.ndim >= 2) else None
            out = inject_outliers(
                out,
                gen=gen,
                outlier_mode=outlier_mode,
                outlier_ratio=outlier_ratio,
                outlier_count=outlier_count,
                outlier_mult=outlier_mult,
                outlier_abs=outlier_abs,
                outlier_sign=outlier_sign,
                axis=quant_axis,
            )
            if zr_mask is not None:
                out = out.masked_fill(zr_mask, 0.0)
            if zc_mask is not None:
                out = out.masked_fill(zc_mask, 0.0)

        group_ends: Optional[List[int]] = None
        capacity_tail = 0
        if with_moe_groups and out.ndim == 2:
            group_ends, capacity_tail = self._synthesize_moe_group_ends(
                M=out.shape[0], moe_prof=None, q_grid=Q_GRID_STRUCT, seed=seed, stress_unaligned=False, num_groups=num_groups
            )
            if group_ends and group_ends[-1] < out.shape[0]:
                out[group_ends[-1] :] = 0.0

        return self._finalize_bundle(
            out=out,
            key=label or f"parametric|{dist}",
            mode="parametric",
            dtype=dtype,
            pack_mxfp8=pack_mxfp8,
            quant_axis=quant_axis,
            fp8_dtype=fp8_dtype,
            scale_rule=scale_rule,
            group_ends=group_ends,
            capacity_tail=capacity_tail,
        )

    def generate_standalone_stress(
        self,
        shape: Tuple[int, ...] = (512, 2048),
        dtype: str = "bfloat16",
        seed: int = 42,
        device: str = "cpu",
        stress_kind: str = "e8m0_boundary",
        stress_fraction: float = 0.5,
        pack_mxfp8: bool = False,
        quant_axis: int = -1,
        fp8_dtype: str = "float8_e4m3fn",
        scale_rule: str = "ocp_floor",
        num_groups: int = 4,
    ) -> Dict[str, Any]:
        """Generate standalone BF16 or MXFP8 boundary stress tensors without requiring ``profiles.json``."""
        device = normalize_device(device)
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        out = torch.randn(shape, generator=gen, device=device, dtype=torch.float32)

        group_ends: Optional[List[int]] = None
        capacity_tail = 0
        if stress_kind == "moe_unaligned_groups" and out.ndim == 2:
            group_ends, capacity_tail = self._synthesize_moe_group_ends(
                M=out.shape[0],
                moe_prof=None,
                q_grid=Q_GRID_STRUCT,
                seed=seed,
                stress_unaligned=True,
                num_groups=num_groups,
            )
            if group_ends and group_ends[-1] < out.shape[0]:
                out[group_ends[-1] :] = 0.0

        out = self._apply_stress(
            out,
            stress_kind=stress_kind,
            axis=quant_axis,
            fp8_dtype_name=fp8_dtype,
            gen=gen,
            stress_fraction=stress_fraction,
        )
        if group_ends and group_ends[-1] < out.shape[0]:
            out[group_ends[-1] :] = 0.0

        return self._finalize_bundle(
            out=out,
            key=f"stress|{stress_kind}",
            mode="stress",
            dtype=dtype,
            pack_mxfp8=pack_mxfp8,
            quant_axis=quant_axis,
            fp8_dtype=fp8_dtype,
            scale_rule=scale_rule,
            group_ends=group_ends,
            capacity_tail=capacity_tail,
        )

    def generate(
        self,
        key: str,
        shape: Optional[Tuple[int, ...]] = None,
        dtype: str = "bfloat16",
        seed: int = 42,
        device: str = "cpu",
        mode: str = "realistic",
        key_filter: Optional[str] = None,
        stress_kind: str = "e8m0_boundary",
        stress_fraction: float = 0.5,
        scale_mult: float = 1.0,
        mean_shift: float = 0.0,
        outlier_scale: float = 1.0,
        calibrate_marginal: bool = True,
        preserve_fp8_grid: Optional[bool] = None,
        pack_mxfp8: bool = False,
        quant_axis: Optional[int] = None,
        fp8_dtype: str = "float8_e4m3fn",
        scale_rule: Optional[str] = None,
        with_moe_groups: Optional[bool] = None,
        # Optional post-profile directional / architectural / outlier customization
        col_scale_mode: str = "none",
        col_scale_sigma: float = 0.4,
        col_outlier_ratio: float = 0.02,
        col_outlier_mult: float = 10.0,
        col_bias_std: float = 0.0,
        col_dc_ratio: float = 0.0,
        col_dc_strength: float = 0.92,
        col_dc_sign: str = "both",
        periodic_col_stride: Optional[int] = None,
        periodic_col_offsets: Optional[Sequence[int]] = None,
        periodic_col_mult: float = 4.0,
        twin_col_corr: float = 0.0,
        row_scale_mode: str = "none",
        row_scale_sigma: float = 0.4,
        row_outlier_ratio: float = 0.02,
        row_outlier_mult: float = 10.0,
        row0_mult: float = 1.0,
        zero_row_ratio: float = 0.0,
        zero_row_contiguous: bool = True,
        zero_row_mode: Optional[str] = None,
        zero_col_ratio: float = 0.0,
        elem_zero_ratio: float = 0.0,
        block_crest_ratio: float = 0.0,
        block_crest_mult: float = 12.0,
        block_crest_axis: int = -1,
        isolated_spike_ratio: float = 0.0,
        isolated_spike_mult: float = 10.0,
        isolated_spike_sign: str = "both",
        outlier_mode: str = "none",
        outlier_ratio: float = 0.001,
        outlier_count: Optional[int] = None,
        outlier_mult: float = 15.0,
        outlier_abs: Optional[float] = None,
        outlier_sign: str = "both",
    ) -> Dict[str, Any]:
        """Generate a profile-driven synthetic tensor (DeepSeek / Qwen / Kimi / any profiled model) with 2D spatial fidelity."""
        device = normalize_device(device)
        resolved_key, prof = self.get_profile(key, seed=seed, key_filter=key_filter)
        gm = prof["generative_model"]
        sm = gm.get("spatial_model") or {}
        target_shape = tuple(shape) if shape is not None else tuple(prof["canonical_shape"])
        if len(target_shape) == 1:
            E, M, C = 1, 1, target_shape[0]
        elif len(target_shape) == 2:
            E, M, C = 1, target_shape[0], target_shape[1]
        elif len(target_shape) == 3:
            E, M, C = target_shape
        else:
            raise ValueError(f"Expected 1D/2D/3D shape, got {target_shape}")

        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

        q_struct = gm["q_grid_struct"]
        q_core = gm["q_grid_core"]

        s_c = self._sample_two_level_scale(E, C, q_struct, gm["chan_log_scale"], gen, device).unsqueeze(1)

        # Preserve measured RoPE / head-folded periodic column layout from spatial_model
        p_stride = sm.get("periodic_col_stride")
        p_offs = sm.get("periodic_col_offsets") or []
        p_mult = float(sm.get("periodic_col_mult", 1.0))
        if p_stride and p_offs and p_mult > 1.3 and C >= int(p_stride):
            stride_i = int(p_stride)
            off_set = {int(o) % stride_i for o in p_offs}
            p_idx = [c for c in range(C) if (c % stride_i) in off_set]
            if p_idx:
                p_t = torch.tensor(p_idx, dtype=torch.long, device=device)
                sc_med = s_c.median(dim=-1, keepdim=True).values.clamp_min(1e-12)
                s_c[:, :, p_t] = torch.maximum(s_c[:, :, p_t], sc_med * p_mult)

        # Preserve measured SwiGLU +H twin-column scale correlation from spatial_model
        sm_twin = float(sm.get("twin_col_corr", 0.0))
        if sm_twin >= 0.35 and C >= 64 and C % 2 == 0:
            half = C // 2
            rho_t = min(sm_twin, 0.95)
            lf = torch.log(s_c[:, :, :half].clamp_min(1e-12))
            lb = torch.log(s_c[:, :, half:].clamp_min(1e-12))
            zf = (lf - lf.mean(dim=-1, keepdim=True)) / lf.std(dim=-1, keepdim=True).clamp_min(1e-6)
            zb = (lb - lb.mean(dim=-1, keepdim=True)) / lb.std(dim=-1, keepdim=True).clamp_min(1e-6)
            z_mix = rho_t * zf + math.sqrt(max(1.0 - rho_t * rho_t, 0.0)) * zb
            s_c[:, :, half:] = torch.exp((lb.mean(dim=-1, keepdim=True) + lb.std(dim=-1, keepdim=True) * z_mix).clamp(-35.0, 35.0))

        b_c_norm = sample_empirical_cdf((E, 1, C), q_struct, gm["chan_norm_bias_quantiles"], generator=gen, device=device)

        # Preserve strong same-sign DC bias on hot columns (e.g. DeepSeek attn.wq_b)
        dc_ratio = float(sm.get("dc_col_ratio", 0.0))
        dc_str = float(sm.get("dc_col_mean_strength", 0.0))
        if dc_ratio > 1e-4 and dc_str >= 0.75 and M > 1:
            rho_dc = min(dc_str, 0.97)
            target_bnorm = rho_dc / math.sqrt(max(1.0 - rho_dc * rho_dc, 0.05))
            pos_p = float(sm.get("dc_col_pos_prob", 0.5))
            k_dc = min(C, max(1, int(round(C * dc_ratio))))
            for e in range(E):
                top_dc = torch.topk(s_c[e, 0], k=k_dc).indices
                sgn = torch.where(
                    torch.rand((k_dc,), generator=gen, device=device) < pos_p,
                    torch.ones((k_dc,), device=device),
                    -torch.ones((k_dc,), device=device),
                )
                cur_abs = b_c_norm[e, 0, top_dc].abs()
                b_c_norm[e, 0, top_dc] = sgn * torch.maximum(cur_abs, torch.full_like(cur_abs, target_bnorm))

        b_c = b_c_norm * s_c

        s_r = self._sample_two_level_scale(E, M, q_struct, gm["row_log_scale"], gen, device).unsqueeze(-1)
        r0_ratio = float(gm.get("row0_scale_ratio", 1.0))
        if E == 1 and M > 1 and r0_ratio > 2.0:
            s_r[0, 0, 0] = s_r[0, :, 0].median() * r0_ratio

        Z = sample_empirical_cdf((E, M, C), q_core, gm["z_core_quantiles"], generator=gen, device=device)
        X = (Z * s_r) * s_c + b_c

        if calibrate_marginal and "global_core_quantiles" in gm and len(gm["global_core_quantiles"]) == len(q_core):
            X = align_marginal_quantiles(X, q_core, gm["global_core_quantiles"])

        # Isolated spike tail guard (ensures Kimi-K3 / DeepSeek down_proj isolated spikes survive across averaged profiles)
        iso_pct = float(sm.get("isolated_point_pct", 0.0))
        iso_rate = float(sm.get("isolated_spike_rate", 0.0))
        iso_q = sm.get("isolated_spike_abs_over_rms_q") or []
        if iso_pct >= 50.0 and iso_rate > 0.0 and len(iso_q) >= 5 and iso_q[4] > 0.0:
            cur_rms = float(safe_rms(X).item())
            cur_max_ratio = float(X.abs().max().item()) / max(cur_rms, 1e-12)
            if cur_rms > 0.0 and cur_max_ratio < 0.70 * float(iso_q[4]):
                n_iso = min(M * C, max(1, int(round(M * C * iso_rate))))
                p_pos = float(sm.get("isolated_spike_pos_prob", 0.5))
                iso_probs = [0.1, 0.25, 0.5, 0.75, 0.95]
                for e in range(E):
                    flat_e = X[e].reshape(-1)
                    idx = torch.randint(0, M * C, (n_iso,), generator=gen, device=device)
                    mags = sample_empirical_cdf((n_iso,), iso_probs, [float(v) for v in iso_q], generator=gen, device=device)
                    sgn = torch.where(
                        torch.rand((n_iso,), generator=gen, device=device) < p_pos,
                        torch.ones((n_iso,), device=device),
                        -torch.ones((n_iso,), device=device),
                    )
                    flat_e[idx] = sgn * mags * cur_rms

        if scale_mult != 1.0:
            X = X * float(scale_mult)
        if mean_shift != 0.0:
            X = X + float(mean_shift)
        if outlier_scale != 1.0:
            x_rms = safe_rms(X).clamp_min(1e-12)
            X = torch.where(X.abs() > 3.0 * x_rms, X * outlier_scale, X)

        z_col = float(gm.get("zero_col_ratio", 0.0))
        if z_col > 1e-4:
            n_zc = max(1, int(round(C * z_col)))
            for e in range(E):
                perm = torch.randperm(C, generator=gen, device=device)[:n_zc]
                X[e, :, perm] = 0.0

        z_row = float(gm.get("zero_row_ratio", 0.0))
        z_row_contig = float(gm.get("zero_row_contiguous_ratio", 0.0))
        if z_row > 1e-4:
            n_zr = min(M - 1, max(1, int(round(M * z_row)))) if M > 1 else 0
            if n_zr > 0:
                sm_zloc = str(sm.get("zero_row_location", ""))
                if sm_zloc in ("tail_concentrated", "head_concentrated", "contiguous_bands", "scattered"):
                    zmode = sm_zloc
                else:
                    zmode = "tail" if z_row_contig > 0.7 else "scattered"
                X = _apply_zero_rows(X, n_zr, zmode, gen, protect_row0=(r0_ratio > 2.0))

        z_elem_act = float(gm.get("exact_zero_ratio_active", gm.get("exact_zero_ratio", 0.0)))
        if z_elem_act > 0.01:
            active_mask = X.abs().amax(dim=-1, keepdim=True) > 0
            cur_z = float(((X == 0) & active_mask).float().sum().item() / max(float(active_mask.float().sum().item()) * C, 1.0))
            if z_elem_act > cur_z:
                p_drop = (z_elem_act - cur_z) / max(1.0 - cur_z, 1e-6)
                mask = (torch.rand(X.shape, generator=gen, device=device) < p_drop) & active_mask
                X = X.masked_fill(mask, 0.0)

        out = X.reshape(target_shape)

        # Optional directional / architectural / outlier overlays requested on top of real profile
        if any(
            [
                col_scale_mode != "none",
                col_bias_std > 0.0,
                col_dc_ratio > 0.0,
                periodic_col_stride is not None,
                twin_col_corr > 0.0,
                row_scale_mode != "none",
                row0_mult != 1.0,
                zero_row_ratio > 0.0,
                zero_col_ratio > 0.0,
                elem_zero_ratio > 0.0,
                block_crest_ratio > 0.0,
                isolated_spike_ratio > 0.0,
            ]
        ):
            out = _apply_directional_structure(
                out,
                gen=gen,
                col_scale_mode=col_scale_mode,
                col_scale_sigma=col_scale_sigma,
                col_outlier_ratio=col_outlier_ratio,
                col_outlier_mult=col_outlier_mult,
                col_bias_std=col_bias_std,
                col_dc_ratio=col_dc_ratio,
                col_dc_strength=col_dc_strength,
                col_dc_sign=col_dc_sign,
                periodic_col_stride=periodic_col_stride,
                periodic_col_offsets=periodic_col_offsets,
                periodic_col_mult=periodic_col_mult,
                twin_col_corr=twin_col_corr,
                row_scale_mode=row_scale_mode,
                row_scale_sigma=row_scale_sigma,
                row_outlier_ratio=row_outlier_ratio,
                row_outlier_mult=row_outlier_mult,
                row0_mult=row0_mult,
                zero_row_ratio=zero_row_ratio,
                zero_row_contiguous=zero_row_contiguous,
                zero_row_mode=zero_row_mode,
                zero_col_ratio=zero_col_ratio,
                elem_zero_ratio=elem_zero_ratio,
                block_crest_ratio=block_crest_ratio,
                block_crest_mult=block_crest_mult,
                block_crest_axis=block_crest_axis,
                isolated_spike_ratio=isolated_spike_ratio,
                isolated_spike_mult=isolated_spike_mult,
                isolated_spike_sign=isolated_spike_sign,
            )

        eff_axis = quant_axis if quant_axis is not None else -1
        if outlier_mode != "none":
            zr_mask = (out.abs().amax(dim=-1, keepdim=True) == 0) if ((z_row > 1e-4 or zero_row_ratio > 0.0) and out.ndim >= 2) else None
            zc_mask = (out.abs().amax(dim=-2, keepdim=True) == 0) if ((z_col > 1e-4 or zero_col_ratio > 0.0) and out.ndim >= 2) else None
            out = inject_outliers(
                out,
                gen=gen,
                outlier_mode=outlier_mode,
                outlier_ratio=outlier_ratio,
                outlier_count=outlier_count,
                outlier_mult=outlier_mult,
                outlier_abs=outlier_abs,
                outlier_sign=outlier_sign,
                axis=eff_axis,
            )
            if zr_mask is not None:
                out = out.masked_fill(zr_mask, 0.0)
            if zc_mask is not None:
                out = out.masked_fill(zc_mask, 0.0)

        use_moe = with_moe_groups if with_moe_groups is not None else (prof.get("moe") is not None and out.ndim == 2)
        group_ends: Optional[List[int]] = None
        capacity_tail = 0
        if use_moe and out.ndim == 2:
            group_ends, capacity_tail = self._synthesize_moe_group_ends(
                M=out.shape[0],
                moe_prof=prof.get("moe"),
                q_grid=q_struct,
                seed=seed,
                stress_unaligned=(mode == "stress" and stress_kind == "moe_unaligned_groups"),
            )
            if group_ends and group_ends[-1] < out.shape[0]:
                out[group_ends[-1] :] = 0.0

        if mode == "stress":
            out = self._apply_stress(
                out,
                stress_kind=stress_kind,
                axis=eff_axis,
                fp8_dtype_name=fp8_dtype,
                gen=gen,
                stress_fraction=stress_fraction,
            )
            if group_ends and group_ends[-1] < out.shape[0]:
                out[group_ends[-1] :] = 0.0

        grid_info = prof.get("fp8_grid_init") or {}
        do_grid = preserve_fp8_grid if preserve_fp8_grid is not None else bool(grid_info.get("enabled", False))
        if do_grid and mode in ("realistic", "profile") and out.numel() > 0:
            out = self._apply_fp8_grid_snap(
                out,
                prof=prof,
                dtype=dtype,
                fp8_dtype=fp8_dtype,
                gen=gen,
            )

        rule = scale_rule or prof.get("sim_scale_rule") or self.default_scale_rule
        return self._finalize_bundle(
            out=out,
            key=resolved_key,
            mode=mode,
            dtype=dtype,
            pack_mxfp8=pack_mxfp8,
            quant_axis=eff_axis,
            fp8_dtype=fp8_dtype,
            scale_rule=rule,
            group_ends=group_ends,
            capacity_tail=capacity_tail,
        )

    def resolve_triplet_profile_keys(
        self,
        module: str,
        precision: Optional[str] = None,
        step: Optional[int | str] = None,
        layer: Optional[int | str] = None,
        rank: Optional[int | str] = None,
    ) -> Dict[str, str]:
        """Find matched ``(activation, weights, activation_grad)`` profile keys for ``module`` in ``profiles.json``."""
        prec_f = str(precision).lower() if precision is not None else None
        step_i: Optional[int] = None
        if step is not None:
            digs = "".join(ch for ch in str(step) if ch.isdigit())
            step_i = int(digs) if digs else None
        layer_s: Optional[str] = None
        layer_i: Optional[int] = None
        if layer is not None:
            layer_s = str(layer)
            digs = "".join(ch for ch in layer_s if ch.isdigit())
            layer_i = int(digs) if digs else None
        rank_i: Optional[int] = None
        if rank is not None:
            digs = "".join(ch for ch in str(rank) if ch.isdigit())
            rank_i = int(digs) if digs else None

        stores = (
            (self.per_layer, self.layer_rank_all, self.agg)
            if (layer is not None or rank is not None)
            else (self.agg, self.layer_rank_all, self.per_layer)
        )

        def _match_store(store: Dict[str, Dict[str, Any]], exact_mod: bool) -> Dict[str, List[Tuple[str, Dict[str, Any]]]]:
            buckets: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {"activation": [], "weights": [], "activation_grad": []}
            for k, p in sorted(store.items()):
                ident = p.get("identity") or {}
                mod = str(ident.get("module", ""))
                if exact_mod:
                    if mod != module:
                        continue
                elif module not in mod and module not in k:
                    continue
                if prec_f is not None and str(ident.get("precision", "")).lower() != prec_f:
                    continue
                if step_i is not None and int(ident.get("step", -1)) != step_i:
                    continue
                if layer_i is not None:
                    lyr = ident.get("layer")
                    if str(lyr) == "all" or int(lyr) != layer_i:
                        continue
                elif layer_s is not None and layer_s != "all" and layer_s not in k:
                    continue
                if rank_i is not None:
                    rk = ident.get("rank")
                    if str(rk) == "all" or int(rk) != rank_i:
                        continue
                op = str(ident.get("operand", ""))
                if op in buckets:
                    buckets[op].append((k, p))
            return buckets

        def _pick(cands: List[Tuple[str, Dict[str, Any]]], pref_roles: Sequence[str]) -> Optional[str]:
            for role in pref_roles:
                for k, p in cands:
                    if str((p.get("identity") or {}).get("consumer_role", "")) == role:
                        return k
            return cands[0][0] if cands else None

        for exact in (True, False):
            for store in stores:
                if not store:
                    continue
                b = _match_store(store, exact_mod=exact)
                kx = _pick(b["activation"], ("forward", "wgrad"))
                kw = _pick(b["weights"], ("forward", "dgrad"))
                kdy = _pick(b["activation_grad"], ("dgrad_and_wgrad", "dgrad", "wgrad"))
                if kx and kw and kdy:
                    return {"X": kx, "W": kw, "dY": kdy}

        avail_mods = sorted({str((p.get("identity") or {}).get("module", "")) for p in self.agg.values() if p.get("identity")})
        raise KeyError(
            f"Could not find complete (activation, weights, activation_grad) triplet for module={module!r} "
            f"(precision={precision}, step={step}, layer={layer}). Available modules: {avail_mods}"
        )

    @staticmethod
    def _apply_fp8_grid_snap(
        out: torch.Tensor,
        prof: Dict[str, Any],
        dtype: str,
        fp8_dtype: str,
        gen: torch.Generator,
    ) -> torch.Tensor:
        """Snap a continuous FP32 tensor onto its measured global FP8 grid with cliff-safe sparse ULP perturbation."""
        grid_info = prof.get("fp8_grid_init") or {}
        if out.numel() == 0:
            return out
        g_fp8 = grid_info.get("fp8_dtype", fp8_dtype)
        spec = FP8_SPECS[g_fp8]
        no_clip = grid_info.get(
            "no_clip_mantissa",
            float((prof.get("mxfp8_axis_neg1") or {}).get("clipped_rate", 1.0)) < 1e-5,
        )
        absmax = float(out.abs().max().item())
        if absmax <= 0.0:
            return out
        device = out.device
        g_scale = 2.0 ** (math.floor(math.log2(absmax)) - spec["max_exp"])
        q_dt = getattr(torch, g_fp8)
        q_fp8 = (out / g_scale).clamp(-spec["max_val"], spec["max_val"]).to(q_dt)
        q_u8 = q_fp8.view(torch.uint8)
        if no_clip and g_fp8 == "float8_e4m3fn":
            bad_m = ((q_u8 & 0x78) != 0) & ((q_u8 & 0x07) == 0x07)
            q_u8 = torch.where(bad_m, q_u8 - 1, q_u8)
            q_fp8 = q_u8.view(q_dt)
        out_snap = q_fp8.float() * g_scale
        m_rms = float(grid_info.get("moved_rms", 0.0))
        m_ratio = float(grid_info.get("moved_ratio", 0.0))
        target_sqnr = float(grid_info.get("grid_sqnr_db", 0.0))
        if m_rms > 0.0 and m_ratio > 0.0:
            # Cliff-safe sparse ULP perturbation: matches measured grid_sqnr_db / moved_rms while keeping
            # m==0 (1.0*2^e) stepping away from 0 and m==6 (1.75*2^e) stepping toward 0 to avoid ocp_floor clipping.
            sig_rms = float(safe_rms(out_snap).item())
            if no_clip and 36.0 <= target_sqnr < 120.0 and sig_rms > 0.0:
                target_err_pow = (sig_rms ** 2) * (10.0 ** (-target_sqnr / 10.0))
            else:
                target_err_pow = m_ratio * (m_rms ** 2)
            nz = out_snap != 0
            safe_abs = torch.where(nz, out_snap.abs(), torch.ones_like(out_snap))
            if dtype in ("bfloat16", "float16"):
                mant_bits = 7 if dtype == "bfloat16" else 10
                step = torch.where(nz, torch.exp2(torch.floor(torch.log2(safe_abs)) - mant_bits), torch.zeros_like(out_snap))
                ulp_cap = max(4.0 * m_rms, 2.0 * (2.0 ** (math.floor(math.log2(max(sig_rms, 1e-12))) - mant_bits)))
                elig = nz & (step <= ulp_cap)
                if not bool(elig.any()):
                    elig = nz
            else:
                elig = nz
                elig_frac = max(float(elig.float().mean().item()), 1e-12)
                p_init = min(max(m_ratio, 0.05), 0.5)
                step_val = math.sqrt(target_err_pow / max(p_init * elig_frac, 1e-30))
                fp8_quarter = torch.exp2(torch.floor(torch.log2(safe_abs)) - 5)
                step = torch.where(elig, torch.full_like(out_snap, step_val).clamp(max=fp8_quarter), torch.zeros_like(out_snap))
            elig_pow = float(step[elig].pow(2).sum().item()) / max(out_snap.numel(), 1)
            p_flip = min(max(target_err_pow / max(elig_pow, 1e-30), 0.0), 1.0)
            mant = q_u8 & int(spec["mant_mask"])
            is_norm = (q_u8 & int(spec["exp_mask"])) != 0
            max_safe_m = 6 if g_fp8 == "float8_e4m3fn" else 3
            val_sgn = torch.sign(out_snap)
            rand_sgn = torch.randint(0, 2, out_snap.shape, generator=gen, device=device).float() * 2.0 - 1.0
            dir_sgn = torch.where(
                is_norm & (mant == 0),
                val_sgn,
                torch.where(is_norm & (mant == max_safe_m), -val_sgn, rand_sgn),
            )
            flip_mask = elig & (torch.rand(out_snap.shape, generator=gen, device=device) < p_flip)
            return torch.where(flip_mask, out_snap + dir_sgn * step, out_snap)
        return out_snap

    @staticmethod
    def _apply_spectral_coupling(
        X: torch.Tensor,
        W_io: torch.Tensor,
        strength: float,
        rank: int,
        group_ends: Optional[Sequence[int]],
        seed: int,
        dY: Optional[torch.Tensor] = None,
        target_gamma_fwd: Optional[float] = None,
        target_gamma_dgrad: Optional[float] = None,
    ) -> torch.Tensor:
        """Align ``W_io`` with ``X`` / ``dY`` singular subspaces while preserving ``X``, ``dY``, and ``rms(W)``.

        Supports two modes:
          1. **Exact Auto-gamma calibration** (when ``target_gamma_fwd`` or ``target_gamma_dgrad`` is set):
             constructs orthogonal/aligned low-rank basis matrices in ``col(V_x)`` and/or ``col(V_dy)`` and solves
             exact scalar Gram-matrix quadratic forms via 32-step bisection to hit ``(gamma_fwd, gamma_dgrad)``.
          2. **Direct mixing** (when ``strength > 0`` and no explicit gamma targets are given):
             blends ``sqrt(1 - c^2) * W_0 + c * (V_x @ A)`` with fixed ``c = strength``.
        """
        has_target = (target_gamma_fwd is not None) or (target_gamma_dgrad is not None)
        c_fixed = min(max(float(strength), 0.0), 0.95)
        if not has_target and c_fixed <= 0.0:
            return W_io

        def _quad(gram: List[List[float]], coeffs: List[float]) -> float:
            s = 0.0
            for i, ai in enumerate(coeffs):
                for j, aj in enumerate(coeffs):
                    s += ai * aj * gram[i][j]
            return max(s, 0.0)

        def _bisect_1d(eval_fn: Any, target: float, hi_max: float = 0.96) -> float:
            g_lo = eval_fn(0.0)
            g_hi = eval_fn(hi_max)
            if (target - g_lo) * (target - g_hi) >= 0.0:
                return 0.0 if abs(g_lo - target) <= abs(g_hi - target) else hi_max
            inc = g_hi > g_lo
            lo, hi = 0.0, hi_max
            for _ in range(32):
                mid = 0.5 * (lo + hi)
                gm = eval_fn(mid)
                if (gm < target) == inc:
                    lo = mid
                else:
                    hi = mid
            return 0.5 * (lo + hi)

        def _couple_2d_fixed(xe: torch.Tensor, we: torch.Tensor, local_seed: int) -> torch.Tensor:
            xf = xe.float()
            wf = we.float()
            r = min(max(int(rank), 1), int(xf.shape[0]), int(xf.shape[1]), int(wf.shape[1]))
            w_rms = safe_rms(wf)
            if r < 1 or float(safe_rms(xf).item()) < 1e-12 or float(w_rms.item()) < 1e-12:
                return we
            devs = [xf.device] if xf.is_cuda else []
            with torch.random.fork_rng(devices=devs):
                torch.manual_seed(local_seed)
                _, _, v_r = torch.svd_lowrank(xf, q=r, niter=2)
            g_loc = torch.Generator(device=wf.device)
            g_loc.manual_seed(local_seed + 31)
            a_out = torch.randn((r, wf.shape[1]), generator=g_loc, device=wf.device, dtype=torch.float32)
            w_align = torch.matmul(v_r, a_out)
            w_align = w_align * (w_rms / safe_rms(w_align).clamp_min(1e-12))
            w_mix = math.sqrt(max(1.0 - c_fixed * c_fixed, 0.0)) * wf + c_fixed * w_align
            w_mix = w_mix * (w_rms / safe_rms(w_mix).clamp_min(1e-12))
            return w_mix.to(we.dtype)

        def _couple_2d_target(
            xe: torch.Tensor,
            we: torch.Tensor,
            dye: Optional[torch.Tensor],
            local_seed: int,
        ) -> torch.Tensor:
            xf = xe.float()
            wf = we.float()
            dyf = dye.float() if dye is not None else None
            w_rms = safe_rms(wf)
            w_pow0 = float(wf.pow(2).sum().item())
            if w_pow0 < 1e-30 or float(w_rms.item()) < 1e-12:
                return we
            c_in = max(int(xf.shape[1]), 1)
            c_out = max(int(wf.shape[1]), 1)
            x_iso = float(xf.pow(2).sum().item()) / c_in
            dy_iso = (float(dyf.pow(2).sum().item()) / max(int(dyf.shape[1]), 1)) if dyf is not None else 0.0

            g0_f = math.sqrt(float(torch.matmul(xf, wf).pow(2).sum().item()) / max(w_pow0 * x_iso, 1e-30)) if x_iso > 1e-30 else 1.0
            g0_d = (
                math.sqrt(float(torch.matmul(dyf, wf.transpose(0, 1)).pow(2).sum().item()) / max(w_pow0 * dy_iso, 1e-30))
                if (dyf is not None and dy_iso > 1e-30)
                else 1.0
            )
            t_f = float(target_gamma_fwd) if target_gamma_fwd is not None else None
            t_d = float(target_gamma_dgrad) if (target_gamma_dgrad is not None and dyf is not None) else None
            use_f = (t_f is not None) and (x_iso > 1e-30) and (abs(t_f - g0_f) > 0.03)
            use_d = (t_d is not None) and (dy_iso > 1e-30) and (abs(t_d - g0_d) > 0.03)
            if not use_f and not use_d:
                return we

            inc_f = bool(t_f > g0_f) if (use_f and t_f is not None) else True
            inc_d = bool(t_d > g0_d) if (use_d and t_d is not None) else True
            devs = [wf.device] if wf.is_cuda else []

            def _solve_attempt(rf: int, rd: int, sv_weighted: bool) -> Tuple[float, torch.Tensor]:
                v_x = s_x = v_x_eff = None
                v_dy = s_dy = v_dy_eff = None
                if use_f:
                    rf_clamped = min(max(int(rf), 1), int(xf.shape[0]), c_in)
                    with torch.random.fork_rng(devices=devs):
                        torch.manual_seed(local_seed)
                        _, s_x, v_x = torch.svd_lowrank(xf, q=rf_clamped, niter=2)
                    if sv_weighted and inc_f:
                        sw = (s_x / s_x[0].clamp_min(1e-12)).clamp_min(0.05)
                        v_x_eff = v_x * sw.unsqueeze(0)
                    else:
                        v_x_eff = v_x
                if use_d and dyf is not None:
                    rd_clamped = min(max(int(rd), 1), int(dyf.shape[0]), c_out)
                    with torch.random.fork_rng(devices=devs):
                        torch.manual_seed(local_seed + 13)
                        _, s_dy, v_dy = torch.svd_lowrank(dyf, q=rd_clamped, niter=2)
                    if sv_weighted and inc_d:
                        sw = (s_dy / s_dy[0].clamp_min(1e-12)).clamp_min(0.05)
                        v_dy_eff = v_dy * sw.unsqueeze(0)
                    else:
                        v_dy_eff = v_dy

                g_loc = torch.Generator(device=wf.device)
                g_loc.manual_seed(local_seed + 31)

                def _renorm(mat: torch.Tensor) -> torch.Tensor:
                    r_val = safe_rms(mat)
                    return mat * (w_rms / r_val.clamp_min(1e-12)) if float(r_val.item()) > 1e-12 else wf

                basis: List[torch.Tensor] = [wf]
                w_x_mat = w_y_mat = None
                if use_f and v_x is not None and v_x_eff is not None:
                    if inc_f:
                        a_x = torch.randn((v_x_eff.shape[1], c_out), generator=g_loc, device=wf.device, dtype=torch.float32)
                        w_x_mat = _renorm(torch.matmul(v_x_eff, a_x))
                    else:
                        w_x_mat = _renorm(wf - torch.matmul(v_x, torch.matmul(v_x.transpose(0, 1), wf)))
                    basis.append(w_x_mat)
                if use_d and v_dy is not None and v_dy_eff is not None:
                    if inc_d:
                        a_y = torch.randn((c_in, v_dy_eff.shape[1]), generator=g_loc, device=wf.device, dtype=torch.float32)
                        w_y_mat = _renorm(torch.matmul(a_y, v_dy_eff.transpose(0, 1)))
                    else:
                        w_y_mat = _renorm(wf - torch.matmul(torch.matmul(wf, v_dy), v_dy.transpose(0, 1)))
                    basis.append(w_y_mat)
                if use_f and use_d and v_x is not None and v_x_eff is not None and v_dy is not None and v_dy_eff is not None:
                    if inc_f and inc_d:
                        b_xy = torch.randn(
                            (v_x_eff.shape[1], v_dy_eff.shape[1]), generator=g_loc, device=wf.device, dtype=torch.float32
                        )
                        w_xy_mat = _renorm(torch.matmul(torch.matmul(v_x_eff, b_xy), v_dy_eff.transpose(0, 1)))
                    elif inc_f and not inc_d and w_x_mat is not None:
                        w_xy_mat = _renorm(w_x_mat - torch.matmul(torch.matmul(w_x_mat, v_dy), v_dy.transpose(0, 1)))
                    elif (not inc_f) and inc_d and w_y_mat is not None:
                        w_xy_mat = _renorm(w_y_mat - torch.matmul(v_x, torch.matmul(v_x.transpose(0, 1), w_y_mat)))
                    else:
                        base_xy = w_x_mat if w_x_mat is not None else wf
                        w_xy_mat = _renorm(base_xy - torch.matmul(torch.matmul(base_xy, v_dy), v_dy.transpose(0, 1)))
                    basis.append(w_xy_mat)

                k_n = len(basis)
                gw = [[0.0] * k_n for _ in range(k_n)]
                for i in range(k_n):
                    for j in range(i, k_n):
                        val = float((basis[i] * basis[j]).sum().item())
                        gw[i][j] = gw[j][i] = val

                gf: Optional[List[List[float]]] = None
                if use_f:
                    f_list = [torch.matmul(xf, b) for b in basis]
                    gf = [[0.0] * k_n for _ in range(k_n)]
                    for i in range(k_n):
                        for j in range(i, k_n):
                            val = float((f_list[i] * f_list[j]).sum().item())
                            gf[i][j] = gf[j][i] = val
                    del f_list

                gd: Optional[List[List[float]]] = None
                if use_d and dyf is not None:
                    d_list = [torch.matmul(dyf, b.transpose(0, 1)) for b in basis]
                    gd = [[0.0] * k_n for _ in range(k_n)]
                    for i in range(k_n):
                        for j in range(i, k_n):
                            val = float((d_list[i] * d_list[j]).sum().item())
                            gd[i][j] = gd[j][i] = val
                    del d_list

                def _coeffs(cx: float, cy: float) -> List[float]:
                    sx = math.sqrt(max(1.0 - cx * cx, 0.0))
                    sy = math.sqrt(max(1.0 - cy * cy, 0.0))
                    if use_f and use_d:
                        return [sx * sy, cx * sy, cy * sx, cx * cy]
                    if use_f:
                        return [sx, cx]
                    return [sy, cy]

                def _eval_f(cx: float, cy: float) -> float:
                    assert gf is not None
                    a = _coeffs(cx, cy)
                    wp = max(_quad(gw, a), 1e-30)
                    return math.sqrt(_quad(gf, a) / max(wp * x_iso, 1e-30))

                def _eval_d(cx: float, cy: float) -> float:
                    assert gd is not None
                    a = _coeffs(cx, cy)
                    wp = max(_quad(gw, a), 1e-30)
                    return math.sqrt(_quad(gd, a) / max(wp * dy_iso, 1e-30))

                cx, cy = 0.0, 0.0
                if use_f and use_d and t_f is not None and t_d is not None:
                    for _ in range(5):
                        cx = _bisect_1d(lambda v: _eval_f(v, cy), t_f)
                        cy = _bisect_1d(lambda v: _eval_d(cx, v), t_d)
                elif use_f and t_f is not None:
                    cx = _bisect_1d(lambda v: _eval_f(v, 0.0), t_f)
                elif use_d and t_d is not None:
                    cy = _bisect_1d(lambda v: _eval_d(0.0, v), t_d)

                a_best = _coeffs(cx, cy)
                err = 0.0
                if use_f and t_f is not None:
                    err += abs(_eval_f(cx, cy) - t_f)
                if use_d and t_d is not None:
                    err += abs(_eval_d(cx, cy) - t_d)

                w_mix = torch.zeros_like(wf)
                for ai, bi in zip(a_best, basis):
                    if ai != 0.0:
                        w_mix.add_(bi, alpha=ai)
                w_mix = w_mix * (w_rms / safe_rms(w_mix).clamp_min(1e-12))
                return err, w_mix

            rf1 = min(max(int(rank), 1), int(xf.shape[0]), c_in)
            rd1 = min(max(int(rank), 1), int(dyf.shape[0]) if dyf is not None else 1, c_out)
            best_err, best_w = _solve_attempt(rf1, rd1, sv_weighted=False)
            if best_err > 0.08:
                rf2 = min(6, max(rf1 // 4, 2)) if inc_f else min(max(rf1 * 2, 64), max(min(int(xf.shape[0]), c_in) // 2, 2))
                rd2 = (
                    min(6, max(rd1 // 4, 2))
                    if inc_d
                    else min(max(rd1 * 2, 64), max(min(int(dyf.shape[0]) if dyf is not None else 2, c_out) // 2, 2))
                )
                err2, w2 = _solve_attempt(rf2, rd2, sv_weighted=True)
                if err2 < best_err:
                    best_w = w2
            return best_w.to(we.dtype)

        def _couple_2d(xe: torch.Tensor, we: torch.Tensor, dye: Optional[torch.Tensor], local_seed: int) -> torch.Tensor:
            if has_target:
                return _couple_2d_target(xe, we, dye, local_seed)
            return _couple_2d_fixed(xe, we, local_seed)

        if W_io.ndim == 2:
            return _couple_2d(X, W_io, dY, seed + 777)

        out_w = W_io.clone()
        E = int(W_io.shape[0])
        M = int(X.shape[0])
        if group_ends is None:
            step = max(M // E, 1)
            ends = [min(M, (i + 1) * step) for i in range(E - 1)] + [M]
        else:
            ends = [max(0, min(M, int(e))) for e in group_ends]
        start = 0
        for e, end in enumerate(ends):
            if end - start >= 2:
                dy_slice = dY[start:end] if dY is not None else None
                out_w[e] = _couple_2d(X[start:end], W_io[e], dy_slice, seed + 777 + e * 17)
            start = end
        return out_w

    def generate_matmul_triplet(
        self,
        preset: Optional[str] = None,
        module: Optional[str] = None,
        precision: Optional[str] = None,
        step: Optional[int | str] = None,
        layer: Optional[int | str] = None,
        rank: Optional[int | str] = None,
        M: Optional[int] = None,
        C_in: Optional[int] = None,
        C_out: Optional[int] = None,
        num_experts: Optional[int] = None,
        weight_layout: str = "in_out",
        dtype: str = "bfloat16",
        seed: int = 42,
        device: str = "cpu",
        x_spec: Optional[Dict[str, Any]] = None,
        w_spec: Optional[Dict[str, Any]] = None,
        dy_spec: Optional[Dict[str, Any]] = None,
        group_ends: Optional[Sequence[int]] = None,
        moe_unaligned: Optional[bool] = None,
        preserve_fp8_grid: Optional[bool] = None,
        align_zero_rows: bool = True,
        spectral_coupling: float | str = 0.0,
        spectral_rank: int = 32,
        target_gamma_fwd: Optional[float] = None,
        target_gamma_dgrad: Optional[float] = None,
        compute_ref: bool = False,
        ref_dtype: str = "fp32",
        pack_mxfp8: bool = False,
        fp8_dtype: str = "float8_e4m3fn",
        scale_rule: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate a coherent 3-MatMul layer triplet ``(X, W, dY, group_list)`` in memory for ``Fwd / dgrad / wgrad``.

        Works in 3 ways:
          1. ``preset`` in ``TRIPLET_PRESETS`` (e.g. ``kimi_moe_down_triplet``, ``dpsk_moe_down_triplet``, ``qwen_mlp_down_triplet``)
          2. Profile-driven via ``module`` (auto-resolving ``activation``, ``weights``, ``activation_grad`` from ``profiles.json``)
          3. Fully custom parametric via ``(M, C_in, C_out, num_experts)`` + optional ``x_spec`` / ``w_spec`` / ``dy_spec``

        Set ``spectral_coupling="auto"`` (with ``profiles.json`` containing ``module_coupling``) or pass explicit
        ``target_gamma_fwd`` / ``target_gamma_dgrad`` to automatically align ``W`` with ``X`` / ``dY`` subspaces.
        """
        device = normalize_device(device)
        if weight_layout not in ("in_out", "out_in"):
            raise ValueError(f"weight_layout must be 'in_out' or 'out_in', got {weight_layout!r}")

        x_cfg: Dict[str, Any] = {}
        w_cfg: Dict[str, Any] = {}
        dy_cfg: Dict[str, Any] = {}
        moe_prof: Optional[Dict[str, Any]] = None
        profile_keys: Optional[Dict[str, str]] = None
        w_profile_meta: Optional[Dict[str, Any]] = None
        w_profile_is_out_in = False
        label = preset or module or "custom_triplet"

        if preset is not None:
            tcfg = get_triplet_preset(preset)
            x_cfg.update(tcfg["X_spec"])
            w_cfg.update(tcfg["W_spec"])
            dy_cfg.update(tcfg["dY_spec"])
            eff_M = int(M if M is not None else tcfg["default_M"])
            eff_Cin = int(C_in if C_in is not None else tcfg["default_C_in"])
            eff_Cout = int(C_out if C_out is not None else tcfg["default_C_out"])
            if num_experts is not None:
                is_moe = num_experts > 0
                eff_E = int(num_experts) if is_moe else None
            else:
                is_moe = tcfg["architecture"] == "moe"
                eff_E = int(tcfg["default_E"]) if (is_moe and tcfg.get("default_E")) else None
            eff_unaligned = bool(tcfg.get("moe_unaligned", False)) if moe_unaligned is None else bool(moe_unaligned)
            eff_dtype = dtype or str(tcfg.get("dtype", "bfloat16"))
        elif module is not None and (self.agg or self.per_layer or self.layer_rank_all):
            profile_keys = self.resolve_triplet_profile_keys(
                module=module, precision=precision, step=step, layer=layer, rank=rank
            )
            _, p_x = self.get_profile(profile_keys["X"])
            _, p_w = self.get_profile(profile_keys["W"])
            _, p_dy = self.get_profile(profile_keys["dY"])
            w_profile_meta = p_w
            sx = p_x["canonical_shape"]
            sw = p_w["canonical_shape"]
            sdy = p_dy["canonical_shape"]
            eff_M = int(M if M is not None else sx[0])
            eff_Cin = int(C_in if C_in is not None else sx[-1])
            eff_Cout = int(C_out if C_out is not None else sdy[-1])
            moe_prof = p_x.get("moe") or p_dy.get("moe")
            if num_experts is not None:
                is_moe = num_experts > 0
                eff_E = int(num_experts) if is_moe else None
            else:
                is_moe = (len(sw) == 3) or (moe_prof is not None)
                eff_E = int(sw[0]) if len(sw) == 3 else (int(moe_prof["num_groups"]) if moe_prof else None)

            # Detect whether the profiled weight was stored as [..., C_out, C_in] (e.g. PyTorch nn.Linear / dgrad role)
            w_d0, w_d1 = int(sw[-2]), int(sw[-1])
            if (w_d0 == int(sdy[-1]) and w_d1 == int(sx[-1])) and (w_d0 != w_d1):
                w_profile_is_out_in = True
            elif str((p_w.get("identity") or {}).get("source_format", "")) == "ctlab_manifest":
                w_profile_is_out_in = True

            x_cfg = {"mode": "profile", "key": profile_keys["X"], "with_moe_groups": False}
            w_cfg = {"mode": "profile", "key": profile_keys["W"], "with_moe_groups": False}
            dy_cfg = {"mode": "profile", "key": profile_keys["dY"], "with_moe_groups": False}
            if preserve_fp8_grid is not None:
                w_cfg["preserve_fp8_grid"] = preserve_fp8_grid
            eff_unaligned = bool(moe_unaligned) if moe_unaligned is not None else False
            eff_dtype = dtype
        else:
            eff_M = int(M if M is not None else 512)
            eff_Cin = int(C_in if C_in is not None else 2048)
            eff_Cout = int(C_out if C_out is not None else 2048)
            is_moe = bool(num_experts is not None and num_experts > 0)
            eff_E = int(num_experts) if is_moe else None
            eff_unaligned = bool(moe_unaligned) if moe_unaligned is not None else False
            eff_dtype = dtype
            if not x_spec:
                x_cfg = {"mode": "parametric", "dist": "normal", "rms": 0.30, "outlier_pattern": "col"}
            if not w_spec:
                w_cfg = {"mode": "parametric", "dist": "normal", "rms": 0.025, "outlier_pattern": "uniform"}
            if not dy_spec:
                dy_cfg = {"mode": "parametric", "dist": "student_t", "df": 3.0, "rms": 5.0e-5, "outlier_pattern": "row"}

        if x_spec:
            x_cfg.update(x_spec)
        if w_spec:
            w_cfg.update(w_spec)
        if dy_spec:
            dy_cfg.update(dy_spec)

        if w_cfg.get("key") and (self.agg or self.per_layer or self.layer_rank_all):
            try:
                _, p_w_chk = self.get_profile(str(w_cfg["key"]))
                w_profile_meta = p_w_chk
                if not w_profile_is_out_in:
                    sw_chk = p_w_chk.get("canonical_shape") or []
                    if len(sw_chk) >= 2:
                        wd0, wd1 = int(sw_chk[-2]), int(sw_chk[-1])
                        if (wd0 == eff_Cout and wd1 == eff_Cin and wd0 != wd1) or (
                            str((p_w_chk.get("identity") or {}).get("source_format", "")) == "ctlab_manifest"
                        ):
                            w_profile_is_out_in = True
            except KeyError:
                pass

        x_shape = (eff_M, eff_Cin)
        dy_shape = (eff_M, eff_Cout)
        if w_profile_is_out_in:
            w_gen_shape: Tuple[int, ...] = (eff_E, eff_Cout, eff_Cin) if (is_moe and eff_E) else (eff_Cout, eff_Cin)
        else:
            w_gen_shape = (eff_E, eff_Cin, eff_Cout) if (is_moe and eff_E) else (eff_Cin, eff_Cout)

        x_cfg.update({"shape": x_shape, "dtype": eff_dtype, "device": device, "seed": seed, "pack_mxfp8": False, "with_moe_groups": False})
        w_cfg.update({"shape": w_gen_shape, "dtype": eff_dtype, "device": device, "seed": seed + 101, "pack_mxfp8": False, "with_moe_groups": False})
        dy_cfg.update({"shape": dy_shape, "dtype": eff_dtype, "device": device, "seed": seed + 202, "pack_mxfp8": False, "with_moe_groups": False})

        x_res = self.generate_from_spec(x_cfg)
        w_res = self.generate_from_spec(w_cfg)
        dy_res = self.generate_from_spec(dy_cfg)
        X = x_res["tensor"]
        W_raw = w_res["tensor"]
        dY = dy_res["tensor"]

        # Shared MoE group_ends & capacity tail zeroing across X and dY
        eff_ends: Optional[List[int]] = None
        group_counts: Optional[List[int]] = None
        group_list_t: Optional[torch.Tensor] = None
        capacity_tail = 0
        if is_moe and eff_E is not None:
            if group_ends is not None:
                eff_ends = [max(0, min(eff_M, int(e))) for e in group_ends]
                if len(eff_ends) != eff_E:
                    raise ValueError(f"group_ends length {len(eff_ends)} != num_experts {eff_E}")
                capacity_tail = max(0, eff_M - (eff_ends[-1] if eff_ends else 0))
            else:
                eff_ends, capacity_tail = self._synthesize_moe_group_ends(
                    M=eff_M,
                    moe_prof=moe_prof,
                    q_grid=Q_GRID_STRUCT,
                    seed=seed,
                    stress_unaligned=eff_unaligned,
                    num_groups=eff_E,
                )
            if eff_ends and eff_ends[-1] < eff_M:
                X = X.clone()
                dY = dY.clone()
                X[eff_ends[-1] :] = 0.0
                dY[eff_ends[-1] :] = 0.0
            group_counts = [eff_ends[0]] + [max(0, eff_ends[i] - eff_ends[i - 1]) for i in range(1, len(eff_ends))]
            group_list_t = torch.tensor(eff_ends, dtype=torch.int64, device=X.device)

        # Cross-operand zero-row alignment when both X and dY contain structural zero rows (pure row permutation on dY)
        if align_zero_rows:
            active_m = eff_ends[-1] if (eff_ends is not None and eff_ends) else eff_M
            if active_m > 1:
                zx_mask = X[:active_m].abs().amax(dim=-1) == 0
                zdy_mask = dY[:active_m].abs().amax(dim=-1) == 0
                need_zero = torch.nonzero(zx_mask & ~zdy_mask, as_tuple=False).reshape(-1)
                have_zero = torch.nonzero(~zx_mask & zdy_mask, as_tuple=False).reshape(-1)
                n_swap = min(int(need_zero.numel()), int(have_zero.numel()))
                if n_swap > 0:
                    dY = dY.clone()
                    src = need_zero[:n_swap]
                    dst = have_zero[:n_swap]
                    tmp_rows = dY[src].clone()
                    dY[src] = 0.0
                    dY[dst] = tmp_rows

        # Resolve spectral coupling mode ("auto" -> lookup module_coupling, explicit target_gamma_*, or fixed float strength)
        eff_t_fwd = float(target_gamma_fwd) if target_gamma_fwd is not None else None
        eff_t_dg = float(target_gamma_dgrad) if target_gamma_dgrad is not None else None
        eff_strength = 0.0
        coupling_mode = "none"
        if isinstance(spectral_coupling, str):
            sc_str = spectral_coupling.strip().lower()
            if sc_str == "auto":
                lookup_key = (
                    (x_res.get("key") if isinstance(x_res.get("key"), str) and "|" in str(x_res.get("key")) else None)
                    or (w_res.get("key") if isinstance(w_res.get("key"), str) and "|" in str(w_res.get("key")) else None)
                    or (dy_res.get("key") if isinstance(dy_res.get("key"), str) and "|" in str(dy_res.get("key")) else None)
                )
                cpl = self.lookup_module_coupling(profile_key=lookup_key, module=module)
                if cpl is not None:
                    if eff_t_fwd is None and "gamma_fwd" in cpl:
                        eff_t_fwd = float(cpl["gamma_fwd"])
                    if eff_t_dg is None and "gamma_dgrad" in cpl:
                        eff_t_dg = float(cpl["gamma_dgrad"])
                    coupling_mode = "auto"
            elif sc_str not in ("", "none", "off", "0", "0.0"):
                eff_strength = float(sc_str)
                coupling_mode = "fixed"
        else:
            eff_strength = float(spectral_coupling or 0.0)
            if eff_strength > 0.0:
                coupling_mode = "fixed"
        if (eff_t_fwd is not None or eff_t_dg is not None) and coupling_mode == "none":
            coupling_mode = "target"

        # Align W to canonical [..., C_in, C_out], apply optional subspace spectral coupling, then convert to requested layout
        W_io = W_raw.transpose(-2, -1).contiguous() if w_profile_is_out_in else W_raw.contiguous()
        did_couple = (eff_t_fwd is not None) or (eff_t_dg is not None) or (eff_strength > 0.0)
        if did_couple:
            W_io = self._apply_spectral_coupling(
                X=X,
                W_io=W_io,
                strength=eff_strength,
                rank=spectral_rank,
                group_ends=eff_ends,
                seed=seed,
                dY=dY,
                target_gamma_fwd=eff_t_fwd,
                target_gamma_dgrad=eff_t_dg,
            )
            # Re-snap onto FP8 grid if the profiled weight had fp8_grid_init enabled (keeps both 40-70 dB grid & gamma)
            eff_preserve_grid = w_cfg.get("preserve_fp8_grid", preserve_fp8_grid)
            if (
                w_profile_meta is not None
                and bool((w_profile_meta.get("fp8_grid_init") or {}).get("enabled", False))
                and eff_preserve_grid is not False
            ):
                g_snap = torch.Generator(device=W_io.device)
                g_snap.manual_seed(seed + 909)
                W_io = self._apply_fp8_grid_snap(
                    W_io.float(),
                    prof=w_profile_meta,
                    dtype=eff_dtype,
                    fp8_dtype=fp8_dtype,
                    gen=g_snap,
                ).to(W_io.dtype)
        W = W_io if weight_layout == "in_out" else W_io.transpose(-2, -1).contiguous()

        eff_rule = scale_rule or self.default_scale_rule
        result: Dict[str, Any] = {
            "mode": "triplet",
            "label": label,
            "architecture": "moe" if is_moe else "dense",
            "dtype": eff_dtype,
            "weight_layout": weight_layout,
            "shapes": {"X": list(X.shape), "W": list(W.shape), "dY": list(dY.shape)},
            "X": X,
            "W": W,
            "dY": dY,
            "group_list": group_list_t,
            "group_ends": eff_ends,
            "group_counts": group_counts,
            "capacity_tail": capacity_tail,
            "fwd": (X, W),
            "dgrad": (dY, W),
            "wgrad": (X, dY),
            "spectral_coupling": {
                "mode": coupling_mode,
                "strength": eff_strength,
                "target_gamma_fwd": eff_t_fwd,
                "target_gamma_dgrad": eff_t_dg,
            },
        }
        if profile_keys is not None:
            result["profile_keys"] = profile_keys

        if compute_ref:
            result["ref"] = simulate_three_matmul(
                X,
                W,
                dY,
                group_ends=eff_ends,
                weight_layout=weight_layout,
                quant_mode=ref_dtype,
                fp8_dtype=fp8_dtype,
                scale_rule=eff_rule,
            )

        if pack_mxfp8:
            ge_arg = eff_ends if is_moe else None
            result["mxfp8"] = {
                "scale_rule": eff_rule,
                "fp8_dtype": fp8_dtype,
                "fwd": {
                    "X": pack_ascend_mxfp8(X, axis=-1, fp8_dtype_name=fp8_dtype, scale_rule=eff_rule),
                    "W": pack_ascend_mxfp8(W_io, axis=-2, fp8_dtype_name=fp8_dtype, scale_rule=eff_rule),
                },
                "dgrad": {
                    "dY": pack_ascend_mxfp8(dY, axis=-1, fp8_dtype_name=fp8_dtype, scale_rule=eff_rule),
                    "W": pack_ascend_mxfp8(W_io, axis=-1, fp8_dtype_name=fp8_dtype, scale_rule=eff_rule),
                },
                "wgrad": {
                    "X": pack_ascend_mxfp8(X, axis=-2, fp8_dtype_name=fp8_dtype, scale_rule=eff_rule, group_ends=ge_arg),
                    "dY": pack_ascend_mxfp8(dY, axis=-2, fp8_dtype_name=fp8_dtype, scale_rule=eff_rule, group_ends=ge_arg),
                },
            }
        return result

    def generate_from_spec(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """Unified dispatcher accepting a flat config dict (single tensor, 3-MatMul triplet, stress, or cancel_pair)."""
        raw_preset = spec.get("preset")
        raw_mode = spec.get("mode")
        is_triplet = (
            raw_mode == "triplet"
            or (raw_preset is not None and str(raw_preset) in TRIPLET_PRESETS)
            or (spec.get("module") is not None and spec.get("key") is None and raw_mode in (None, "triplet"))
        )
        if is_triplet:
            shape = parse_shape(spec["shape"]) if spec.get("shape") is not None else None
            m_val = spec.get("M")
            cin_val = spec.get("C_in")
            cout_val = spec.get("C_out")
            ne_val = spec.get("num_experts")
            if shape is not None:
                if len(shape) == 3:
                    m_val = m_val if m_val is not None else shape[0]
                    cin_val = cin_val if cin_val is not None else shape[1]
                    cout_val = cout_val if cout_val is not None else shape[2]
                elif len(shape) == 4:
                    m_val = m_val if m_val is not None else shape[0]
                    cin_val = cin_val if cin_val is not None else shape[1]
                    cout_val = cout_val if cout_val is not None else shape[2]
                    ne_val = ne_val if ne_val is not None else shape[3]
                else:
                    raise ValueError(f"Triplet shape must be (M, C_in, C_out) or (M, C_in, C_out, E), got {shape}")
            raw_sc = spec.get("spectral_coupling", 0.0)
            sc_val: float | str = raw_sc if isinstance(raw_sc, str) else float(raw_sc or 0.0)
            return self.generate_matmul_triplet(
                preset=str(raw_preset) if raw_preset is not None else None,
                module=spec.get("module"),
                precision=spec.get("precision"),
                step=spec.get("step"),
                layer=spec.get("layer"),
                rank=spec.get("rank"),
                M=int(m_val) if m_val is not None else None,
                C_in=int(cin_val) if cin_val is not None else None,
                C_out=int(cout_val) if cout_val is not None else None,
                num_experts=int(ne_val) if ne_val is not None else None,
                weight_layout=str(spec.get("weight_layout", "in_out")),
                dtype=str(spec.get("dtype", "bfloat16")),
                seed=int(spec.get("seed", 42)),
                device=str(spec.get("device", "cpu")),
                x_spec=spec.get("x_spec"),
                w_spec=spec.get("w_spec"),
                dy_spec=spec.get("dy_spec"),
                group_ends=spec.get("group_ends"),
                moe_unaligned=spec.get("moe_unaligned"),
                preserve_fp8_grid=spec.get("preserve_fp8_grid"),
                align_zero_rows=bool(spec.get("align_zero_rows", True)),
                spectral_coupling=sc_val,
                spectral_rank=int(spec.get("spectral_rank", 32)),
                target_gamma_fwd=float(spec["target_gamma_fwd"]) if spec.get("target_gamma_fwd") is not None else None,
                target_gamma_dgrad=float(spec["target_gamma_dgrad"]) if spec.get("target_gamma_dgrad") is not None else None,
                compute_ref=bool(spec.get("compute_ref", False)),
                ref_dtype=str(spec.get("ref_dtype", "fp32")),
                pack_mxfp8=bool(spec.get("pack_mxfp8", False)),
                fp8_dtype=str(spec.get("fp8_dtype", "float8_e4m3fn")),
                scale_rule=spec.get("scale_rule"),
            )

        cfg: Dict[str, Any] = {}
        if raw_preset:
            cfg.update(get_preset(str(raw_preset)))
        cfg.update({k: v for k, v in spec.items() if v is not None and k != "preset"})
        cfg = expand_outlier_pattern(cfg)
        cfg.pop("description", None)
        name = cfg.pop("name", None)
        cfg.pop("export_format", None)
        cfg.pop("out", None)

        mode = str(cfg.get("mode", "parametric" if cfg.get("dist") and not cfg.get("key") else "profile"))
        shape = parse_shape(cfg["shape"]) if "shape" in cfg and cfg["shape"] is not None else None

        if mode == "cancel_pair":
            M, K, N = shape if (shape and len(shape) == 3) else (128, 1024, 128)
            return self.generate_cancellation_pair(
                M=M,
                K=K,
                N=N,
                big_scale=float(cfg.get("big_scale", 8.0)),
                residual_scale=float(cfg.get("residual_scale", 0.125)),
                dtype=str(cfg.get("dtype", "bfloat16")),
                seed=int(cfg.get("seed", 42)),
                device=str(cfg.get("device", "cpu")),
            )

        if mode == "stress" and not cfg.get("key"):
            return self.generate_standalone_stress(
                shape=shape or (512, 2048),
                dtype=str(cfg.get("dtype", "bfloat16")),
                seed=int(cfg.get("seed", 42)),
                device=str(cfg.get("device", "cpu")),
                stress_kind=str(cfg.get("stress_kind", "e8m0_boundary")),
                stress_fraction=float(cfg.get("stress_fraction", 0.5)),
                pack_mxfp8=bool(cfg.get("pack_mxfp8", False)),
                quant_axis=int(cfg.get("quant_axis", -1)),
                fp8_dtype=str(cfg.get("fp8_dtype", "float8_e4m3fn")),
                scale_rule=str(cfg.get("scale_rule", self.default_scale_rule)),
                num_groups=int(cfg.get("num_groups", 4)),
            )

        dir_kwargs: Dict[str, Any] = {
            "col_scale_mode": str(cfg.get("col_scale_mode", "none")),
            "col_scale_sigma": float(cfg.get("col_scale_sigma", 0.4)),
            "col_outlier_ratio": float(cfg.get("col_outlier_ratio", 0.02)),
            "col_outlier_mult": float(cfg.get("col_outlier_mult", 10.0)),
            "col_bias_std": float(cfg.get("col_bias_std", 0.0)),
            "col_dc_ratio": float(cfg.get("col_dc_ratio", 0.0)),
            "col_dc_strength": float(cfg.get("col_dc_strength", 0.92)),
            "col_dc_sign": str(cfg.get("col_dc_sign", "both")),
            "periodic_col_stride": int(cfg["periodic_col_stride"]) if cfg.get("periodic_col_stride") is not None else None,
            "periodic_col_offsets": cfg.get("periodic_col_offsets"),
            "periodic_col_mult": float(cfg.get("periodic_col_mult", 4.0)),
            "twin_col_corr": float(cfg.get("twin_col_corr", 0.0)),
            "row_scale_mode": str(cfg.get("row_scale_mode", "none")),
            "row_scale_sigma": float(cfg.get("row_scale_sigma", 0.4)),
            "row_outlier_ratio": float(cfg.get("row_outlier_ratio", 0.02)),
            "row_outlier_mult": float(cfg.get("row_outlier_mult", 10.0)),
            "row0_mult": float(cfg.get("row0_mult", 1.0)),
            "zero_row_ratio": float(cfg.get("zero_row_ratio", 0.0)),
            "zero_row_contiguous": bool(cfg.get("zero_row_contiguous", True)),
            "zero_row_mode": cfg.get("zero_row_mode"),
            "zero_col_ratio": float(cfg.get("zero_col_ratio", 0.0)),
            "elem_zero_ratio": float(cfg.get("elem_zero_ratio", 0.0)),
            "block_crest_ratio": float(cfg.get("block_crest_ratio", 0.0)),
            "block_crest_mult": float(cfg.get("block_crest_mult", 12.0)),
            "block_crest_axis": int(cfg.get("block_crest_axis", -1)),
            "isolated_spike_ratio": float(cfg.get("isolated_spike_ratio", 0.0)),
            "isolated_spike_mult": float(cfg.get("isolated_spike_mult", 10.0)),
            "isolated_spike_sign": str(cfg.get("isolated_spike_sign", "both")),
            "outlier_mode": str(cfg.get("outlier_mode", "none")),
            "outlier_ratio": float(cfg.get("outlier_ratio", 0.001)),
            "outlier_count": int(cfg["outlier_count"]) if cfg.get("outlier_count") is not None else None,
            "outlier_mult": float(cfg.get("outlier_mult", 15.0)),
            "outlier_abs": float(cfg["outlier_abs"]) if cfg.get("outlier_abs") is not None else None,
            "outlier_sign": str(cfg.get("outlier_sign", "both")),
        }

        if mode == "parametric" or (not cfg.get("key")):
            return self.generate_parametric(
                shape=shape or (512, 2048),
                dist=str(cfg.get("dist", "normal")),
                dtype=str(cfg.get("dtype", "bfloat16")),
                seed=int(cfg.get("seed", 42)),
                device=str(cfg.get("device", "cpu")),
                mean=float(cfg.get("mean", 0.0)),
                std=float(cfg.get("std", 1.0)),
                rms=float(cfg["rms"]) if cfg.get("rms") is not None else None,
                low=float(cfg.get("low", -1.0)),
                high=float(cfg.get("high", 1.0)),
                df=float(cfg.get("df", 3.0)),
                skew=float(cfg.get("skew", 0.0)),
                bimodal_sep=float(cfg.get("bimodal_sep", 2.0)),
                sparsity=float(cfg.get("sparsity", 0.5)),
                with_moe_groups=bool(cfg.get("with_moe_groups", False)),
                num_groups=int(cfg.get("num_groups", 4)),
                pack_mxfp8=bool(cfg.get("pack_mxfp8", False)),
                quant_axis=int(cfg.get("quant_axis", -1)),
                fp8_dtype=str(cfg.get("fp8_dtype", "float8_e4m3fn")),
                scale_rule=str(cfg.get("scale_rule", self.default_scale_rule)),
                label=name or (f"preset|{raw_preset}" if raw_preset else None),
                **dir_kwargs,
            )

        return self.generate(
            key=str(cfg["key"]),
            shape=shape,
            dtype=str(cfg.get("dtype", "bfloat16")),
            seed=int(cfg.get("seed", 42)),
            device=str(cfg.get("device", "cpu")),
            mode=mode,
            key_filter=cfg.get("key_filter"),
            stress_kind=str(cfg.get("stress_kind", "e8m0_boundary")),
            stress_fraction=float(cfg.get("stress_fraction", 0.5)),
            scale_mult=float(cfg.get("scale_mult", 1.0)),
            mean_shift=float(cfg.get("mean_shift", 0.0)),
            outlier_scale=float(cfg.get("outlier_scale", 1.0)),
            calibrate_marginal=bool(cfg.get("calibrate_marginal", True)),
            preserve_fp8_grid=cfg.get("preserve_fp8_grid"),
            pack_mxfp8=bool(cfg.get("pack_mxfp8", False)),
            quant_axis=int(cfg["quant_axis"]) if cfg.get("quant_axis") is not None else None,
            fp8_dtype=str(cfg.get("fp8_dtype", "float8_e4m3fn")),
            scale_rule=cfg.get("scale_rule"),
            with_moe_groups=cfg.get("with_moe_groups"),
            **dir_kwargs,
        )

    @staticmethod
    def generate_cancellation_pair(
        M: int = 128,
        K: int = 1024,
        N: int = 128,
        big_scale: float = 8.0,
        residual_scale: float = 0.125,
        dtype: str = "bfloat16",
        seed: int = 42,
        device: str = "cpu",
    ) -> Dict[str, Any]:
        """Generate paired ``(A[M,K], B[K,N])`` causing catastrophic cancellation inside 32-element dot blocks."""
        assert K % 2 == 0, f"K must be even, got {K}"
        device = normalize_device(device)
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        half = K // 2
        a_big = torch.randn((M, half), generator=gen, device=device) * big_scale
        b_big = torch.randn((half, N), generator=gen, device=device) * big_scale
        a_res = torch.randn((M, half), generator=gen, device=device) * residual_scale
        b_res = torch.randn((half, N), generator=gen, device=device) * residual_scale

        A = torch.empty((M, K), dtype=torch.float32, device=device)
        B = torch.empty((K, N), dtype=torch.float32, device=device)
        A[:, 0::2] = a_big + a_res
        A[:, 1::2] = -a_big + a_res
        B[0::2, :] = b_big + b_res
        B[1::2, :] = b_big - b_res

        torch_dt = getattr(torch, dtype)
        A_q = A.to(torch_dt)
        B_q = B.to(torch_dt)
        ref_fp64 = A_q.double() @ B_q.double()
        return {"mode": "cancel_pair", "dtype": dtype, "A": A_q, "B": B_q, "ref_fp64": ref_fp64}


# ---------------------------------------------------------------------------
# Ergonomic Top-Level Functional API (in-memory by default, no disk save)
# ---------------------------------------------------------------------------

_GENERATOR_CACHE: Dict[Tuple[str, float], OperandGenerator] = {}
_EMPTY_GENERATOR: Optional[OperandGenerator] = None


def _get_cached_generator(profiles: Optional[str] = None) -> OperandGenerator:
    global _EMPTY_GENERATOR
    if not profiles:
        if _EMPTY_GENERATOR is None:
            _EMPTY_GENERATOR = OperandGenerator(None)
        return _EMPTY_GENERATOR
    abs_p = os.path.abspath(profiles)
    if not os.path.isfile(abs_p):
        raise FileNotFoundError(f"profiles.json not found: {abs_p}")
    mtime = os.path.getmtime(abs_p)
    cache_key = (abs_p, mtime)
    if cache_key not in _GENERATOR_CACHE:
        _GENERATOR_CACHE[cache_key] = OperandGenerator(abs_p)
    return _GENERATOR_CACHE[cache_key]


def gen_data(
    preset: Optional[str] = None,
    *,
    mode: Optional[str] = None,
    profiles: Optional[str] = None,
    key: Optional[str] = None,
    module: Optional[str] = None,
    shape: Optional[Sequence[int] | str] = None,
    dtype: str = "bfloat16",
    seed: int = 42,
    device: str = "cpu",
    return_bundle: Optional[bool] = None,
    out: Optional[str] = None,
    export_format: str = "pt",
    **kwargs: Any,
) -> Any:
    """Generate synthetic LLM operand(s) directly in memory without saving to disk (unless ``out`` is given).

    Returns:
      - **Single tensor** (default): returns ``torch.Tensor`` directly when ``return_bundle`` is ``None``/``False``
        (pass ``return_bundle=True`` or ``pack_mxfp8=True`` / ``with_moe_groups=True`` to receive the full metadata dict).
      - **Coherent 3-MatMul triplet** (when ``mode="triplet"``, ``preset`` in ``TRIPLET_PRESETS``, or ``module=...``):
        returns ``{"X", "W", "dY", "group_list", "group_ends", "fwd", "dgrad", "wgrad", ...}`` directly in memory.
      - **Cancellation pair** (``mode="cancel_pair"`` or ``preset="cancel_pair"``):
        returns ``{"A", "B", "ref_fp64", ...}``.

    Examples::

        # Single tensor -> returns torch.Tensor directly (no file saved)
        x = gen_data(preset="kimi_down_act", shape=(1024, 3072))
        g = gen_data(dist="student_t", shape=(512, 2048), rms=1e-4, outlier_pattern="row")
        a = gen_data(profiles="profiles.json", key="attn.wq_a|activation|forward")

        # Coherent 3-MatMul triplet (Fwd / dgrad / wgrad) -> returns dict of tensors
        pkg = gen_data(preset="kimi_l92_fallback_triplet", M=1024, compute_ref=True)
        X, W, dY, group_list = pkg["X"], pkg["W"], pkg["dY"], pkg["group_list"]
    """
    gen = _get_cached_generator(profiles)
    spec: Dict[str, Any] = dict(kwargs)
    if preset is not None:
        spec["preset"] = preset
    if mode is not None:
        spec["mode"] = mode
    if key is not None:
        spec["key"] = key
    if module is not None:
        spec["module"] = module
    if shape is not None:
        spec["shape"] = [shape] if isinstance(shape, str) else list(shape)
    spec["dtype"] = dtype
    spec["seed"] = seed
    spec["device"] = device

    explicit_pack = bool(kwargs.get("pack_mxfp8", False))
    explicit_moe = bool(kwargs.get("with_moe_groups", False))
    is_multi = (
        mode in ("triplet", "cancel_pair")
        or (preset is not None and (str(preset) in TRIPLET_PRESETS or str(preset) == "cancel_pair"))
        or (module is not None and key is None)
    )
    # Avoid wasted MXFP8 packing on stress presets if caller wants a plain Tensor directly
    if (not is_multi) and (return_bundle is not True) and (not explicit_pack):
        spec.setdefault("pack_mxfp8", False)

    bundle = gen.generate_from_spec(spec)
    if out is not None:
        _export_bundle(bundle, out, export_format=export_format)

    if is_multi or "tensor" not in bundle:
        return bundle
    if return_bundle is True or (return_bundle is None and (explicit_pack or explicit_moe)):
        return bundle
    return bundle["tensor"]


def gen_matmul_data(
    preset: Optional[str] = None,
    *,
    profiles: Optional[str] = None,
    module: Optional[str] = None,
    precision: Optional[str] = None,
    step: Optional[int | str] = None,
    layer: Optional[int | str] = None,
    rank: Optional[int | str] = None,
    M: Optional[int] = None,
    C_in: Optional[int] = None,
    C_out: Optional[int] = None,
    num_experts: Optional[int] = None,
    weight_layout: str = "in_out",
    dtype: str = "bfloat16",
    seed: int = 42,
    device: str = "cpu",
    x_spec: Optional[Dict[str, Any]] = None,
    w_spec: Optional[Dict[str, Any]] = None,
    dy_spec: Optional[Dict[str, Any]] = None,
    group_ends: Optional[Sequence[int]] = None,
    moe_unaligned: Optional[bool] = None,
    preserve_fp8_grid: Optional[bool] = None,
    align_zero_rows: bool = True,
    spectral_coupling: float | str = 0.0,
    spectral_rank: int = 32,
    target_gamma_fwd: Optional[float] = None,
    target_gamma_dgrad: Optional[float] = None,
    compute_ref: bool = False,
    ref_dtype: str = "fp32",
    pack_mxfp8: bool = False,
    fp8_dtype: str = "float8_e4m3fn",
    scale_rule: Optional[str] = None,
    out: Optional[str] = None,
    export_format: str = "pt",
) -> Dict[str, Any]:
    """Generate a coherent 3-MatMul ``(X, W, dY, group_list)`` bundle in memory for ``Fwd / dgrad / wgrad``."""
    gen = _get_cached_generator(profiles)
    bundle = gen.generate_matmul_triplet(
        preset=preset,
        module=module,
        precision=precision,
        step=step,
        layer=layer,
        rank=rank,
        M=M,
        C_in=C_in,
        C_out=C_out,
        num_experts=num_experts,
        weight_layout=weight_layout,
        dtype=dtype,
        seed=seed,
        device=device,
        x_spec=x_spec,
        w_spec=w_spec,
        dy_spec=dy_spec,
        group_ends=group_ends,
        moe_unaligned=moe_unaligned,
        preserve_fp8_grid=preserve_fp8_grid,
        align_zero_rows=align_zero_rows,
        spectral_coupling=spectral_coupling,
        spectral_rank=spectral_rank,
        target_gamma_fwd=target_gamma_fwd,
        target_gamma_dgrad=target_gamma_dgrad,
        compute_ref=compute_ref,
        ref_dtype=ref_dtype,
        pack_mxfp8=pack_mxfp8,
        fp8_dtype=fp8_dtype,
        scale_rule=scale_rule,
    )
    if out is not None:
        _export_bundle(bundle, out, export_format=export_format)
    return bundle


def _export_bundle(bundle: Dict[str, Any], out_path: str, export_format: str = "pt") -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if export_format == "npy":
        if "tensor" in bundle:
            save_torch_as_npy(bundle["tensor"], out_path)
            return out_path
        stem = out_path[:-4] if out_path.endswith(".npy") else out_path
        if bundle.get("mode") == "triplet":
            for k in ("X", "W", "dY"):
                save_torch_as_npy(bundle[k], f"{stem}_{k}.npy")
            if bundle.get("group_list") is not None:
                save_torch_as_npy(bundle["group_list"], f"{stem}_group_list.npy")
            if isinstance(bundle.get("ref"), dict):
                for rk, rv in bundle["ref"].items():
                    save_torch_as_npy(rv, f"{stem}_ref_{rk}.npy")
            return f"{stem}_X.npy"
        for k in ("A", "B", "ref_fp64"):
            if k in bundle:
                save_torch_as_npy(bundle[k], f"{stem}_{k}.npy")
        return f"{stem}_A.npy"
    torch.save(bundle, out_path)
    return out_path


def run_batch_config(config_path: str, default_profiles: Optional[str] = None, out_dir_override: Optional[str] = None) -> Dict[str, Any]:
    """Generate a full suite of synthetic cases from a JSON or YAML config file and write ``suite_manifest.json``."""
    cfg = load_config_file(config_path)
    defaults: Dict[str, Any] = dict(cfg.get("defaults") or {})
    out_dir = out_dir_override or cfg.get("out_dir") or "./output/gen_suite"
    os.makedirs(out_dir, exist_ok=True)

    # Cache OperandGenerator instances by profiles path
    gen_cache: Dict[Optional[str], OperandGenerator] = {}

    def _get_gen(p: Optional[str]) -> OperandGenerator:
        key = p or default_profiles
        if key not in gen_cache:
            gen_cache[key] = OperandGenerator(key if (key and os.path.isfile(key)) else None)
        return gen_cache[key]

    manifest_cases: List[Dict[str, Any]] = []
    for idx, raw_case in enumerate(cfg.get("cases", [])):
        case_spec = {**defaults, **raw_case}
        case_name = str(case_spec.get("name") or f"case_{idx:03d}")
        export_fmt = str(case_spec.get("export_format", "pt")).lower()
        gen = _get_gen(case_spec.pop("profiles", None))
        bundle = gen.generate_from_spec(case_spec)

        ext = ".npy" if export_fmt == "npy" else ".pt"
        out_file = case_spec.get("out") or os.path.join(out_dir, f"{case_name}{ext}")
        saved_path = _export_bundle(bundle, out_file, export_format=export_fmt)

        entry: Dict[str, Any] = {
            "name": case_name,
            "file": saved_path,
            "mode": bundle.get("mode"),
            "dtype": bundle.get("dtype"),
            "key": bundle.get("key", bundle.get("label", case_name)),
        }
        if "tensor" in bundle:
            t = bundle["tensor"].float()
            entry["shape"] = bundle["shape"]
            entry["rms"] = round(float(safe_rms(t).item()), 8)
            entry["absmax"] = round(float(t.abs().max().item()), 8)
            entry["zero_ratio"] = round(float((t == 0).float().mean().item()), 6)
            entry["bf16_sqnr_db"] = eval_bf16_metrics(t)["sqnr_db"]
            entry["mxfp8_sqnr_neg1_db"] = eval_mxfp8_axis_metrics(t, axis=-1)["sqnr_db"]
            if t.ndim >= 2:
                entry["mxfp8_sqnr_neg2_db"] = eval_mxfp8_axis_metrics(t, axis=-2, group_ends=bundle.get("group_ends"))["sqnr_db"]
            entry["group_ends"] = bundle.get("group_ends")
        elif bundle.get("mode") == "triplet":
            entry["architecture"] = bundle.get("architecture")
            entry["shapes"] = bundle["shapes"]
            entry["group_ends"] = bundle.get("group_ends")
            entry["X_rms"] = round(float(safe_rms(bundle["X"]).item()), 8)
            entry["W_rms"] = round(float(safe_rms(bundle["W"]).item()), 8)
            entry["dY_rms"] = round(float(safe_rms(bundle["dY"]).item()), 8)
        else:
            entry["A_shape"] = list(bundle["A"].shape)
            entry["B_shape"] = list(bundle["B"].shape)
            entry["ref_rms"] = round(float(bundle["ref_fp64"].pow(2).mean().sqrt().item()), 8)

        manifest_cases.append(entry)
        print(f"[batch] [{idx+1}/{len(cfg.get('cases', []))}] {case_name} -> {saved_path}")

    suite_manifest = {
        "schema": "llm_gen_suite_v1",
        "source_config": config_path,
        "num_cases": len(manifest_cases),
        "cases": manifest_cases,
    }
    manifest_path = os.path.join(out_dir, "suite_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(suite_manifest, f, indent=2, ensure_ascii=False)
    print(f"[batch] Completed {len(manifest_cases)} cases. Manifest: {manifest_path}")
    return suite_manifest


def main(argv: Optional[List[str]] = None) -> None:
    all_preset_names = sorted(set(list_presets()) | set(list_triplet_presets()))
    ap = argparse.ArgumentParser(
        description="Generate synthetic BF16/FP16/FP32/MXFP8 LLM operands or coherent 3-MatMul triplets (in-memory unless --out is passed)."
    )
    # Batch / listing / profile args
    ap.add_argument("--config", default=None, help="JSON or YAML batch suite config file")
    ap.add_argument("--profiles", default=os.environ.get("LLM_PROFILES", "./output/profiles.json"), help="Path to profiles.json")
    ap.add_argument("--list", action="store_true", help="List layer_all profile keys in --profiles")
    ap.add_argument("--list-layers", action="store_true", help="List layer_XX|rank_all profile keys in --profiles")
    ap.add_argument("--list-presets", action="store_true", help="List built-in single-tensor & 3-MatMul triplet presets and exit")
    ap.add_argument("--list-triplet-presets", action="store_true", help="List built-in 3-MatMul triplet presets and exit")
    ap.add_argument("--preset", default=None, choices=all_preset_names, help="Curated single-tensor or 3-MatMul triplet preset")
    ap.add_argument("--mode", default=None, choices=["profile", "realistic", "parametric", "triplet", "stress", "cancel_pair"])
    ap.add_argument("--key", default=None, help="Profile key (exact, unique substring, or 'random')")
    ap.add_argument("--key-filter", default=None, help="Substring filter when --key random")

    # 3-MatMul triplet options
    ap.add_argument("--module", default=None, help="[triplet] Profile module name (e.g. ffn.experts.down_proj)")
    ap.add_argument("--precision", default=None, help="[triplet] Profile precision filter (e.g. bf16, fp32)")
    ap.add_argument("--step", default=None, help="[triplet] Profile step filter (e.g. 30, 185)")
    ap.add_argument("--layer", default=None, help="[triplet] Profile layer filter (e.g. 0, 1, 92)")
    ap.add_argument("--M", type=int, default=None, help="[triplet] Token count M")
    ap.add_argument("--C-in", dest="C_in", type=int, default=None, help="[triplet] Input channel dim C_in")
    ap.add_argument("--C-out", dest="C_out", type=int, default=None, help="[triplet] Output channel dim C_out")
    ap.add_argument("--num-experts", type=int, default=None, help="[triplet] Expert count E (0=dense, >0=MoE)")
    ap.add_argument("--weight-layout", default="in_out", choices=["in_out", "out_in"], help="[triplet] W shape [C_in,C_out] vs [C_out,C_in]")
    ap.add_argument("--moe-unaligned", action="store_true", help="[triplet] Force adversarial non-32/64 MoE group lengths")
    ap.add_argument(
        "--spectral-coupling",
        default=None,
        help="[triplet] Subspace alignment: 'auto' (from profiles.json module_coupling) or fixed float (0..0.95)",
    )
    ap.add_argument("--spectral-rank", type=int, default=None, help="[triplet] Subspace rank for --spectral-coupling (default: 32)")
    ap.add_argument("--target-gamma-fwd", type=float, default=None, help="[triplet] Exact target Fwd spectral gain gamma_fwd")
    ap.add_argument("--target-gamma-dgrad", type=float, default=None, help="[triplet] Exact target dgrad spectral gain gamma_dgrad")
    ap.add_argument("--compute-ref", action="store_true", help="[triplet] Also compute FP32/FP64 Fwd/dgrad/wgrad golden reference")

    # Core shape & precision
    ap.add_argument("--shape", nargs="+", default=None, help="Target shape, e.g. '4096 2304' or '4096,2304'")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--seed", type=int, default=42)

    # Parametric distribution controls
    ap.add_argument("--dist", default=None, choices=BASE_DISTRIBUTIONS, help="Base parametric distribution")
    ap.add_argument("--outlier-pattern", default=None, choices=OUTLIER_PATTERNS, help="Unified 5-type outlier pattern (col/row/dual/isolated/uniform)")
    ap.add_argument("--mean", type=float, default=None)
    ap.add_argument("--std", type=float, default=None)
    ap.add_argument("--rms", type=float, default=None, help="Optional target RMS rescaling")
    ap.add_argument("--low", type=float, default=None, help="[uniform] lower bound")
    ap.add_argument("--high", type=float, default=None, help="[uniform] upper bound")
    ap.add_argument("--df", type=float, default=None, help="[student_t / skew_normal] degrees of freedom / tail heaviness")
    ap.add_argument("--skew", type=float, default=None, help="[skew_normal] skewness parameter alpha")
    ap.add_argument("--bimodal-sep", type=float, default=None, help="[bimodal] mode separation")
    ap.add_argument("--sparsity", type=float, default=None, help="[sparse_normal] zero probability")

    # Profile scaling & fidelity controls
    ap.add_argument("--scale-mult", type=float, default=None, help="Post-generation scalar multiplier")
    ap.add_argument("--mean-shift", type=float, default=None, help="Post-generation additive shift")
    ap.add_argument("--outlier-scale", type=float, default=None, help="Amplify >3-sigma profile tails by this factor")
    ap.add_argument("--no-calibrate-marginal", action="store_true", help="Disable Empirical Copula calibration")
    ap.add_argument("--no-preserve-fp8-grid", action="store_true", help="Disable FP8-grid checkpoint residual synthesis")

    # Directional row / column / architectural / isolated-spike controls
    ap.add_argument("--col-scale-mode", default=None, choices=["none", "lognormal", "pareto", "outlier_cols", "gradient"])
    ap.add_argument("--col-scale-sigma", type=float, default=None)
    ap.add_argument("--col-outlier-ratio", type=float, default=None)
    ap.add_argument("--col-outlier-mult", type=float, default=None)
    ap.add_argument("--col-bias-std", type=float, default=None)
    ap.add_argument("--col-dc-ratio", type=float, default=None, help="Fraction of columns with strong same-sign DC bias")
    ap.add_argument("--col-dc-strength", type=float, default=None, help="Target |mean|/rms for DC-biased columns (0..0.99)")
    ap.add_argument("--col-dc-sign", default=None, choices=["both", "pos", "neg"])
    ap.add_argument("--periodic-col-stride", type=int, default=None, help="RoPE/head periodic column stride (e.g. 256)")
    ap.add_argument("--periodic-col-offsets", nargs="+", type=int, default=None, help="Offsets inside periodic stride (e.g. 192 193)")
    ap.add_argument("--periodic-col-mult", type=float, default=None, help="Scale multiplier at periodic column offsets")
    ap.add_argument("--twin-col-corr", type=float, default=None, help="SwiGLU +H front/back column scale correlation (0..0.99)")
    ap.add_argument("--row-scale-mode", default=None, choices=["none", "lognormal", "pareto", "outlier_rows", "first_row_burst", "gradient"])
    ap.add_argument("--row-scale-sigma", type=float, default=None)
    ap.add_argument("--row-outlier-ratio", type=float, default=None)
    ap.add_argument("--row-outlier-mult", type=float, default=None)
    ap.add_argument("--row0-mult", type=float, default=None, help="Explicit Token-0 first-row burst multiplier")
    ap.add_argument("--zero-row-ratio", type=float, default=None)
    ap.add_argument("--zero-row-mode", default=None, choices=["tail", "head", "bands", "scattered"])
    ap.add_argument("--zero-row-scattered", action="store_true", help="Scatter zero rows randomly instead of contiguous block")
    ap.add_argument("--zero-col-ratio", type=float, default=None)
    ap.add_argument("--elem-zero-ratio", type=float, default=None)
    ap.add_argument("--block-crest-ratio", type=float, default=None)
    ap.add_argument("--block-crest-mult", type=float, default=None)
    ap.add_argument("--block-crest-axis", type=int, default=None)
    ap.add_argument("--isolated-spike-ratio", type=float, default=None, help="Fraction of isolated random 2D extreme spikes")
    ap.add_argument("--isolated-spike-mult", type=float, default=None, help="Amplitude multiplier (x RMS) of isolated spikes")
    ap.add_argument("--isolated-spike-sign", default=None, choices=["both", "pos", "neg"])

    # Fine-grained outlier injection
    ap.add_argument("--outlier-mode", default=None, choices=["none", "element", "row", "col", "block_head", "block_random"])
    ap.add_argument("--outlier-ratio", type=float, default=None)
    ap.add_argument("--outlier-count", type=int, default=None)
    ap.add_argument("--outlier-mult", type=float, default=None)
    ap.add_argument("--outlier-abs", type=float, default=None)
    ap.add_argument("--outlier-sign", default=None, choices=["both", "pos", "neg"])

    # Stress & MXFP8 packing & export
    ap.add_argument(
        "--stress-kind",
        default=None,
        choices=["bf16_edge", "e8m0_boundary", "high_crest", "zero_and_subnormal", "moe_unaligned_groups"],
    )
    ap.add_argument("--stress-fraction", type=float, default=None)
    ap.add_argument("--with-moe-groups", action="store_true")
    ap.add_argument("--pack-mxfp8", action="store_true", help="Also pack Ascend MXFP8 payload_u8 + scale_u8")
    ap.add_argument("--quant-axis", type=int, default=None)
    ap.add_argument("--fp8-dtype", default="float8_e4m3fn", choices=["float8_e4m3fn", "float8_e5m2"])
    ap.add_argument("--scale-rule", default=None, choices=["ocp_floor", "ceil"])
    ap.add_argument("--export-format", default="pt", choices=["pt", "npy"])
    ap.add_argument("--out", default=None, help="Optional output file path (.pt or .npy); omitted = in-memory dry run")
    args = ap.parse_args(argv)

    if args.list_triplet_presets:
        for name in list_triplet_presets():
            print(f"{name:28s} | {TRIPLET_PRESETS[name]['description']}")
        return

    if args.list_presets:
        print("=== Single-Tensor Presets ===")
        for name in list_presets():
            print(f"{name:28s} | {PRESETS[name]['description']}")
        print("\n=== 3-MatMul (Fwd/dgrad/wgrad) Triplet Presets ===")
        for name in list_triplet_presets():
            print(f"{name:28s} | {TRIPLET_PRESETS[name]['description']}")
        return

    if args.config:
        run_batch_config(args.config, default_profiles=args.profiles, out_dir_override=args.out)
        return

    if args.list or args.list_layers:
        gen = OperandGenerator(args.profiles)
        keys = sorted(gen.layer_rank_all.keys()) if args.list_layers else gen.list_keys()
        for k in keys:
            print(k)
        return

    spec: Dict[str, Any] = {
        "preset": args.preset,
        "mode": args.mode,
        "key": args.key,
        "key_filter": args.key_filter,
        "module": args.module,
        "precision": args.precision,
        "step": args.step,
        "layer": args.layer,
        "M": args.M,
        "C_in": args.C_in,
        "C_out": args.C_out,
        "num_experts": args.num_experts,
        "weight_layout": args.weight_layout,
        "shape": args.shape,
        "dtype": args.dtype,
        "device": args.device,
        "seed": args.seed,
        "dist": args.dist,
        "outlier_pattern": args.outlier_pattern,
        "mean": args.mean,
        "std": args.std,
        "rms": args.rms,
        "low": args.low,
        "high": args.high,
        "df": args.df,
        "skew": args.skew,
        "bimodal_sep": args.bimodal_sep,
        "sparsity": args.sparsity,
        "scale_mult": args.scale_mult,
        "mean_shift": args.mean_shift,
        "outlier_scale": args.outlier_scale,
        "col_scale_mode": args.col_scale_mode,
        "col_scale_sigma": args.col_scale_sigma,
        "col_outlier_ratio": args.col_outlier_ratio,
        "col_outlier_mult": args.col_outlier_mult,
        "col_bias_std": args.col_bias_std,
        "col_dc_ratio": args.col_dc_ratio,
        "col_dc_strength": args.col_dc_strength,
        "col_dc_sign": args.col_dc_sign,
        "periodic_col_stride": args.periodic_col_stride,
        "periodic_col_offsets": args.periodic_col_offsets,
        "periodic_col_mult": args.periodic_col_mult,
        "twin_col_corr": args.twin_col_corr,
        "row_scale_mode": args.row_scale_mode,
        "row_scale_sigma": args.row_scale_sigma,
        "row_outlier_ratio": args.row_outlier_ratio,
        "row_outlier_mult": args.row_outlier_mult,
        "row0_mult": args.row0_mult,
        "zero_row_ratio": args.zero_row_ratio,
        "zero_row_mode": args.zero_row_mode,
        "zero_col_ratio": args.zero_col_ratio,
        "elem_zero_ratio": args.elem_zero_ratio,
        "block_crest_ratio": args.block_crest_ratio,
        "block_crest_mult": args.block_crest_mult,
        "block_crest_axis": args.block_crest_axis,
        "isolated_spike_ratio": args.isolated_spike_ratio,
        "isolated_spike_mult": args.isolated_spike_mult,
        "isolated_spike_sign": args.isolated_spike_sign,
        "outlier_mode": args.outlier_mode,
        "outlier_ratio": args.outlier_ratio,
        "outlier_count": args.outlier_count,
        "outlier_mult": args.outlier_mult,
        "outlier_abs": args.outlier_abs,
        "outlier_sign": args.outlier_sign,
        "stress_kind": args.stress_kind,
        "stress_fraction": args.stress_fraction,
        "quant_axis": args.quant_axis,
        "fp8_dtype": args.fp8_dtype,
        "scale_rule": args.scale_rule,
    }
    if args.no_calibrate_marginal:
        spec["calibrate_marginal"] = False
    if args.no_preserve_fp8_grid:
        spec["preserve_fp8_grid"] = False
    if args.zero_row_scattered:
        spec["zero_row_contiguous"] = False
    if args.with_moe_groups:
        spec["with_moe_groups"] = True
    if args.moe_unaligned:
        spec["moe_unaligned"] = True
    if args.spectral_coupling is not None:
        spec["spectral_coupling"] = args.spectral_coupling
    if args.spectral_rank is not None:
        spec["spectral_rank"] = args.spectral_rank
    if args.target_gamma_fwd is not None:
        spec["target_gamma_fwd"] = args.target_gamma_fwd
    if args.target_gamma_dgrad is not None:
        spec["target_gamma_dgrad"] = args.target_gamma_dgrad
    if args.compute_ref:
        spec["compute_ref"] = True
    if args.pack_mxfp8:
        spec["pack_mxfp8"] = True

    needs_profiles = (
        bool(args.key)
        or (bool(args.module) and not args.preset)
        or (str(args.spectral_coupling or "").strip().lower() == "auto")
    )
    gen = OperandGenerator(args.profiles if needs_profiles else None)
    bundle = gen.generate_from_spec(spec)

    if bundle.get("mode") == "triplet":
        print(
            f"[gen_data] triplet={bundle['label']} arch={bundle['architecture']} dtype={bundle['dtype']} "
            f"X={bundle['shapes']['X']} W={bundle['shapes']['W']} dY={bundle['shapes']['dY']} "
            f"group_ends={bundle['group_ends']}"
        )
        print(
            f"  RMS: X={safe_rms(bundle['X']).item():.4e}, W={safe_rms(bundle['W']).item():.4e}, "
            f"dY={safe_rms(bundle['dY']).item():.4e}"
        )
        sc_meta = bundle.get("spectral_coupling") or {}
        if sc_meta.get("mode") not in (None, "none"):
            print(
                f"  spectral_coupling: mode={sc_meta['mode']} target_gamma_fwd={sc_meta.get('target_gamma_fwd')} "
                f"target_gamma_dgrad={sc_meta.get('target_gamma_dgrad')} strength={sc_meta.get('strength')}"
            )
        if "ref" in bundle:
            r = bundle["ref"]
            print(
                f"  ref: Y_rms={safe_rms(r['Y']).item():.4e}, dX_rms={safe_rms(r['dX']).item():.4e}, "
                f"dW_rms={safe_rms(r['dW']).item():.4e}"
            )
    elif bundle.get("mode") == "cancel_pair":
        print(
            f"[gen_data] cancel_pair A={list(bundle['A'].shape)}, B={list(bundle['B'].shape)}, "
            f"dtype={bundle['dtype']}, ref_rms={bundle['ref_fp64'].pow(2).mean().sqrt().item():.4e}"
        )
    else:
        t = bundle["tensor"].float()
        bf = eval_bf16_metrics(t)
        print(
            f"[gen_data] key={bundle['key']} mode={bundle['mode']} shape={bundle['shape']} dtype={bundle['dtype']} "
            f"rms={safe_rms(t).item():.4e} absmax={t.abs().max().item():.4e} "
            f"bf16_sqnr={bf['sqnr_db']:.1f}dB group_ends={bundle['group_ends']}"
        )
        if "mxfp8" in bundle:
            m = bundle["mxfp8"]
            print(
                f"  mxfp8: axis={m['axis']} grouped={m['grouped']} rule={m['scale_rule']} "
                f"payload={list(m['payload_u8'].shape)} scale={list(m['scale_u8'].shape)} "
                f"clip={m['clipped_rate']*100:.4f}%"
            )

    if args.out:
        saved = _export_bundle(bundle, args.out, export_format=args.export_format)
        print(f"[gen_data] Saved to {saved}")


if __name__ == "__main__":
    main()
