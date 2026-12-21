"""Configurable multi-mode LLM operand generator (BF16 / FP16 / FP32 / Ascend MXFP8).

Engines:
  1. ``profile`` (alias ``realistic``): Profile-driven synthesis from any model's ``profiles.json``
     (DeepSeek V4.1, Qwen2.5, etc.), supporting random profile sampling + optional custom overrides
     (scaling, directional structure, outlier injection, FP8-grid toggle).
  2. ``parametric``: Standalone distribution engine supporting 10 base distributions, directional
     row/column/block-32 structural modulation, contiguous/scattered zero masks, and fine-grained
     outlier injection.
  3. ``preset``: 18 curated presets (DeepSeek, calibrated Qwen2.5-3B, channel/token outliers, BF16/MXFP8 edges)
     composable with arbitrary parameter overrides.
  4. ``stress`` & ``cancel_pair``: Targeted BF16 & MXFP8 hardware corner cases (``bf16_edge``,
     ``e8m0_boundary``, ``high_crest``, ``zero_and_subnormal``, ``moe_unaligned_groups``, ``cancel_pair``).
  5. Batch generation via JSON or YAML config files (``--config suite.json|suite.yaml``),
     exporting ``.pt`` or ``.npy`` tensors plus a measured ``suite_manifest.json``.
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
from .presets import BASE_DISTRIBUTIONS, PRESETS, get_preset, list_presets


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


def _apply_directional_structure(
    x: torch.Tensor,
    gen: torch.Generator,
    col_scale_mode: str = "none",
    col_scale_sigma: float = 0.4,
    col_outlier_ratio: float = 0.02,
    col_outlier_mult: float = 10.0,
    col_bias_std: float = 0.0,
    row_scale_mode: str = "none",
    row_scale_sigma: float = 0.4,
    row_outlier_ratio: float = 0.02,
    row_outlier_mult: float = 10.0,
    zero_row_ratio: float = 0.0,
    zero_row_contiguous: bool = True,
    zero_col_ratio: float = 0.0,
    elem_zero_ratio: float = 0.0,
    block_crest_ratio: float = 0.0,
    block_crest_mult: float = 12.0,
    block_crest_axis: int = -1,
    block_size: int = 32,
) -> torch.Tensor:
    """Apply directional row/column/block-level structural features to a 2D/3D float32 tensor."""
    if x.ndim < 2:
        return x
    orig_ndim = x.ndim
    X = x.unsqueeze(0).clone() if orig_ndim == 2 else x.clone()
    E, M, C = X.shape
    device = X.device

    # 1. Column (channel) directional scaling & bias
    if col_scale_mode != "none":
        if col_scale_mode == "lognormal":
            sc = torch.exp(torch.randn((E, 1, C), generator=gen, device=device) * col_scale_sigma)
        elif col_scale_mode == "pareto":
            u = torch.rand((E, 1, C), generator=gen, device=device).clamp(1e-4, 1.0)
            sc = u.pow(-col_scale_sigma).clamp(max=max(col_outlier_mult, 20.0))
        elif col_scale_mode == "outlier_cols":
            sc = torch.ones((E, 1, C), device=device)
            n_oc = max(1, int(round(C * col_outlier_ratio)))
            for e in range(E):
                idx = torch.randperm(C, generator=gen, device=device)[:n_oc]
                sc[e, 0, idx] = col_outlier_mult
        elif col_scale_mode == "gradient":
            ramp = torch.linspace(1.0 / max(col_outlier_mult, 1.0), max(col_outlier_mult, 1.0), C, device=device)
            sc = ramp.view(1, 1, C).expand(E, 1, C)
        else:
            raise ValueError(f"Unknown col_scale_mode: {col_scale_mode}")
        X = X * sc

    if col_bias_std > 0.0:
        cur_rms = X.pow(2).mean().sqrt().clamp_min(1e-12)
        bias = torch.randn((E, 1, C), generator=gen, device=device) * (col_bias_std * cur_rms)
        X = X + bias

    # 2. Row (token) directional scaling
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

    # 3. Intra-block Crest Factor spikes along chosen axis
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

    # 4. Structural & element sparsity masks
    if zero_col_ratio > 0.0:
        n_zc = min(C - 1, max(1, int(round(C * zero_col_ratio)))) if C > 1 else 0
        if n_zc > 0:
            for e in range(E):
                perm = torch.randperm(C, generator=gen, device=device)[:n_zc]
                X[e, :, perm] = 0.0

    if zero_row_ratio > 0.0:
        n_zr = min(M - 1, max(1, int(round(M * zero_row_ratio)))) if M > 1 else 0
        if n_zr > 0:
            if zero_row_contiguous:
                X[:, M - n_zr :, :] = 0.0
            else:
                for e in range(E):
                    perm = torch.randperm(M, generator=gen, device=device)[:n_zr]
                    X[e, perm, :] = 0.0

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
        result: Dict[str, Any] = {
            "key": key,
            "mode": mode,
            "dtype": dtype,
            "shape": list(tensor_out.shape),
            "tensor": tensor_out,
            "group_ends": group_ends,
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
        row_scale_mode: str = "none",
        row_scale_sigma: float = 0.4,
        row_outlier_ratio: float = 0.02,
        row_outlier_mult: float = 10.0,
        zero_row_ratio: float = 0.0,
        zero_row_contiguous: bool = True,
        zero_col_ratio: float = 0.0,
        elem_zero_ratio: float = 0.0,
        block_crest_ratio: float = 0.0,
        block_crest_mult: float = 12.0,
        block_crest_axis: int = -1,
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
        """Generate a custom parametric tensor with directional features and controllable outlier injection."""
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
            row_scale_mode=row_scale_mode,
            row_scale_sigma=row_scale_sigma,
            row_outlier_ratio=row_outlier_ratio,
            row_outlier_mult=row_outlier_mult,
            zero_row_ratio=zero_row_ratio,
            zero_row_contiguous=zero_row_contiguous,
            zero_col_ratio=zero_col_ratio,
            elem_zero_ratio=elem_zero_ratio,
            block_crest_ratio=block_crest_ratio,
            block_crest_mult=block_crest_mult,
            block_crest_axis=block_crest_axis,
        )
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
        # Optional post-profile directional / outlier customization
        col_scale_mode: str = "none",
        col_scale_sigma: float = 0.4,
        col_outlier_ratio: float = 0.02,
        col_outlier_mult: float = 10.0,
        col_bias_std: float = 0.0,
        row_scale_mode: str = "none",
        row_scale_sigma: float = 0.4,
        row_outlier_ratio: float = 0.02,
        row_outlier_mult: float = 10.0,
        zero_row_ratio: float = 0.0,
        zero_row_contiguous: bool = True,
        zero_col_ratio: float = 0.0,
        elem_zero_ratio: float = 0.0,
        block_crest_ratio: float = 0.0,
        block_crest_mult: float = 12.0,
        block_crest_axis: int = -1,
        outlier_mode: str = "none",
        outlier_ratio: float = 0.001,
        outlier_count: Optional[int] = None,
        outlier_mult: float = 15.0,
        outlier_abs: Optional[float] = None,
        outlier_sign: str = "both",
    ) -> Dict[str, Any]:
        """Generate a profile-driven synthetic tensor (DeepSeek / Qwen / any profiled model) with optional overrides."""
        device = normalize_device(device)
        resolved_key, prof = self.get_profile(key, seed=seed, key_filter=key_filter)
        gm = prof["generative_model"]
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
        b_c_norm = sample_empirical_cdf((E, 1, C), q_struct, gm["chan_norm_bias_quantiles"], generator=gen, device=device)
        b_c = b_c_norm * s_c

        s_r = self._sample_two_level_scale(E, M, q_struct, gm["row_log_scale"], gen, device).unsqueeze(-1)
        r0_ratio = float(gm.get("row0_scale_ratio", 1.0))
        if E == 1 and M > 1 and r0_ratio > 2.0:
            s_r[0, 0, 0] = s_r[0, :, 0].median() * r0_ratio

        Z = sample_empirical_cdf((E, M, C), q_core, gm["z_core_quantiles"], generator=gen, device=device)
        X = (Z * s_r) * s_c + b_c

        if calibrate_marginal and "global_core_quantiles" in gm and len(gm["global_core_quantiles"]) == len(q_core):
            X = align_marginal_quantiles(X, q_core, gm["global_core_quantiles"])

        if scale_mult != 1.0:
            X = X * float(scale_mult)
        if mean_shift != 0.0:
            X = X + float(mean_shift)
        if outlier_scale != 1.0:
            x_rms = X.pow(2).mean().sqrt().clamp_min(1e-12)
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
                if z_row_contig > 0.7:
                    X[:, M - n_zr :, :] = 0.0
                else:
                    for e in range(E):
                        perm = torch.randperm(M, generator=gen, device=device)[:n_zr]
                        X[e, perm, :] = 0.0

        z_elem_act = float(gm.get("exact_zero_ratio_active", gm.get("exact_zero_ratio", 0.0)))
        if z_elem_act > 0.01:
            active_mask = X.abs().amax(dim=-1, keepdim=True) > 0
            cur_z = float(((X == 0) & active_mask).float().sum().item() / max(float(active_mask.float().sum().item()) * C, 1.0))
            if z_elem_act > cur_z:
                p_drop = (z_elem_act - cur_z) / max(1.0 - cur_z, 1e-6)
                mask = (torch.rand(X.shape, generator=gen, device=device) < p_drop) & active_mask
                X = X.masked_fill(mask, 0.0)

        out = X.reshape(target_shape)

        # Optional directional / outlier overlays requested on top of real profile
        if any(
            [
                col_scale_mode != "none",
                col_bias_std > 0.0,
                row_scale_mode != "none",
                zero_row_ratio > 0.0,
                zero_col_ratio > 0.0,
                elem_zero_ratio > 0.0,
                block_crest_ratio > 0.0,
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
                row_scale_mode=row_scale_mode,
                row_scale_sigma=row_scale_sigma,
                row_outlier_ratio=row_outlier_ratio,
                row_outlier_mult=row_outlier_mult,
                zero_row_ratio=zero_row_ratio,
                zero_row_contiguous=zero_row_contiguous,
                zero_col_ratio=zero_col_ratio,
                elem_zero_ratio=elem_zero_ratio,
                block_crest_ratio=block_crest_ratio,
                block_crest_mult=block_crest_mult,
                block_crest_axis=block_crest_axis,
            )

        eff_axis = quant_axis if quant_axis is not None else -1
        if outlier_mode != "none":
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
            g_fp8 = grid_info.get("fp8_dtype", fp8_dtype)
            spec = FP8_SPECS[g_fp8]
            no_clip = grid_info.get(
                "no_clip_mantissa",
                float((prof.get("mxfp8_axis_neg1") or {}).get("clipped_rate", 1.0)) < 1e-5,
            )
            absmax = float(out.abs().max().item())
            if absmax > 0.0:
                g_scale = 2.0 ** (math.floor(math.log2(absmax)) - spec["max_exp"])
                q_dt = getattr(torch, g_fp8)
                q_fp8 = (out / g_scale).clamp(-spec["max_val"], spec["max_val"]).to(q_dt)
                if no_clip and g_fp8 == "float8_e4m3fn":
                    q_u8 = q_fp8.view(torch.uint8)
                    bad_m = ((q_u8 & 0x78) != 0) & ((q_u8 & 0x07) == 0x07)
                    q_fp8 = torch.where(bad_m, q_u8 - 1, q_u8).view(q_dt)
                out_snap = q_fp8.float() * g_scale
                m_rms = float(grid_info.get("moved_rms", 0.0))
                if m_rms > 0.0 and float(grid_info.get("moved_ratio", 0.0)) > 0.0:
                    out = out_snap + torch.randn(out_snap.shape, generator=gen, device=device) * (0.60 * m_rms)
                else:
                    out = out_snap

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

    def generate_from_spec(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """Unified dispatcher accepting a flat config dict (with optional ``preset``, ``mode``, ``dist``, ``key``, etc.)."""
        cfg: Dict[str, Any] = {}
        if spec.get("preset"):
            cfg.update(get_preset(str(spec["preset"])))
        cfg.update({k: v for k, v in spec.items() if v is not None and k != "preset"})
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
                col_scale_mode=str(cfg.get("col_scale_mode", "none")),
                col_scale_sigma=float(cfg.get("col_scale_sigma", 0.4)),
                col_outlier_ratio=float(cfg.get("col_outlier_ratio", 0.02)),
                col_outlier_mult=float(cfg.get("col_outlier_mult", 10.0)),
                col_bias_std=float(cfg.get("col_bias_std", 0.0)),
                row_scale_mode=str(cfg.get("row_scale_mode", "none")),
                row_scale_sigma=float(cfg.get("row_scale_sigma", 0.4)),
                row_outlier_ratio=float(cfg.get("row_outlier_ratio", 0.02)),
                row_outlier_mult=float(cfg.get("row_outlier_mult", 10.0)),
                zero_row_ratio=float(cfg.get("zero_row_ratio", 0.0)),
                zero_row_contiguous=bool(cfg.get("zero_row_contiguous", True)),
                zero_col_ratio=float(cfg.get("zero_col_ratio", 0.0)),
                elem_zero_ratio=float(cfg.get("elem_zero_ratio", 0.0)),
                block_crest_ratio=float(cfg.get("block_crest_ratio", 0.0)),
                block_crest_mult=float(cfg.get("block_crest_mult", 12.0)),
                block_crest_axis=int(cfg.get("block_crest_axis", -1)),
                outlier_mode=str(cfg.get("outlier_mode", "none")),
                outlier_ratio=float(cfg.get("outlier_ratio", 0.001)),
                outlier_count=int(cfg["outlier_count"]) if cfg.get("outlier_count") is not None else None,
                outlier_mult=float(cfg.get("outlier_mult", 15.0)),
                outlier_abs=float(cfg["outlier_abs"]) if cfg.get("outlier_abs") is not None else None,
                outlier_sign=str(cfg.get("outlier_sign", "both")),
                with_moe_groups=bool(cfg.get("with_moe_groups", False)),
                num_groups=int(cfg.get("num_groups", 4)),
                pack_mxfp8=bool(cfg.get("pack_mxfp8", False)),
                quant_axis=int(cfg.get("quant_axis", -1)),
                fp8_dtype=str(cfg.get("fp8_dtype", "float8_e4m3fn")),
                scale_rule=str(cfg.get("scale_rule", self.default_scale_rule)),
                label=name or (f"preset|{spec['preset']}" if spec.get("preset") else None),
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
            col_scale_mode=str(cfg.get("col_scale_mode", "none")),
            col_scale_sigma=float(cfg.get("col_scale_sigma", 0.4)),
            col_outlier_ratio=float(cfg.get("col_outlier_ratio", 0.02)),
            col_outlier_mult=float(cfg.get("col_outlier_mult", 10.0)),
            col_bias_std=float(cfg.get("col_bias_std", 0.0)),
            row_scale_mode=str(cfg.get("row_scale_mode", "none")),
            row_scale_sigma=float(cfg.get("row_scale_sigma", 0.4)),
            row_outlier_ratio=float(cfg.get("row_outlier_ratio", 0.02)),
            row_outlier_mult=float(cfg.get("row_outlier_mult", 10.0)),
            zero_row_ratio=float(cfg.get("zero_row_ratio", 0.0)),
            zero_row_contiguous=bool(cfg.get("zero_row_contiguous", True)),
            zero_col_ratio=float(cfg.get("zero_col_ratio", 0.0)),
            elem_zero_ratio=float(cfg.get("elem_zero_ratio", 0.0)),
            block_crest_ratio=float(cfg.get("block_crest_ratio", 0.0)),
            block_crest_mult=float(cfg.get("block_crest_mult", 12.0)),
            block_crest_axis=int(cfg.get("block_crest_axis", -1)),
            outlier_mode=str(cfg.get("outlier_mode", "none")),
            outlier_ratio=float(cfg.get("outlier_ratio", 0.001)),
            outlier_count=int(cfg["outlier_count"]) if cfg.get("outlier_count") is not None else None,
            outlier_mult=float(cfg.get("outlier_mult", 15.0)),
            outlier_abs=float(cfg["outlier_abs"]) if cfg.get("outlier_abs") is not None else None,
            outlier_sign=str(cfg.get("outlier_sign", "both")),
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


def _export_bundle(bundle: Dict[str, Any], out_path: str, export_format: str = "pt") -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if export_format == "npy":
        if "tensor" in bundle:
            save_torch_as_npy(bundle["tensor"], out_path)
            return out_path
        stem = out_path[:-4] if out_path.endswith(".npy") else out_path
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
            "key": bundle.get("key", case_name),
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
    ap = argparse.ArgumentParser(
        description="Generate synthetic BF16/FP16/FP32/MXFP8 LLM operands (profile, parametric, preset, stress, or batch config)."
    )
    # Batch / listing / profile args
    ap.add_argument("--config", default=None, help="JSON or YAML batch suite config file")
    ap.add_argument("--profiles", default=os.environ.get("LLM_PROFILES", "./output/profiles.json"), help="Path to profiles.json")
    ap.add_argument("--list", action="store_true", help="List layer_all profile keys in --profiles")
    ap.add_argument("--list-layers", action="store_true", help="List layer_XX|rank_all profile keys in --profiles")
    ap.add_argument("--list-presets", action="store_true", help="List built-in presets and exit")
    ap.add_argument("--preset", default=None, choices=list_presets(), help="Use a curated built-in preset (overridable by flags)")
    ap.add_argument("--mode", default=None, choices=["profile", "realistic", "parametric", "stress", "cancel_pair"])
    ap.add_argument("--key", default=None, help="Profile key (exact, unique substring, or 'random')")
    ap.add_argument("--key-filter", default=None, help="Substring filter when --key random")

    # Core shape & precision
    ap.add_argument("--shape", nargs="+", default=None, help="Target shape, e.g. '4096 2304' or '4096,2304'")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--seed", type=int, default=42)

    # Parametric distribution controls
    ap.add_argument("--dist", default=None, choices=BASE_DISTRIBUTIONS, help="Base parametric distribution")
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

    # Directional row / column / block structure controls
    ap.add_argument("--col-scale-mode", default=None, choices=["none", "lognormal", "pareto", "outlier_cols", "gradient"])
    ap.add_argument("--col-scale-sigma", type=float, default=None)
    ap.add_argument("--col-outlier-ratio", type=float, default=None)
    ap.add_argument("--col-outlier-mult", type=float, default=None)
    ap.add_argument("--col-bias-std", type=float, default=None)
    ap.add_argument("--row-scale-mode", default=None, choices=["none", "lognormal", "pareto", "outlier_rows", "first_row_burst", "gradient"])
    ap.add_argument("--row-scale-sigma", type=float, default=None)
    ap.add_argument("--row-outlier-ratio", type=float, default=None)
    ap.add_argument("--row-outlier-mult", type=float, default=None)
    ap.add_argument("--zero-row-ratio", type=float, default=None)
    ap.add_argument("--zero-row-scattered", action="store_true", help="Scatter zero rows randomly instead of contiguous block")
    ap.add_argument("--zero-col-ratio", type=float, default=None)
    ap.add_argument("--elem-zero-ratio", type=float, default=None)
    ap.add_argument("--block-crest-ratio", type=float, default=None)
    ap.add_argument("--block-crest-mult", type=float, default=None)
    ap.add_argument("--block-crest-axis", type=int, default=None)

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
    ap.add_argument("--out", default=None, help="Output file path (.pt or .npy), or output dir when using --config")
    args = ap.parse_args(argv)

    if args.list_presets:
        for name in list_presets():
            print(f"{name:24s} | {PRESETS[name]['description']}")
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
        "shape": args.shape,
        "dtype": args.dtype,
        "device": args.device,
        "seed": args.seed,
        "dist": args.dist,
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
        "row_scale_mode": args.row_scale_mode,
        "row_scale_sigma": args.row_scale_sigma,
        "row_outlier_ratio": args.row_outlier_ratio,
        "row_outlier_mult": args.row_outlier_mult,
        "zero_row_ratio": args.zero_row_ratio,
        "zero_col_ratio": args.zero_col_ratio,
        "elem_zero_ratio": args.elem_zero_ratio,
        "block_crest_ratio": args.block_crest_ratio,
        "block_crest_mult": args.block_crest_mult,
        "block_crest_axis": args.block_crest_axis,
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
    if args.pack_mxfp8:
        spec["pack_mxfp8"] = True

    needs_profiles = bool(args.key)
    gen = OperandGenerator(args.profiles if needs_profiles else None)
    bundle = gen.generate_from_spec(spec)

    if bundle.get("mode") == "cancel_pair":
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
