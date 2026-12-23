"""4-Level Closed-Loop Validator comparing real LLM operand dumps (DeepSeek-V4.1, Qwen2.5, Kimi-K3) against synthetic data.

Validation Levels:
  0. Bit-exact round-trip self-test of ``pack_ascend_mxfp8`` against official ``read_operands.expand_scale`` (if available)
     and internal ``expand_ascend_e8m0_scale`` (standard 2D/3D and MoE grouped non-aligned lengths + capacity tail).
  1. **Distribution Fidelity**: RMS ratio, normalized 1D Wasserstein (``W1/RMS``), excess kurtosis, skewness.
  2. **2D Spatial Fidelity**: Per-channel absmax W1, ``ChanMax/Med``, ``RowMax/Med``, Token-0 ratio (``Row0``),
     zero-row %, and Top-0.1% 2D attribution (``Col% / Row% / Iso%`` & 5-type pattern match).
  3. **Quantization Fidelity**: BF16 SQNR + bidirectional Ascend MXFP8 (``axis=-1`` & ``axis=-2``) SQNR,
     Block-32 ``CrestP99``, and E8M0 histogram L1 compared against a naive Gaussian baseline.
  4. **End-to-End 3-MatMul Precision Alignment**: Coherent ``(X, W, dY, group_ends)`` evaluation across
     ``Fwd (Y = X @ W)``, ``dgrad (dX = dY @ W^T)``, and ``wgrad (dW = X^T @ dY)`` comparing real vs
     synthetic vs naive Gaussian MXFP8 output SQNR & Rel-L2 error.
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from .adapters import KimiK3GmmAdapter, extract_dsv41_canonical_active, load_dsv41_reader, load_npy_as_torch
from .generator import OperandGenerator
from .matmul_sim import eval_three_matmul_precision, quick_spatial_metrics
from .metrics import (
    eval_bf16_metrics,
    eval_mxfp8_axis_metrics,
    expand_ascend_e8m0_scale,
    normalize_device,
    pack_ascend_mxfp8,
    safe_rms,
    wasserstein_1d,
)


def _hist_l1(h1: Dict[Any, float], h2: Dict[Any, float]) -> float:
    keys = set(map(int, h1.keys())) | set(map(int, h2.keys()))
    return sum(
        abs(float(h1.get(k, h1.get(str(k), 0.0))) - float(h2.get(k, h2.get(str(k), 0.0))))
        for k in keys
    )


def _infer_entry_snapshot(gen: OperandGenerator, keys: List[str]) -> Optional[str]:
    for k in keys:
        src = gen.per_layer[k].get("identity", {}).get("source_file", "")
        p = Path(src)
        for parent in p.parents:
            cand = parent / "entry_snapshot"
            if cand.is_dir():
                return str(cand)
    return None


def run_ascend_packer_selftest(read_operands: Optional[Any] = None) -> None:
    """Verify ``pack_ascend_mxfp8`` round-trips bit-for-bit on 2D/3D/MoE-grouped shapes."""
    g = torch.Generator().manual_seed(123)
    for ax in (-1, -2):
        x = torch.randn((97, 131), generator=g)
        pk = pack_ascend_mxfp8(x, axis=ax, scale_rule="ocp_floor")
        s_our = expand_ascend_e8m0_scale(pk["scale_u8"], tuple(x.shape), ax, 32, None)
        if read_operands is not None:
            s_off = read_operands.expand_scale(pk["scale_u8"], list(x.shape), ax, 32, None)
            assert torch.equal(s_off, s_our), f"Standard 2D axis={ax} scale mismatch!"
        deq = pk["payload_u8"].view(torch.float8_e4m3fn).float() * s_our
        assert torch.allclose(deq, pk["dequantized"], atol=0, rtol=0), f"Standard 2D axis={ax} deq mismatch!"

    w = torch.randn((4, 130, 260), generator=g)
    for ax in (-1, -2):
        pk = pack_ascend_mxfp8(w, axis=ax, scale_rule="ceil")
        s_ref = (
            read_operands.expand_scale(pk["scale_u8"], list(w.shape), ax, 32, None)
            if read_operands
            else expand_ascend_e8m0_scale(pk["scale_u8"], tuple(w.shape), ax, 32, None)
        )
        deq = pk["payload_u8"].view(torch.float8_e4m3fn).float() * s_ref
        assert torch.allclose(deq, pk["dequantized"], atol=0, rtol=0), f"3D axis={ax} deq mismatch!"

    ends = [0, 1, 32, 97, 161]
    xm = torch.randn((185, 64), generator=g)
    xm[161:] = 0.0
    pk = pack_ascend_mxfp8(xm, axis=0, scale_rule="ocp_floor", group_ends=ends)
    s_ref = (
        read_operands.expand_scale(pk["scale_u8"], list(xm.shape), 0, 32, ends)
        if read_operands
        else expand_ascend_e8m0_scale(pk["scale_u8"], tuple(xm.shape), 0, 32, ends)
    )
    deq = pk["payload_u8"].view(torch.float8_e4m3fn).float() * s_ref
    assert torch.allclose(deq, pk["dequantized"], atol=0, rtol=0), "Grouped MoE deq mismatch!"
    label = "official read_operands.expand_scale" if read_operands is not None else "expand_ascend_e8m0_scale"
    print(f"[self-test] PASS: pack_ascend_mxfp8 matches {label} bit-for-bit (2D/3D/MoE-grouped).")


def _load_real_tensor_for_profile(
    prof: Dict[str, Any],
    device: str,
    read_operands: Optional[Any],
    restore: Optional[Any],
    kimi_cache: Optional[Dict[str, Dict[Tuple[int, str, str, str], Tuple[torch.Tensor, Optional[List[int]]]]]] = None,
) -> Tuple[torch.Tensor, Optional[List[int]]]:
    ident = prof["identity"]
    src_path = ident["source_file"]
    src_fmt = ident.get("source_format", "dsv41")

    if src_fmt == "ctlab_manifest" or src_path.endswith(".npy"):
        arr = load_npy_as_torch(src_path).to(device=device, dtype=torch.float32)
        if arr.ndim == 4:
            arr = arr.reshape(arr.shape[0] * arr.shape[1], arr.shape[2], arr.shape[3]).contiguous()
        return arr, None

    if src_fmt == "kimi_gmm" or Path(src_path).name == "index.json":
        sdir = str(Path(src_path).parent)
        if kimi_cache is None:
            kimi_cache = {}
        if sdir not in kimi_cache:
            adapter = KimiK3GmmAdapter(root=sdir, include_extra=True)
            unit_map: Dict[Tuple[int, str, str, str], Tuple[torch.Tensor, Optional[List[int]]]] = {}
            for item in adapter.iter_unit_tensors(sdir, device="cpu"):
                it_id = item.identity
                sig = (int(it_id["layer"]), str(it_id["module"]), str(it_id["operand"]), str(it_id["consumer_role"]))
                unit_map[sig] = (item.tensor.cpu(), item.group_ends)
            kimi_cache[sdir] = unit_map
        sig = (int(ident["layer"]), str(ident["module"]), str(ident["operand"]), str(ident["consumer_role"]))
        if sig not in kimi_cache[sdir]:
            raise KeyError(f"Kimi-K3 tensor {sig} not found in {sdir}. Available: {list(kimi_cache[sdir].keys())}")
        t_cpu, ge = kimi_cache[sdir][sig]
        return t_cpu.to(device=device, dtype=torch.float32), ge

    assert read_operands is not None and restore is not None
    raw = read_operands.load(src_path, dequantize=False)
    meta = raw.get("metadata") or {}
    events = {e["id"]: e for e in meta.get("producer_events", [])}
    role = ident["consumer_role"]
    rec = (
        raw["records"][ident["record_index"]]
        if "record_index" in ident
        else next(r for r in raw["records"] if not r.get("skipped") and r.get("consumer_role") == role)
    )
    ev = events.get((rec.get("provenance") or {}).get("producer_id"))
    val = read_operands.decode(rec, meta).to(device=device, dtype=torch.float32)
    real_x, real_ends, _, _ = extract_dsv41_canonical_active(val, rec, ev, ident["operand"], role, restore)
    return real_x, real_ends


def _resolve_gen_key(
    gen: OperandGenerator,
    per_layer_key: str,
    use_layer_rank_all: bool,
    use_aggregated: bool,
) -> str:
    if use_layer_rank_all:
        parts = per_layer_key.split("|")
        if len(parts) >= 4 and parts[3].startswith("rank_"):
            parts[3] = "rank_all"
        else:
            parts.insert(3, "rank_all")
        cand = "|".join(parts)
        if cand in gen.layer_rank_all:
            return cand
    elif use_aggregated:
        parts = [p for p in per_layer_key.split("|") if not p.startswith("rank_")]
        parts[2] = "layer_all"
        cand = "|".join(parts)
        if cand in gen.agg:
            return cand
    return per_layer_key


def _align_weight_to_in_out(W: torch.Tensor, C_in: int, C_out: int) -> Optional[torch.Tensor]:
    """Return ``W`` shaped ``[C_in, C_out]`` or ``[E, C_in, C_out]``, transposing last 2 dims if stored ``[C_out, C_in]``."""
    if W.ndim not in (2, 3):
        return None
    d0, d1 = int(W.shape[-2]), int(W.shape[-1])
    if d0 == C_in and d1 == C_out:
        return W.contiguous()
    if d0 == C_out and d1 == C_in:
        return W.transpose(-2, -1).contiguous()
    return None


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description="4-Level Closed-Loop Validator comparing real DeepSeek/Qwen/Kimi dumps against synthetic operands & 3-MatMul triplets."
    )
    ap.add_argument("--profiles", default=os.environ.get("LLM_PROFILES", "./output/profiles.json"))
    ap.add_argument("--entry-snapshot", default=None, help="[dsv41] Path to entry_snapshot dir (auto-inferred if omitted)")
    ap.add_argument("--filter", default="", help="Substring filter on per_layer_profiles keys to validate")
    ap.add_argument("--use-aggregated", action="store_true", help="Generate from layer_all aggregated profile")
    ap.add_argument("--use-layer-rank-all", action="store_true", help="Generate from layer_XX|rank_all pooled profile")
    ap.add_argument("--no-preserve-fp8-grid", action="store_true", help="Validate continuous BF16 weight generation")
    ap.add_argument("--no-validate-matmul", action="store_true", help="Skip Level-4 end-to-end 3-MatMul precision alignment")
    ap.add_argument(
        "--auto-spectral-coupling",
        action="store_true",
        help="Auto-align synthetic W subspace to recorded module_coupling (gamma_fwd/gamma_dgrad) in profiles.json",
    )
    ap.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:<idx>")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="./output/validation_report.md")
    args = ap.parse_args(argv)
    device = normalize_device(args.device)

    gen = OperandGenerator(args.profiles)
    keys = [k for k in sorted(gen.per_layer.keys()) if args.filter in k]
    if not keys:
        raise SystemExit(f"No per_layer_profiles matched filter '{args.filter}'")

    needs_dsv41 = any(
        gen.per_layer[k].get("identity", {}).get("source_format", "dsv41") == "dsv41"
        and not gen.per_layer[k].get("identity", {}).get("source_file", "").endswith(".npy")
        and Path(gen.per_layer[k].get("identity", {}).get("source_file", "")).name != "index.json"
        for k in keys
    )
    read_operands = restore = None
    if needs_dsv41:
        snap = args.entry_snapshot or _infer_entry_snapshot(gen, keys)
        if not snap or not os.path.isdir(snap):
            raise SystemExit("Could not locate entry_snapshot directory. Pass --entry-snapshot explicitly.")
        read_operands, restore = load_dsv41_reader(snap)
    run_ascend_packer_selftest(read_operands)

    kimi_cache: Dict[str, Dict[Tuple[int, str, str, str], Tuple[torch.Tensor, Optional[List[int]]]]] = {}
    src_label = (
        "layer_XX|rank_all" if args.use_layer_rank_all else ("layer_all" if args.use_aggregated else "per_layer")
    )
    rows_l13: List[str] = [
        "# 4-Level Synthetic Operand Validation Report (Real vs Synthetic vs Naive Gaussian)",
        "",
        f"- Filter: `{args.filter}` | Profile source: `{src_label}`",
        "",
        "## Levels 1 & 3 — Distribution & Quantization Fidelity",
        "",
        "| Key | W1/RMS | ChanMaxW1 | BF16 SQNR (R/G) | ΔSQNR(-1) [R/G/N] | ΔSQNR(-2) [R/G/N] | CrestP99(-1/-2) [R vs G] | E8M0 L1 | Status |",
        "|---|---:|---:|---|---|---|---|---|---|",
    ]
    rows_l2: List[str] = [
        "",
        "## Level 2 — 2D Spatial & Directional Fidelity",
        "",
        "| Key | Pattern (R/G) | ChanMax/Med (R/G) | RowMax/Med (R/G) | Row0 (R/G) | ZeroRow% (R/G) | Col% (R/G) | Row% (R/G) | Iso% (R/G) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    # Collect per-(prec, step, layer, rank, module) keys for Level-4 3-MatMul validation
    module_groups: Dict[Tuple[str, int, int, int, str], Dict[str, List[Tuple[str, Dict[str, Any]]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    pass_cnt = 0
    for k in keys:
        prof = gen.per_layer[k]
        ident = prof["identity"]
        scale_rule = prof.get("sim_scale_rule", gen.default_scale_rule)
        real_x, real_ends = _load_real_tensor_for_profile(prof, device, read_operands, restore, kimi_cache)

        mod_sig = (
            str(ident.get("precision", "")),
            int(ident.get("step", 0)),
            int(ident.get("layer", 0)),
            int(ident.get("rank", 0)),
            str(ident.get("module", "")),
        )
        op_name = str(ident.get("operand", ""))
        if op_name in ("activation", "weights", "activation_grad"):
            module_groups[mod_sig][op_name].append((k, prof))

        gen_key = _resolve_gen_key(gen, k, args.use_layer_rank_all, args.use_aggregated)
        syn_dt = "bfloat16" if ident["precision"] == "bf16" else "float32"
        bundle = gen.generate(
            key=gen_key,
            shape=tuple(real_x.shape),
            dtype=syn_dt,
            seed=args.seed,
            device=device,
            mode="realistic",
            preserve_fp8_grid=False if args.no_preserve_fp8_grid else None,
            with_moe_groups=False,
        )
        syn_x = bundle["tensor"].float()

        g0 = torch.Generator(device=device).manual_seed(args.seed + 7)
        gauss_x = torch.randn(real_x.shape, generator=g0, device=device) * real_x.std() + real_x.mean()

        real_rms = float(safe_rms(real_x).item()) + 1e-12
        w1_norm = wasserstein_1d(real_x, syn_x) / real_rms

        if real_x.ndim >= 2:
            r_cmax = real_x.abs().amax(dim=-2).reshape(-1)
            s_cmax = syn_x.abs().amax(dim=-2).reshape(-1)
            cmax_w1 = wasserstein_1d(r_cmax, s_cmax) / (float(r_cmax.median().item()) + 1e-12)
        else:
            cmax_w1 = w1_norm

        bf_r = eval_bf16_metrics(real_x)
        bf_s = eval_bf16_metrics(syn_x)

        ge = real_ends if (real_x.ndim == 2 and real_ends is not None) else None
        m_r1 = eval_mxfp8_axis_metrics(real_x, axis=-1, scale_rule=scale_rule, group_ends=None)
        m_s1 = eval_mxfp8_axis_metrics(syn_x, axis=-1, scale_rule=scale_rule, group_ends=None)
        m_g1 = eval_mxfp8_axis_metrics(gauss_x, axis=-1, scale_rule=scale_rule, group_ends=None)

        ax2 = -2 if real_x.ndim >= 2 else 0
        m_r2 = eval_mxfp8_axis_metrics(real_x, axis=ax2, scale_rule=scale_rule, group_ends=ge)
        m_s2 = eval_mxfp8_axis_metrics(syn_x, axis=ax2, scale_rule=scale_rule, group_ends=ge)
        m_g2 = eval_mxfp8_axis_metrics(gauss_x, axis=ax2, scale_rule=scale_rule, group_ends=ge)

        # Level 2 spatial diagnostics
        sp_r = quick_spatial_metrics(real_x, group_ends=ge)
        sp_s = quick_spatial_metrics(syn_x, group_ends=ge)

        d_sqnr1 = abs(m_r1["sqnr_db"] - m_s1["sqnr_db"])
        d_sqnr2 = abs(m_r2["sqnr_db"] - m_s2["sqnr_db"])
        e8_l1_1 = _hist_l1(m_r1["e8m0_hist"], m_s1["e8m0_hist"])
        e8_l1_2 = _hist_l1(m_r2["e8m0_hist"], m_s2["e8m0_hist"])

        cr_r1, cr_s1 = m_r1["crest_p50_p90_p99_max"][2], m_s1["crest_p50_p90_p99_max"][2]
        cr_r2, cr_s2 = m_r2["crest_p50_p90_p99_max"][2], m_s2["crest_p50_p90_p99_max"][2]

        tol1 = 3.0 if m_r1["sqnr_db"] > 50.0 else 1.2
        tol2 = 3.0 if m_r2["sqnr_db"] > 50.0 else 1.5
        status = (
            "PASS"
            if (d_sqnr1 <= tol1 and d_sqnr2 <= tol2 and w1_norm <= 0.15)
            else ("WARN" if (d_sqnr1 <= tol1 * 2.0 and d_sqnr2 <= tol2 * 2.0) else "CHECK")
        )
        if status == "PASS":
            pass_cnt += 1

        short_k = "|".join(k.split("|")[2:])
        rows_l13.append(
            f"| `{short_k}` | {w1_norm:.4f} | {cmax_w1:.4f} | {bf_r['sqnr_db']:.1f}/{bf_s['sqnr_db']:.1f} | "
            f"{d_sqnr1:.2f} ({m_r1['sqnr_db']:.1f}/{m_s1['sqnr_db']:.1f}/{m_g1['sqnr_db']:.1f}) | "
            f"{d_sqnr2:.2f} ({m_r2['sqnr_db']:.1f}/{m_s2['sqnr_db']:.1f}/{m_g2['sqnr_db']:.1f}) | "
            f"{cr_r1:.2f}/{cr_r2:.2f} vs {cr_s1:.2f}/{cr_s2:.2f} | {e8_l1_1:.2f}/{e8_l1_2:.2f} | **{status}** |"
        )
        rows_l2.append(
            f"| `{short_k}` | `{sp_r['outlier_pattern']}` / `{sp_s['outlier_pattern']}` | "
            f"{sp_r['chan_max_over_med']:.1f}× / {sp_s['chan_max_over_med']:.1f}× | "
            f"{sp_r['row_max_over_med']:.1f}× / {sp_s['row_max_over_med']:.1f}× | "
            f"{sp_r['row0_ratio']:.1f}× / {sp_s['row0_ratio']:.1f}× | "
            f"{sp_r['zero_row_pct']:.1f}% / {sp_s['zero_row_pct']:.1f}% | "
            f"{sp_r['col_driven_pct']:.0f}% / {sp_s['col_driven_pct']:.0f}% | "
            f"{sp_r['row_driven_pct']:.0f}% / {sp_s['row_driven_pct']:.0f}% | "
            f"{sp_r['isolated_point_pct']:.0f}% / {sp_s['isolated_point_pct']:.0f}% |"
        )
        print(
            f"[validate] {short_k:48s} W1={w1_norm:.3f} pat={sp_r['outlier_pattern']}/{sp_s['outlier_pattern']} "
            f"ΔSQNR1={d_sqnr1:.2f}dB (R={m_r1['sqnr_db']:.1f} G={m_s1['sqnr_db']:.1f} N={m_g1['sqnr_db']:.1f}) "
            f"ΔSQNR2={d_sqnr2:.2f}dB (R={m_r2['sqnr_db']:.1f} G={m_s2['sqnr_db']:.1f} N={m_g2['sqnr_db']:.1f}) -> {status}"
        )
        del real_x, syn_x, gauss_x
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Level 4 — End-to-End 3-MatMul (Fwd / dgrad / wgrad) Validation
    # ------------------------------------------------------------------
    rows_l4: List[str] = []
    if not args.no_validate_matmul:
        def _pick_role(cands: List[Tuple[str, Dict[str, Any]]], pref: Tuple[str, ...]) -> Optional[Tuple[str, Dict[str, Any]]]:
            for r in pref:
                for k, p in cands:
                    if str(p["identity"].get("consumer_role", "")) == r:
                        return k, p
            return cands[0] if cands else None

        mm_rows: List[str] = []
        mm_pass = 0
        mm_tot = 0
        for mod_sig, buckets in sorted(module_groups.items()):
            px = _pick_role(buckets["activation"], ("forward", "wgrad"))
            pw = _pick_role(buckets["weights"], ("forward", "dgrad"))
            pdy = _pick_role(buckets["activation_grad"], ("dgrad_and_wgrad", "dgrad", "wgrad"))
            if not (px and pw and pdy):
                continue

            kx, prof_x = px
            kw, prof_w = pw
            kdy, prof_dy = pdy
            X_r, ends_x = _load_real_tensor_for_profile(prof_x, device, read_operands, restore, kimi_cache)
            W_r_raw, _ = _load_real_tensor_for_profile(prof_w, device, read_operands, restore, kimi_cache)
            dY_r, ends_dy = _load_real_tensor_for_profile(prof_dy, device, read_operands, restore, kimi_cache)

            if X_r.ndim != 2 or dY_r.ndim != 2 or X_r.shape[0] != dY_r.shape[0]:
                continue
            M_r, C_in_r = int(X_r.shape[0]), int(X_r.shape[1])
            C_out_r = int(dY_r.shape[1])
            W_r = _align_weight_to_in_out(W_r_raw, C_in_r, C_out_r)
            if W_r is None:
                continue

            ge_r = ends_x if ends_x is not None else ends_dy
            scale_rule = prof_x.get("sim_scale_rule", gen.default_scale_rule)
            syn_dt = "bfloat16" if mod_sig[0] == "bf16" else "float32"

            gk_x = _resolve_gen_key(gen, kx, args.use_layer_rank_all, args.use_aggregated)
            gk_w = _resolve_gen_key(gen, kw, args.use_layer_rank_all, args.use_aggregated)
            gk_dy = _resolve_gen_key(gen, kdy, args.use_layer_rank_all, args.use_aggregated)

            is_moe = W_r.ndim == 3
            num_exp = int(W_r.shape[0]) if is_moe else 0
            syn_trip = gen.generate_matmul_triplet(
                M=M_r,
                C_in=C_in_r,
                C_out=C_out_r,
                num_experts=num_exp,
                weight_layout="in_out",
                dtype=syn_dt,
                seed=args.seed,
                device=device,
                x_spec={"mode": "profile", "key": gk_x},
                w_spec={
                    "mode": "profile",
                    "key": gk_w,
                    "preserve_fp8_grid": False if args.no_preserve_fp8_grid else None,
                },
                dy_spec={"mode": "profile", "key": gk_dy},
                group_ends=ge_r if is_moe else None,
                spectral_coupling="auto" if args.auto_spectral_coupling else 0.0,
            )
            X_s, W_s, dY_s = syn_trip["X"].float(), syn_trip["W"].float(), syn_trip["dY"].float()

            gg = torch.Generator(device=device).manual_seed(args.seed + 19)
            X_g = torch.randn(X_r.shape, generator=gg, device=device) * X_r.std() + X_r.mean()
            W_g = torch.randn(W_r.shape, generator=gg, device=device) * W_r.std() + W_r.mean()
            dY_g = torch.randn(dY_r.shape, generator=gg, device=device) * dY_r.std() + dY_r.mean()

            res_r = eval_three_matmul_precision(X_r, W_r, dY_r, group_ends=ge_r, scale_rule=scale_rule, eval_bf16=False)
            res_s = eval_three_matmul_precision(X_s, W_s, dY_s, group_ends=ge_r, scale_rule=scale_rule, eval_bf16=False)
            res_g = eval_three_matmul_precision(X_g, W_g, dY_g, group_ends=ge_r, scale_rule=scale_rule, eval_bf16=False)

            d_fwd = abs(res_r["fwd"]["mxfp8_sqnr_db"] - res_s["fwd"]["mxfp8_sqnr_db"])
            d_dg = abs(res_r["dgrad"]["mxfp8_sqnr_db"] - res_s["dgrad"]["mxfp8_sqnr_db"])
            d_wg = abs(res_r["wgrad"]["mxfp8_sqnr_db"] - res_s["wgrad"]["mxfp8_sqnr_db"])
            st_mm = "PASS" if (d_fwd <= 2.0 and d_dg <= 2.0 and d_wg <= 2.5) else ("WARN" if max(d_fwd, d_dg, d_wg) <= 4.0 else "CHECK")
            mm_tot += 1
            if st_mm == "PASS":
                mm_pass += 1

            g_fwd_r = res_r["fwd"].get("spectral_gain", 1.0)
            g_fwd_s = res_s["fwd"].get("spectral_gain", 1.0)
            label = f"{mod_sig[0]}|s{mod_sig[1]}|L{mod_sig[2]:02d}|{mod_sig[4]}"
            mm_rows.append(
                f"| `{label}` | `[{M_r},{C_in_r},{C_out_r}]`{' (MoE)' if is_moe else ''} | "
                f"{d_fwd:.2f} ({res_r['fwd']['mxfp8_sqnr_db']:.1f}/{res_s['fwd']['mxfp8_sqnr_db']:.1f}/{res_g['fwd']['mxfp8_sqnr_db']:.1f}) | "
                f"{d_dg:.2f} ({res_r['dgrad']['mxfp8_sqnr_db']:.1f}/{res_s['dgrad']['mxfp8_sqnr_db']:.1f}/{res_g['dgrad']['mxfp8_sqnr_db']:.1f}) | "
                f"{d_wg:.2f} ({res_r['wgrad']['mxfp8_sqnr_db']:.1f}/{res_s['wgrad']['mxfp8_sqnr_db']:.1f}/{res_g['wgrad']['mxfp8_sqnr_db']:.1f}) | "
                f"{g_fwd_r:.2f}× / {g_fwd_s:.2f}× | **{st_mm}** |"
            )
            print(
                f"[matmul-L4] {label:42s} "
                f"Fwd Δ={d_fwd:.2f}dB (R={res_r['fwd']['mxfp8_sqnr_db']:.1f} G={res_s['fwd']['mxfp8_sqnr_db']:.1f} N={res_g['fwd']['mxfp8_sqnr_db']:.1f} γ={g_fwd_r:.2f}/{g_fwd_s:.2f}) | "
                f"dgrad Δ={d_dg:.2f}dB (R={res_r['dgrad']['mxfp8_sqnr_db']:.1f} G={res_s['dgrad']['mxfp8_sqnr_db']:.1f} N={res_g['dgrad']['mxfp8_sqnr_db']:.1f}) | "
                f"wgrad Δ={d_wg:.2f}dB (R={res_r['wgrad']['mxfp8_sqnr_db']:.1f} G={res_s['wgrad']['mxfp8_sqnr_db']:.1f} N={res_g['wgrad']['mxfp8_sqnr_db']:.1f}) -> {st_mm}"
            )
            del X_r, W_r_raw, W_r, dY_r, X_s, W_s, dY_s, X_g, W_g, dY_g
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

        if mm_rows:
            rows_l4 = [
                "",
                f"## Level 4 — End-to-End 3-MatMul MXFP8 Output Precision Alignment ({mm_pass}/{mm_tot} PASS)",
                "",
                "| Module | Shape `[M, C_in, C_out]` | Fwd ΔSQNR (R/G/N dB) | dgrad ΔSQNR (R/G/N dB) | wgrad ΔSQNR (R/G/N dB) | Fwd γ (R/G) | Status |",
                "|---|---|---|---|---|---|---|",
                *mm_rows,
            ]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    Path(args.out).write_text("\n".join(rows_l13 + rows_l2 + rows_l4) + "\n", encoding="utf-8")
    print(f"\n[validate] Finished {len(keys)} tensors ({pass_cnt}/{len(keys)} PASS). Report: {args.out}")


if __name__ == "__main__":
    main()
