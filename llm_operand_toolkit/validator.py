"""Closed-loop validator comparing real LLM operand dumps (DeepSeek V4.1 or Qwen ctlab) against synthetic tensors.

Checks:
  1. Bit-exact round-trip of ``pack_ascend_mxfp8`` against official ``read_operands.expand_scale`` (when available)
     and internal ``expand_ascend_e8m0_scale`` (standard 2D/3D and MoE grouped non-aligned lengths + capacity tail).
  2. Statistical alignment (RMS, normalized 1D Wasserstein, Per-Channel AbsMax Wasserstein, E8M0 histogram L1).
  3. Downstream BF16 + bidirectional MXFP8 quantization alignment (``axis=-1`` and ``axis=-2`` SQNR, CrestP99)
     compared against a naive Gaussian baseline.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from .adapters import extract_dsv41_canonical_active, load_dsv41_reader, load_npy_as_torch
from .generator import OperandGenerator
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
        s_ref = read_operands.expand_scale(pk["scale_u8"], list(w.shape), ax, 32, None) if read_operands else expand_ascend_e8m0_scale(pk["scale_u8"], tuple(w.shape), ax, 32, None)
        deq = pk["payload_u8"].view(torch.float8_e4m3fn).float() * s_ref
        assert torch.allclose(deq, pk["dequantized"], atol=0, rtol=0), f"3D axis={ax} deq mismatch!"

    ends = [0, 1, 32, 97, 161]
    xm = torch.randn((185, 64), generator=g)
    xm[161:] = 0.0
    pk = pack_ascend_mxfp8(xm, axis=0, scale_rule="ocp_floor", group_ends=ends)
    s_ref = read_operands.expand_scale(pk["scale_u8"], list(xm.shape), 0, 32, ends) if read_operands else expand_ascend_e8m0_scale(pk["scale_u8"], tuple(xm.shape), 0, 32, ends)
    deq = pk["payload_u8"].view(torch.float8_e4m3fn).float() * s_ref
    assert torch.allclose(deq, pk["dequantized"], atol=0, rtol=0), "Grouped MoE deq mismatch!"
    label = "official read_operands.expand_scale" if read_operands is not None else "expand_ascend_e8m0_scale"
    print(f"[self-test] PASS: pack_ascend_mxfp8 matches {label} bit-for-bit (2D/3D/MoE-grouped).")


def _load_real_tensor_for_profile(
    prof: Dict[str, Any],
    device: str,
    read_operands: Optional[Any],
    restore: Optional[Any],
):
    ident = prof["identity"]
    src_path = ident["source_file"]
    src_fmt = ident.get("source_format", "dsv41")
    if src_fmt == "ctlab_manifest" or src_path.endswith(".npy"):
        arr = load_npy_as_torch(src_path).to(device=device, dtype=torch.float32)
        if arr.ndim == 4:
            arr = arr.reshape(arr.shape[0] * arr.shape[1], arr.shape[2], arr.shape[3]).contiguous()
        return arr, None

    assert read_operands is not None and restore is not None
    raw = read_operands.load(src_path, dequantize=False)
    meta = raw.get("metadata") or {}
    events = {e["id"]: e for e in meta.get("producer_events", [])}
    role = ident["consumer_role"]
    rec = raw["records"][ident["record_index"]] if "record_index" in ident else next(
        r for r in raw["records"] if not r.get("skipped") and r.get("consumer_role") == role
    )
    ev = events.get((rec.get("provenance") or {}).get("producer_id"))
    val = read_operands.decode(rec, meta).to(device=device, dtype=torch.float32)
    real_x, real_ends, _, _ = extract_dsv41_canonical_active(val, rec, ev, ident["operand"], role, restore)
    return real_x, real_ends


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Validate synthetic tensors against real DeepSeek/Qwen operand dumps.")
    ap.add_argument("--profiles", default=os.environ.get("LLM_PROFILES", "./output/profiles.json"))
    ap.add_argument("--entry-snapshot", default=None, help="[dsv41] Path to entry_snapshot dir (auto-inferred if omitted)")
    ap.add_argument("--filter", default="", help="Substring filter on per_layer_profiles keys to validate")
    ap.add_argument("--use-aggregated", action="store_true", help="Generate from layer_all aggregated profile")
    ap.add_argument("--use-layer-rank-all", action="store_true", help="Generate from layer_XX|rank_all pooled profile")
    ap.add_argument("--no-preserve-fp8-grid", action="store_true", help="Validate continuous BF16 weight generation")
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
        for k in keys
    )
    read_operands = restore = None
    if needs_dsv41:
        snap = args.entry_snapshot or _infer_entry_snapshot(gen, keys)
        if not snap or not os.path.isdir(snap):
            raise SystemExit("Could not locate entry_snapshot directory. Pass --entry-snapshot explicitly.")
        read_operands, restore = load_dsv41_reader(snap)
    run_ascend_packer_selftest(read_operands)

    src_label = (
        "layer_XX|rank_all" if args.use_layer_rank_all else ("layer_all" if args.use_aggregated else "per_layer")
    )
    rows: List[str] = [
        "# Synthetic Operand Validation Report (Real vs Synthetic vs Naive Gaussian)",
        "",
        f"- Filter: `{args.filter}` | Profile source: `{src_label}`",
        "",
        "| Key | W1/RMS | ChanMaxW1/Med | BF16 SQNR (R/G) | ΔSQNR(-1) [R/G/N] | ΔSQNR(-2) [R/G/N] | E8M0 L1(-1/-2) | Status |",
        "|---|---:|---:|---|---|---|---|---|",
    ]

    pass_cnt = 0
    for k in keys:
        prof = gen.per_layer[k]
        ident = prof["identity"]
        scale_rule = prof.get("sim_scale_rule", gen.default_scale_rule)
        real_x, real_ends = _load_real_tensor_for_profile(prof, device, read_operands, restore)

        gen_key = k
        if args.use_layer_rank_all:
            parts = k.split("|")
            if len(parts) >= 4 and parts[3].startswith("rank_"):
                parts[3] = "rank_all"
            else:
                parts.insert(3, "rank_all")
            cand = "|".join(parts)
            if cand in gen.layer_rank_all:
                gen_key = cand
        elif args.use_aggregated:
            parts = [p for p in k.split("|") if not p.startswith("rank_")]
            parts[2] = "layer_all"
            cand = "|".join(parts)
            if cand in gen.agg:
                gen_key = cand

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

        d_sqnr1 = abs(m_r1["sqnr_db"] - m_s1["sqnr_db"])
        d_sqnr2 = abs(m_r2["sqnr_db"] - m_s2["sqnr_db"])
        e8_l1_1 = _hist_l1(m_r1["e8m0_hist"], m_s1["e8m0_hist"])
        e8_l1_2 = _hist_l1(m_r2["e8m0_hist"], m_s2["e8m0_hist"])

        tol1 = 3.0 if m_r1["sqnr_db"] > 50.0 else 1.2
        tol2 = 3.0 if m_r2["sqnr_db"] > 50.0 else 1.5
        status = (
            "PASS"
            if (d_sqnr1 <= tol1 and d_sqnr2 <= tol2 and w1_norm <= 0.15)
            else ("WARN" if (d_sqnr1 <= tol1 * 2.0 and d_sqnr2 <= tol2 * 2.0) else "CHECK")
        )
        if status == "PASS":
            pass_cnt += 1

        short_k = "|".join(k.split("|")[3:])
        rows.append(
            f"| `{short_k}` | {w1_norm:.4f} | {cmax_w1:.4f} | {bf_r['sqnr_db']:.1f}/{bf_s['sqnr_db']:.1f} | "
            f"{d_sqnr1:.2f} ({m_r1['sqnr_db']:.1f}/{m_s1['sqnr_db']:.1f}/{m_g1['sqnr_db']:.1f}) | "
            f"{d_sqnr2:.2f} ({m_r2['sqnr_db']:.1f}/{m_s2['sqnr_db']:.1f}/{m_g2['sqnr_db']:.1f}) | "
            f"{e8_l1_1:.3f}/{e8_l1_2:.3f} | **{status}** |"
        )
        print(
            f"[validate] {short_k:42s} W1={w1_norm:.3f} "
            f"ΔSQNR1={d_sqnr1:.2f}dB (R={m_r1['sqnr_db']:.1f} G={m_s1['sqnr_db']:.1f} N={m_g1['sqnr_db']:.1f}) "
            f"ΔSQNR2={d_sqnr2:.2f}dB (R={m_r2['sqnr_db']:.1f} G={m_s2['sqnr_db']:.1f} N={m_g2['sqnr_db']:.1f}) -> {status}"
        )
        del real_x, syn_x, gauss_x
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    Path(args.out).write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"\n[validate] Finished {len(keys)} tensors ({pass_cnt}/{len(keys)} PASS). Report: {args.out}")


if __name__ == "__main__":
    main()
