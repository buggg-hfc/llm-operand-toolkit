"""Multi-format dump loader adapters for unified LLM operand analysis.

Supported formats:
  1. ``dsv41`` (:class:`DeepSeekV41Adapter`):
     Ascend DeepSeek V4.1 BF16/MXFP8 ``schema2`` ``.pt`` runtime operand captures
     (using archived ``entry_snapshot/read_operands.py``).
  2. ``ctlab_manifest`` (:class:`CtlabManifestAdapter`):
     ``ctlab.capture_sft`` ``manifest.json`` + ``tensors/<hash>.npy`` captures
     (e.g. Qwen2.5-3B full-parameter SFT linear & GQA attention dumps).
  3. ``generic`` (:class:`GenericDirAdapter`):
     Any directory containing standalone ``.pt`` or ``.npy`` tensor files.
"""

from __future__ import annotations

import ast
import glob
import json
import os
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple


@dataclass
class TensorItem:
    """Normalized tensor record yielded by any dump adapter."""

    tensor: Any  # torch.Tensor (float32 or native dtype)
    identity: Dict[str, Any]
    group_ends: Optional[List[int]] = None
    moe_info: Optional[Dict[str, Any]] = None
    fp8_dtype: str = "float8_e4m3fn"
    raw_mxfp8_hw: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Helpers: .npy loader (uses numpy when available, pure-Python fallback otherwise)
# ---------------------------------------------------------------------------


def load_npy_as_torch(path: str):
    """Load a ``.npy`` file into a ``torch.Tensor`` (works with or without ``numpy`` installed)."""
    import torch

    try:
        import numpy as np  # type: ignore[import-not-found]

        arr = np.load(path, allow_pickle=False)
        if not arr.flags.writeable:
            arr = arr.copy()
        return torch.from_numpy(arr)
    except ModuleNotFoundError:
        pass

    # Pure-Python .npy v1/v2/v3 reader fallback
    with open(path, "rb") as f:
        magic = f.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"Not a valid .npy file: {path}")
        major, minor = struct.unpack("<BB", f.read(2))
        if major == 1:
            hdr_len = struct.unpack("<H", f.read(2))[0]
        elif major in (2, 3):
            hdr_len = struct.unpack("<I", f.read(4))[0]
        else:
            raise ValueError(f"Unsupported .npy version {major}.{minor}: {path}")
        header = ast.literal_eval(f.read(hdr_len).decode("latin1").strip())
        raw = bytearray(f.read())

    descr = header["descr"]
    shape = tuple(header["shape"])
    fortran = bool(header.get("fortran_order", False))
    dtype_map = {
        "<f4": torch.float32,
        "|f4": torch.float32,
        "<f2": torch.float16,
        "<f8": torch.float64,
        "<i8": torch.int64,
        "<i4": torch.int32,
        "<i2": torch.int16,
        "|i1": torch.int8,
        "|u1": torch.uint8,
        "|b1": torch.bool,
    }
    if descr not in dtype_map:
        raise ValueError(f"Unsupported .npy descr '{descr}' without numpy installed; please install numpy.")
    t = torch.frombuffer(raw, dtype=dtype_map[descr])
    if fortran and len(shape) > 1:
        t = t.reshape(tuple(reversed(shape))).permute(*reversed(range(len(shape)))).contiguous()
    else:
        t = t.reshape(shape)
    return t


def save_torch_as_npy(tensor: Any, path: str) -> None:
    """Save a ``torch.Tensor`` as a ``.npy`` file (bfloat16 is cast to float32 for standard NumPy compatibility)."""
    import torch

    t = tensor.detach().cpu()
    if t.dtype == torch.bfloat16:
        t = t.float()
    t = t.contiguous()

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    try:
        import numpy as np  # type: ignore[import-not-found]

        np.save(path, t.numpy())
        return
    except ModuleNotFoundError:
        pass

    descr_map = {
        torch.float32: "<f4",
        torch.float16: "<f2",
        torch.float64: "<f8",
        torch.int64: "<i8",
        torch.int32: "<i4",
        torch.uint8: "|u1",
    }
    if t.dtype not in descr_map:
        t = t.float().contiguous()
    header_dict = f"{{'descr': '{descr_map[t.dtype]}', 'fortran_order': False, 'shape': {tuple(t.shape)}, }}"
    header_bytes = header_dict.encode("latin1")
    pad_len = (64 - ((10 + len(header_bytes) + 1) % 64)) % 64
    header_bytes = header_bytes + (b" " * pad_len) + b"\n"
    with open(path, "wb") as f:
        f.write(b"\x93NUMPY\x01\x00")
        f.write(struct.pack("<H", len(header_bytes)))
        f.write(header_bytes)
        f.write(t.view(torch.uint8).numpy().tobytes() if hasattr(t, "numpy") else bytes(memoryview(t.untyped_storage())))


# ---------------------------------------------------------------------------
# DeepSeek V4.1 schema2 .pt helpers & adapter
# ---------------------------------------------------------------------------


def load_dsv41_reader(entry_snapshot_dir: str):
    """Dynamically import Ascend's ``read_operands`` and ``operand_dump.restore``."""
    if entry_snapshot_dir not in sys.path:
        sys.path.insert(0, entry_snapshot_dir)
    import read_operands  # type: ignore[import-not-found]
    from operand_dump import restore  # type: ignore[import-not-found]

    return read_operands, restore


def normalize_group_ends(
    raw_list: List[int],
    total_tokens: int,
    is_already_ends: bool,
    record: Dict[str, Any],
) -> Optional[List[int]]:
    """Convert raw ``group_list`` (per-expert counts or cumulative ends) into cumulative ``group_ends <= total_tokens``."""
    vals = [int(v) for v in raw_list]
    if not vals:
        return None
    gl_type = record.get("group_list_type")
    non_dec = all(vals[i] >= vals[i - 1] for i in range(1, len(vals)))
    total_sum = sum(vals)

    if is_already_ends and non_dec and vals[-1] <= total_tokens:
        return vals
    if gl_type == 1:
        is_counts = True
    elif gl_type == 0:
        is_counts = False
    elif not non_dec:
        is_counts = True
    elif total_sum <= total_tokens and total_sum > vals[-1]:
        is_counts = True
    else:
        is_counts = False

    if is_counts:
        ends: List[int] = []
        acc = 0
        for v in vals:
            acc += max(0, v)
            ends.append(acc)
        return ends if ends[-1] <= total_tokens else None
    return vals if vals[-1] <= total_tokens else None


def extract_dsv41_canonical_active(
    x: Any,
    record: Dict[str, Any],
    ev: Optional[Dict[str, Any]],
    operand: str,
    consumer_role: str,
    restore: Any,
) -> Tuple[Any, Optional[List[int]], Optional[Dict[str, Any]], bool]:
    """Return ``(x_active_canonical, active_group_ends, moe_info, transposed_in_consumer)``."""
    transposed = False
    group_ends = None
    moe_info = None

    if x.ndim == 2 and (record.get("group_list") is not None or (ev is not None and ev.get("group_ends") is not None)):
        is_already_ends = False
        raw_gl = None
        if ev is not None and ev.get("group_ends") is not None:
            raw_gl = ev["group_ends"]
            is_already_ends = True
        elif record.get("group_list") is not None:
            raw_gl = restore(record["group_list"]).tolist()
            if ev is not None and ev.get("op") == "npu_grouped_dynamic_mx_quant":
                is_already_ends = True

        if raw_gl is not None and len(raw_gl) > 0:
            token_axis = 0
            if ev is not None and ev.get("op") == "npu_grouped_dynamic_mx_quant":
                tr = (record.get("provenance") or {}).get("payload_transform")
                if isinstance(tr, (list, tuple)) and len(tr) == 2 and list(tr) == [1, 0]:
                    token_axis = 1
            elif operand == "activation" and consumer_role == "wgrad":
                token_axis = 1

            ends = normalize_group_ends(raw_gl, int(x.shape[token_axis]), is_already_ends, record)
            if ends is not None and len(ends) > 0:
                active_end = int(ends[-1])
                if token_axis == 1:
                    x = x.transpose(0, 1).contiguous()
                    transposed = True
                total_rows = int(x.shape[0])
                lengths = [int(ends[0])] + [int(ends[i] - ends[i - 1]) for i in range(1, len(ends))]
                mean_len = sum(lengths) / max(len(lengths), 1)
                x = x[:active_end].contiguous()
                group_ends = [int(e) for e in ends]

                exp_rms = []
                st = 0
                for e in group_ends:
                    if e > st:
                        exp_rms.append(float(x[st:e].float().pow(2).mean().sqrt().item()))
                    st = e
                exp_rms_ratio = (max(exp_rms) / (min(exp_rms) + 1e-12)) if len(exp_rms) >= 2 else 1.0

                moe_info = {
                    "num_groups": len(lengths),
                    "total_rows_with_tail": total_rows,
                    "active_tokens": active_end,
                    "capacity_tail": total_rows - active_end,
                    "group_lengths": lengths,
                    "imbalance_max_over_mean": round(max(lengths) / max(mean_len, 1e-6), 4),
                    "non_mult32_groups": sum(1 for l in lengths if l % 32 != 0),
                    "non_mult64_groups": sum(1 for l in lengths if l % 64 != 0),
                    "zero_len_groups": sum(1 for l in lengths if l == 0),
                    "per_expert_act_rms_max_over_min": round(exp_rms_ratio, 4),
                }

    if x.ndim == 2 and group_ends is None and operand != "weights" and ev is not None:
        tr = (record.get("provenance") or {}).get("payload_transform")
        if isinstance(tr, (list, tuple)) and len(tr) == 2 and list(tr) == [1, 0]:
            x = x.transpose(0, 1).contiguous()
            transposed = True

    return x, group_ends, moe_info, transposed


def inspect_raw_mxfp8_hardware_bits(
    record: Dict[str, Any],
    meta: Dict[str, Any],
    read_operands: Any,
    restore: Any,
) -> Optional[Dict[str, Any]]:
    """Inspect raw runtime FP8 payload bytes & E8M0 scale codes from an Ascend MXFP8 record."""
    import torch

    from .metrics import FP8_SPECS

    if record.get("scale") is None or record.get("skipped"):
        return None
    prov = record["provenance"]
    ev = next(e for e in meta["producer_events"] if e["id"] == prov["producer_id"])
    q_u8 = read_operands.invert_layout(record["payload"], ev["payload"], prov["payload_transform"])
    s_u8 = read_operands.invert_layout(record["scale"], ev["scale"], prov["scale_transform"])
    fp8_name = ev["payload"]["dtype"].split(".")[-1]
    spec = FP8_SPECS.get(fp8_name)
    if spec is None:
        return None

    axis = ev["axis"]
    block_size = ev["block_size"]
    ends = ev.get("group_ends")
    if ev["op"] == "npu_grouped_dynamic_mx_quant":
        axis = 0
        if ends is None and record.get("group_list") is not None:
            ends = restore(record["group_list"]).tolist()

    q_fp32 = q_u8.view(getattr(torch, fp8_name)).float()
    shape = tuple(q_u8.shape)
    ax = axis % len(shape)

    if ends is not None:
        active_end = ends[-1] if ends else 0
        q_act_u8 = q_u8[:active_end]
        q_act_f = q_fp32[:active_end]
    else:
        q_act_u8 = q_u8
        q_act_f = q_fp32

    if q_act_u8.numel() == 0:
        return None

    exact_zero = float(((q_act_u8 & 0x7F) == 0).float().mean().item())
    subnormal = float((((q_act_u8 & spec["exp_mask"]) == 0) & ((q_act_u8 & spec["mant_mask"]) != 0)).float().mean().item())
    sat_max = float(((q_act_u8 & 0x7F) == spec["max_abs_code"]).float().mean().item())

    bmax_list = []
    if ends is not None:
        start = 0
        for end in ends:
            length = end - start
            n_full = length // block_size
            if n_full > 0:
                seg = q_act_f[start : start + n_full * block_size].reshape(n_full, block_size, shape[1])
                bmax_list.append(seg.abs().amax(dim=1).reshape(-1))
            start = end
    else:
        moved = q_act_f.movedim(ax, -1).contiguous()
        n_full = moved.shape[-1] // block_size
        if n_full > 0:
            bmax_list.append(moved[..., : n_full * block_size].reshape(-1, block_size).abs().amax(dim=-1))

    in_224_256_rate = 0.0
    at_448_block_rate = 0.0
    detected_rule = "unknown"
    if bmax_list and fp8_name == "float8_e4m3fn":
        bm = torch.cat(bmax_list)
        bm = bm[bm > 0]
        if bm.numel() > 0:
            in_224_256_rate = float(((bm > 224.0) & (bm < 256.0)).float().mean().item())
            at_448_block_rate = float((bm >= 447.5).float().mean().item())
            detected_rule = "ceil" if in_224_256_rate > 0.02 else "ocp_floor"

    s_exp = read_operands.expand_scale(s_u8, list(shape), axis, block_size, ends)
    if ends:
        s_exp = s_exp[: ends[-1]]
    s_nz = s_exp[s_exp > 0]
    if s_nz.numel() > 0:
        codes = torch.round(torch.log2(s_nz) + 127.0).to(torch.int64)
        uniq, cnts = torch.unique(codes, return_counts=True)
        tot = int(cnts.sum().item())
        e8m0_hist = {int(u.item()): round(float(c.item()) / tot, 6) for u, c in zip(uniq, cnts)}
        e8m0_span = [int(uniq[0].item()), int(uniq[-1].item())]
    else:
        e8m0_hist, e8m0_span = {}, [0, 0]

    return {
        "producer_op": ev["op"],
        "producer_axis": axis,
        "fp8_dtype": fp8_name,
        "block_size": block_size,
        "raw_fp8_zero_rate": round(exact_zero, 6),
        "raw_fp8_subnormal_rate": round(subnormal, 6),
        "raw_fp8_max_sat_rate": round(sat_max, 6),
        "block_max_q_in_224_256_rate": round(in_224_256_rate, 6),
        "block_max_q_at_448_rate": round(at_448_block_rate, 6),
        "detected_scale_rule": detected_rule,
        "raw_e8m0_span": e8m0_span,
        "raw_e8m0_hist": e8m0_hist,
    }


class DeepSeekV41Adapter:
    """Adapter for DeepSeek V4.1 BF16/MXFP8 ``schema2`` ``.pt`` runtime captures."""

    format_name = "dsv41"

    def __init__(
        self,
        root: str,
        entry_snapshot: Optional[str] = None,
        precisions: Optional[List[str]] = None,
        steps: Optional[List[str]] = None,
        ranks: Optional[List[str]] = None,
        layers: Optional[List[str]] = None,
    ):
        self.root = root
        self.precisions = precisions or ["bf16", "mxfp8"]
        self.steps = steps or ["step_0001", "step_0015", "step_0030"]
        self.ranks = ranks or ["rank_0"]
        self.layers = layers
        snap = entry_snapshot or os.path.join(root, "bf16", "entry_snapshot")
        if not os.path.isdir(snap):
            snap = os.path.join(root, "mxfp8", "entry_snapshot")
        if not os.path.isdir(snap):
            raise FileNotFoundError(f"Could not locate entry_snapshot under '{root}'. Pass --entry-snapshot.")
        self.entry_snapshot = snap

    def model_name(self) -> str:
        return "DeepSeek-V4.1"

    def discover_units(self) -> List[str]:
        pt_files: List[str] = []
        for prec in self.precisions:
            for step in self.steps:
                for rank in self.ranks:
                    layer_pats = self.layers if self.layers else ["layer_*"]
                    for lp in layer_pats:
                        pat = os.path.join(self.root, prec, "module_dump", step, rank, lp, "*", "*.pt")
                        pt_files.extend(sorted(glob.glob(pat)))
        return pt_files

    def probe_scale_rule(self, units: List[str]) -> Tuple[str, Dict[str, int]]:
        read_operands, restore = load_dsv41_reader(self.entry_snapshot)
        votes: Dict[str, int] = {}
        probe = [p for p in units if (f"{os.sep}mxfp8{os.sep}" in p or "/mxfp8/" in p) and p.endswith("activation.pt")][:12]
        for p in probe:
            raw = read_operands.load(p, dequantize=False)
            meta = raw.get("metadata") or {}
            for r in raw["records"]:
                hw = inspect_raw_mxfp8_hardware_bits(r, meta, read_operands, restore)
                if hw and hw["detected_scale_rule"] != "unknown":
                    k = hw["detected_scale_rule"]
                    votes[k] = votes.get(k, 0) + 1
        rule = max(votes.items(), key=lambda kv: kv[1])[0] if votes else "ocp_floor"
        return rule, votes

    def iter_unit_tensors(self, unit_path: str, device: str = "cpu") -> Iterator[TensorItem]:
        import torch

        read_operands, restore = load_dsv41_reader(self.entry_snapshot)
        operand = Path(unit_path).stem
        raw = read_operands.load(unit_path, dequantize=False)
        meta = raw.get("metadata") or {}
        ident = raw["identity"]
        events = {e["id"]: e for e in meta.get("producer_events", [])}

        for r_idx, rec in enumerate(raw["records"]):
            if rec.get("skipped"):
                continue
            val = read_operands.decode(rec, meta)
            if val is None or val.numel() == 0:
                continue
            role = rec.get("consumer_role", f"rec{r_idx}")
            prov = rec.get("provenance") or {}
            ev = events.get(prov.get("producer_id"))
            fp8_dt = ev["payload"]["dtype"].split(".")[-1] if ev else "float8_e4m3fn"

            val_dev = val.to(device=device, dtype=torch.float32)
            x_active, group_ends, moe_info, transposed = extract_dsv41_canonical_active(
                val_dev, rec, ev, operand, role, restore
            )
            if x_active.numel() == 0:
                continue

            hw = inspect_raw_mxfp8_hardware_bits(rec, meta, read_operands, restore)
            item_ident = {
                **ident,
                "operand": operand,
                "consumer_role": role,
                "record_index": r_idx,
                "phase": rec.get("phase"),
                "consumer_shape": list(val.shape),
                "transposed_in_consumer": transposed,
                "source_file": unit_path,
                "source_format": self.format_name,
            }
            yield TensorItem(
                tensor=x_active,
                identity=item_ident,
                group_ends=group_ends,
                moe_info=moe_info,
                fp8_dtype=fp8_dt,
                raw_mxfp8_hw=hw,
            )


# ---------------------------------------------------------------------------
# ctlab.capture_sft (Qwen2.5-3B manifest.json + tensors/*.npy) adapter
# ---------------------------------------------------------------------------

CTLAB_LINEAR_CORE_MAP: Dict[str, Tuple[str, str, str]] = {
    # ctlab role -> (canonical operand, consumer_role, phase)
    "A": ("activation", "forward", "forward"),
    "W": ("weights", "forward", "forward"),
    "dY": ("activation_grad", "dgrad_and_wgrad", "backward"),
}

CTLAB_LINEAR_EXTRA_MAP: Dict[str, Tuple[str, str, str]] = {
    "Y": ("output_activation", "forward", "forward"),
    "dA": ("input_grad", "dgrad", "backward"),
    "dW": ("weight_grad", "wgrad", "backward"),
    "bias": ("bias", "forward", "forward"),
    "dbias": ("bias_grad", "wgrad", "backward"),
}

CTLAB_ATTN_ROLES: Dict[str, Tuple[str, str, str]] = {
    "Q": ("attn_q", "forward", "forward"),
    "K": ("attn_k", "forward", "forward"),
    "V": ("attn_v", "forward", "forward"),
    "Scores": ("attn_scores", "forward", "forward"),
    "P": ("attn_probs", "forward", "forward"),
    "O": ("attn_out", "forward", "forward"),
    "dQ": ("attn_dq", "backward", "backward"),
    "dK": ("attn_dk", "backward", "backward"),
    "dV": ("attn_dv", "backward", "backward"),
    "dScores": ("attn_dscores", "backward", "backward"),
    "dP": ("attn_dprobs", "backward", "backward"),
    "dO": ("attn_do", "backward", "backward"),
}


def parse_ctlab_module_name(raw_module: str) -> Tuple[int, str]:
    """Extract ``(layer_idx, normalized_module)`` from e.g. ``'model.layers.0.self_attn.q_proj'``."""
    m = re.search(r"layers\.(\d+)\.(.+)$", raw_module)
    if m:
        return int(m.group(1)), m.group(2)
    m2 = re.search(r"layers\.(\d+)$", raw_module)
    if m2:
        return int(m2.group(1)), "layer"
    return 0, raw_module


class CtlabManifestAdapter:
    """Adapter for ``ctlab.capture_sft`` ``manifest.json`` + ``tensors/<hash>.npy`` captures (e.g. Qwen2.5-3B)."""

    format_name = "ctlab_manifest"

    def __init__(
        self,
        root: str,
        manifest_path: Optional[str] = None,
        include_extra_linear: bool = True,
        include_attention: bool = True,
        layers: Optional[List[str]] = None,
    ):
        root_p = Path(root)
        if root_p.is_file() and root_p.name.endswith(".json"):
            self.manifest_path = str(root_p)
            self.root = str(root_p.parent)
        else:
            self.root = str(root_p)
            self.manifest_path = manifest_path or str(root_p / "manifest.json")
        if not os.path.isfile(self.manifest_path):
            raise FileNotFoundError(f"manifest.json not found at {self.manifest_path}")

        with open(self.manifest_path, "r", encoding="utf-8") as f:
            self.manifest: Dict[str, Any] = json.load(f)

        self.include_extra_linear = include_extra_linear
        self.include_attention = include_attention
        self.layer_filter = set(layers) if layers else None

    def model_name(self) -> str:
        mp = str((self.manifest.get("metadata") or {}).get("model_path", "ctlab_model"))
        return Path(mp).name or "ctlab_model"

    def precision_name(self) -> str:
        dt = str((self.manifest.get("metadata") or {}).get("dtype", "fp32")).lower()
        return {"float32": "fp32", "bfloat16": "bf16", "float16": "fp16"}.get(dt, dt)

    def discover_units(self) -> List[str]:
        """Return list of case IDs matching optional layer filter."""
        units: List[str] = []
        for case in self.manifest.get("cases", []):
            md = case.get("metadata") or {}
            fam = md.get("family", "linear")
            if fam == "attention" and not self.include_attention:
                continue
            lyr, _ = parse_ctlab_module_name(str(md.get("module", case["id"])))
            if self.layer_filter and f"layer_{lyr:02d}" not in self.layer_filter and str(lyr) not in self.layer_filter:
                continue
            units.append(case["id"])
        return units

    def summarize_manifest(self) -> Dict[str, Any]:
        """Pure-Python metadata summary (works without loading .npy tensor payloads)."""
        meta = self.manifest.get("metadata") or {}
        cases = self.manifest.get("cases", [])
        families: Dict[str, int] = {}
        modules: List[str] = []
        layers = set()
        for c in cases:
            md = c.get("metadata") or {}
            fam = md.get("family", "unknown")
            families[fam] = families.get(fam, 0) + 1
            lyr, mod = parse_ctlab_module_name(str(md.get("module", c["id"])))
            layers.add(lyr)
            modules.append(mod)
        return {
            "model_name": self.model_name(),
            "producer": meta.get("producer"),
            "training": meta.get("training"),
            "dtype": self.precision_name(),
            "sequence_length": meta.get("sequence_length"),
            "num_tensors": len(self.manifest.get("tensors", {})),
            "num_cases": len(cases),
            "families": families,
            "captured_layers": sorted(layers),
            "unique_modules": sorted(set(modules)),
            "data_bytes": self.manifest.get("data_bytes", 0),
        }

    def iter_unit_tensors(self, case_id: str, device: str = "cpu") -> Iterator[TensorItem]:
        import torch

        case = next(c for c in self.manifest["cases"] if c["id"] == case_id)
        md = case.get("metadata") or {}
        family = md.get("family", "linear")
        lyr, mod_name = parse_ctlab_module_name(str(md.get("module", case_id)))
        step = int(md.get("step", 0))
        rank = int(md.get("rank", 0))
        prec = self.precision_name()
        tensors_meta = self.manifest["tensors"]

        if family == "linear":
            role_map = dict(CTLAB_LINEAR_CORE_MAP)
            if self.include_extra_linear:
                role_map.update(CTLAB_LINEAR_EXTRA_MAP)
        elif family == "attention":
            role_map = dict(CTLAB_ATTN_ROLES)
        else:
            role_map = {}

        for raw_role, tid in case.get("tensors", {}).items():
            if raw_role not in role_map:
                continue
            tinfo = tensors_meta[tid]
            npy_path = os.path.join(self.root, tinfo["path"])
            if not os.path.isfile(npy_path):
                raise FileNotFoundError(
                    f"Missing .npy tensor file '{npy_path}' referenced by case '{case_id}' role '{raw_role}'"
                )
            arr = load_npy_as_torch(npy_path).to(device=device, dtype=torch.float32)
            orig_shape = list(arr.shape)
            # Collapse 4D attention [B, H, S, D] -> 3D [B*H, S, D] so per-head disparity is captured
            if arr.ndim == 4:
                arr = arr.reshape(arr.shape[0] * arr.shape[1], arr.shape[2], arr.shape[3]).contiguous()
            if arr.numel() == 0:
                continue

            operand, consumer_role, phase = role_map[raw_role]
            ident = {
                "step": step,
                "microbatch": 0,
                "rank": rank,
                "layer": lyr,
                "module": mod_name,
                "precision": prec,
                "operand": operand,
                "consumer_role": consumer_role,
                "raw_role": raw_role,
                "case_id": case_id,
                "family": family,
                "phase": phase,
                "consumer_shape": orig_shape,
                "transposed_in_consumer": False,
                "source_file": npy_path,
                "source_format": self.format_name,
                "tensor_sha256": tinfo.get("sha256"),
            }
            yield TensorItem(tensor=arr, identity=ident, group_ends=None, moe_info=None)


# ---------------------------------------------------------------------------
# Generic directory adapter (standalone .pt / .npy files)
# ---------------------------------------------------------------------------


class GenericDirAdapter:
    """Fallback adapter scanning any directory for ``.pt`` or ``.npy`` tensor files."""

    format_name = "generic"

    def __init__(self, root: str, model_label: Optional[str] = None):
        self.root = root
        self._model = model_label or Path(root).name or "generic_model"

    def model_name(self) -> str:
        return self._model

    def discover_units(self) -> List[str]:
        files = sorted(glob.glob(os.path.join(self.root, "**", "*.pt"), recursive=True))
        files += sorted(glob.glob(os.path.join(self.root, "**", "*.npy"), recursive=True))
        return files

    def iter_unit_tensors(self, unit_path: str, device: str = "cpu") -> Iterator[TensorItem]:
        import torch

        p = Path(unit_path)
        if p.suffix == ".npy":
            t = load_npy_as_torch(unit_path)
            raw_dtype = str(t.dtype).split(".")[-1]
            tensors = [(p.stem, t)]
        else:
            obj = torch.load(unit_path, map_location="cpu", weights_only=True)
            if isinstance(obj, torch.Tensor):
                raw_dtype = str(obj.dtype).split(".")[-1]
                tensors = [(p.stem, obj)]
            elif isinstance(obj, dict):
                tensors = [(str(k), v) for k, v in obj.items() if isinstance(v, torch.Tensor)]
                raw_dtype = str(tensors[0][1].dtype).split(".")[-1] if tensors else "float32"
            else:
                return

        rel = str(p.relative_to(self.root))
        lyr_m = re.search(r"layer[_.]?(\d+)", rel)
        lyr = int(lyr_m.group(1)) if lyr_m else 0
        prec = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(raw_dtype, raw_dtype)

        for name, tensor in tensors:
            if tensor.numel() == 0:
                continue
            tf = tensor.to(device=device, dtype=torch.float32)
            if tf.ndim == 4:
                tf = tf.reshape(tf.shape[0] * tf.shape[1], tf.shape[2], tf.shape[3]).contiguous()
            ident = {
                "step": 0,
                "microbatch": 0,
                "rank": 0,
                "layer": lyr,
                "module": p.parent.name if p.parent != Path(self.root) else "root",
                "precision": prec,
                "operand": name,
                "consumer_role": "forward",
                "phase": "unknown",
                "consumer_shape": list(tensor.shape),
                "transposed_in_consumer": False,
                "source_file": unit_path,
                "source_format": self.format_name,
            }
            yield TensorItem(tensor=tf, identity=ident)


def detect_adapter(
    root: str,
    fmt: str = "auto",
    **kwargs: Any,
):
    """Instantiate the appropriate adapter for ``root`` (auto-detecting ``ctlab_manifest``, ``dsv41``, or ``generic``)."""
    root_p = Path(root)
    if fmt == "auto":
        if (root_p.is_file() and root_p.name.endswith(".json")) or (root_p / "manifest.json").is_file():
            fmt = "ctlab_manifest"
        elif (root_p / "bf16" / "module_dump").is_dir() or (root_p / "mxfp8" / "module_dump").is_dir():
            fmt = "dsv41"
        else:
            fmt = "generic"

    if fmt == "dsv41":
        return DeepSeekV41Adapter(
            root=root,
            entry_snapshot=kwargs.get("entry_snapshot"),
            precisions=kwargs.get("precisions"),
            steps=kwargs.get("steps"),
            ranks=kwargs.get("ranks"),
            layers=kwargs.get("layers"),
        )
    if fmt == "ctlab_manifest":
        return CtlabManifestAdapter(
            root=root,
            manifest_path=kwargs.get("manifest_path"),
            include_extra_linear=kwargs.get("include_extra_linear", True),
            include_attention=kwargs.get("include_attention", True),
            layers=kwargs.get("layers"),
        )
    if fmt == "generic":
        return GenericDirAdapter(root=root, model_label=kwargs.get("model_name"))
    raise ValueError(f"Unknown dump format: {fmt}")
