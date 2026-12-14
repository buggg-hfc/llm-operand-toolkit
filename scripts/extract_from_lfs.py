#!/usr/bin/env python3
"""Stream split tar.zst volumes directly from a Git LFS object cache (zero extra disk copy)."""

from __future__ import annotations

import argparse
import glob
import os
import sys
from typing import List, Tuple

CHUNK_SIZE = 8 * 1024 * 1024


def resolve_part_files(repo_dir: str, subdir: str, prefix: str) -> List[Tuple[str, int]]:
    """Resolve each ``<prefix>.tar.zst.part*`` pointer (or real file) to ``(real_path, expected_size)``."""
    part_dir = os.path.join(repo_dir, subdir)
    parts = sorted(glob.glob(os.path.join(part_dir, f"{prefix}.tar.zst.part*")))
    if not parts:
        raise FileNotFoundError(f"No '{prefix}.tar.zst.part*' files found under {part_dir}")

    resolved: List[Tuple[str, int]] = []
    for p in parts:
        st_size = os.path.getsize(p)
        if st_size < 1024:
            oid = None
            exp_size = None
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("oid sha256:"):
                        oid = line.strip().split(":", 1)[1]
                    elif line.startswith("size "):
                        exp_size = int(line.strip().split(" ", 1)[1])
            if not oid or exp_size is None:
                raise ValueError(f"Invalid Git LFS pointer file: {p}")
            obj_path = os.path.join(repo_dir, ".git", "lfs", "objects", oid[:2], oid[2:4], oid)
            if not os.path.isfile(obj_path):
                raise FileNotFoundError(f"Missing LFS object for {os.path.basename(p)}: {obj_path}")
            actual_size = os.path.getsize(obj_path)
            if actual_size != exp_size:
                raise ValueError(f"Size mismatch for {obj_path}: actual={actual_size}, expected={exp_size}")
            resolved.append((obj_path, exp_size))
        else:
            resolved.append((p, st_size))
    return resolved


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream split tar.zst volumes directly from Git LFS cache to stdout.")
    ap.add_argument("--repo", required=True, help="Git repository root containing .git/lfs/objects")
    ap.add_argument("--subdir", default="DeepSeekV41_10L_8NPU_BF16_MXFP8_30steps_capture_1_15_30")
    ap.add_argument("--prefix", required=True, choices=["bf16", "mxfp8"])
    ap.add_argument("--verify-only", action="store_true", help="Verify all parts exist and match expected sizes, then exit")
    args = ap.parse_args()

    resolved = resolve_part_files(args.repo, args.subdir, args.prefix)
    total_gib = sum(sz for _, sz in resolved) / (1024 ** 3)
    if args.verify_only:
        print(f"[extract_from_lfs] OK: prefix={args.prefix}, parts={len(resolved)}, total={total_gib:.2f} GiB", file=sys.stderr)
        return

    out = sys.stdout.buffer
    for path, _ in resolved:
        with open(path, "rb") as f:
            while True:
                buf = f.read(CHUNK_SIZE)
                if not buf:
                    break
                out.write(buf)
    out.flush()


if __name__ == "__main__":
    main()
