#!/usr/bin/env python3
"""CLI wrapper for MXFP8 root-cause & optimization ablation (single-step 3-MatMul + multi-step drift)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llm_operand_toolkit.ablation import main  # noqa: E402

if __name__ == "__main__":
    main()
