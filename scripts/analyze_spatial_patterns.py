#!/usr/bin/env python3
"""CLI wrapper for llm_operand_toolkit.spatial_analyzer (directional, positional, periodic & persistence outlier analysis)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_operand_toolkit.spatial_analyzer import main  # noqa: E402

if __name__ == "__main__":
    main()
