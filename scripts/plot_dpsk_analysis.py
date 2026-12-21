#!/usr/bin/env python3
"""CLI wrapper for llm_operand_toolkit.visualizer (generates 300-DPI PNG charts, CSV tables & HTML gallery)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_operand_toolkit.visualizer import main  # noqa: E402

if __name__ == "__main__":
    main()
