#!/usr/bin/env python3
"""CLI wrapper for llm_operand_toolkit.ppt_exporter (generates 8-slide leadership .pptx + offline HTML deck)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_operand_toolkit.ppt_exporter import main  # noqa: E402

if __name__ == "__main__":
    main()
