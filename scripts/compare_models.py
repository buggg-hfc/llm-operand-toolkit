#!/usr/bin/env python3
"""CLI entrypoint for cross-model operand numerical comparison (e.g. DeepSeek V4.1 vs Qwen2.5-3B)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_operand_toolkit.comparator import main

if __name__ == "__main__":
    main()
