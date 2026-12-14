#!/usr/bin/env python3
"""CLI entrypoint for unified LLM BF16/MXFP8 operand analysis (DeepSeek V4.1, Qwen ctlab, generic dirs)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_operand_toolkit.analyzer import main

if __name__ == "__main__":
    main()
