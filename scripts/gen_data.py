#!/usr/bin/env python3
"""CLI entrypoint & importable helper re-exporting ``gen_data`` and ``gen_matmul_data`` (in-memory by default)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_operand_toolkit.generator import gen_data, gen_matmul_data, main

__all__ = ["gen_data", "gen_matmul_data", "main"]

if __name__ == "__main__":
    main()
