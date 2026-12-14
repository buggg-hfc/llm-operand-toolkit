#!/usr/bin/env python3
"""CLI entrypoint for configurable BF16/MXFP8 synthetic operand & batch suite generation."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_operand_toolkit.generator import main

if __name__ == "__main__":
    main()
