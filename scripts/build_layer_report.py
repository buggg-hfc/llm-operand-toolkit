#!/usr/bin/env python3
"""CLI entrypoint for upgrading profiles.json and generating the formal Markdown characterization report."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_operand_toolkit.report_builder import main

if __name__ == "__main__":
    main()
