#!/usr/bin/env python3
"""CLI entrypoint to plot 4-level Real vs Synthetic (gen_data) vs Gaussian fidelity figures (V1-V4 PNGs + HTML gallery)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_operand_toolkit.validation_plotter import main

if __name__ == "__main__":
    main()
