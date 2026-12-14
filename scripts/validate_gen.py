#!/usr/bin/env python3
"""CLI entrypoint for closed-loop validation of synthetic operands against real dumps."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_operand_toolkit.validator import main

if __name__ == "__main__":
    main()
