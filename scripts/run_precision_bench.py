#!/usr/bin/env python3
"""Run LLM-Precision-Bench (18-case, 5-tier operator precision regression suite & scorecard)."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from llm_operand_toolkit.benchmark import main  # noqa: E402

if __name__ == "__main__":
    main()
