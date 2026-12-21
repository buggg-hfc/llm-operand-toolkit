#!/usr/bin/env python3
"""CLI wrapper for llm_operand_toolkit.plot_3d (3D bar histograms, 3D surfaces & offline rotatable 3D HTML)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_operand_toolkit.plot_3d import main  # noqa: E402

if __name__ == "__main__":
    main()
