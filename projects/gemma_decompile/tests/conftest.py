"""Configure import paths so ``pytest projects/gemma_decompile/tests`` runs from Halo repo root."""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"

for _entry in (str(_PROJECT_ROOT), str(_SRC_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)
