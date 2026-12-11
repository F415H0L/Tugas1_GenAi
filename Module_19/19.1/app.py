from __future__ import annotations

import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = str(MODULE_ROOT / "19.3")
if CORE_DIR not in sys.path:
    sys.path.insert(0, CORE_DIR)
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from main import app, create_app  # noqa: E402

__all__ = ["app", "create_app"]
