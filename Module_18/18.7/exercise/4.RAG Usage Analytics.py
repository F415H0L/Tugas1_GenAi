import runpy
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2]
runpy.run_path(str(MODULE_ROOT / "18.3" / "1.RAG Chat App.py"))
