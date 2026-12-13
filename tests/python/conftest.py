import sys
from pathlib import Path

# Make tools/ importable (convert.py, llmbin.py) without packaging it.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
