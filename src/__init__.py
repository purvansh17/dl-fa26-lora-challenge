"""Arithmetic LoRA project. Run modules from the repository root, e.g. `python -m src.train`.

The modules import each other by bare name (`from predict import ...`) so that they also run as plain
files: release.py copies predict.py beside an adapter, and the trainers relaunch themselves in fresh processes.
"""
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent
for _path in (_SRC.parent / "project2_starterkit", _SRC):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
