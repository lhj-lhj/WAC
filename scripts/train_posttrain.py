#!/usr/bin/env python3
"""Stage2 rollout adaptation; see ``python scripts/train_posttrain.py --help``."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party/flux2/src")]

from wac.train.adaptation.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
