"""Example: run Quantization-Aware Distillation (QAD) fine-tuning with qadalchemy."""

import sys
from pathlib import Path

try:
    from qadalchemy.cli.qad import main
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from qadalchemy.cli.qad import main

if __name__ == "__main__":
    raise SystemExit(main())
