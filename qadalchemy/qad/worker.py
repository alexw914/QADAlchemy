"""Run a resolved QAD plan in a torchrun worker."""

import argparse
import json
import os
from pathlib import Path

from . import run_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    cli = parser.parse_args()
    plan = json.loads(cli.plan.read_text(encoding="utf-8"))
    args = argparse.Namespace(**plan["options"])
    args.weights = Path(args.weights)
    world_size = plan["world_size"]
    if int(os.environ.get("WORLD_SIZE", "1")) != world_size:
        parser.error("torchrun process count does not match the QAD plan")
    return run_training(args, world_size)


if __name__ == "__main__":
    raise SystemExit(main())
