"""Run a resolved QAD plan in the search process or a torchrun worker."""

import argparse
import json
import os
from pathlib import Path

from . import run_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--search", action="store_true")
    cli = parser.parse_args()
    plan = json.loads(cli.plan.read_text(encoding="utf-8"))
    args = argparse.Namespace(**plan["options"])
    args.weights = Path(args.weights)
    config_path = cli.plan.with_name("auto_quantize_config.pt") if args.strategy == "auto" else None
    if cli.search:
        if config_path is None:
            parser.error("--search requires the auto strategy")
        args.device = args.device.split(",")[0]
        args.batch = plan["per_rank_batch"]
        return run_training(args, 1, True, config_path)

    world_size = plan["world_size"]
    if int(os.environ.get("WORLD_SIZE", "1")) != world_size:
        parser.error("torchrun process count does not match the QAD plan")
    if config_path is not None and not config_path.is_file():
        parser.error(f"AutoQuantize search output is missing: {config_path}")
    return run_training(args, world_size, False, config_path)


if __name__ == "__main__":
    raise SystemExit(main())
