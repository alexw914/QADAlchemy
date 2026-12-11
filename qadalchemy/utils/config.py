"""Read stage presets and apply typed defaults before parsing CLI overrides."""

import argparse
import json
import sys
from pathlib import Path


def parse_stage_args(parser, stage, argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--config" not in parser._option_string_actions:
        parser.add_argument("--config", type=Path, help="JSON stage preset")
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", type=Path)
    options, _ = bootstrap.parse_known_args(argv)
    if options.config is not None:
        try:
            config = json.loads(options.config.read_text(encoding="utf-8"))
            if config.get("format") == "qad-run" and stage == "qad":
                runtime_keys = {"exist_ok", "task", "trust_checkpoint"}
                values = {
                    key: value
                    for key, value in config["options"].items()
                    if key not in runtime_keys
                }
            else:
                common = config.get("common", {})
                if stage == "export":
                    common = {key: common[key] for key in ("imgsz",) if key in common}
                values = {**common, **config.get(stage, {})}
                if stage == "train" and "task" in config:
                    values.setdefault("task", config["task"])
                if "trust_checkpoint" in values:
                    raise ValueError(
                        "pass --trust-checkpoint explicitly on the command line"
                    )
            actions = {
                action.dest: action
                for action in parser._actions
                if action.dest not in {"help", "config"}
            }
            for key, value in values.items():
                action = actions.get(key)
                if action is None:
                    raise ValueError(f"unknown {stage} option {key!r}")
                if value is None:
                    continue
                if isinstance(action.default, bool):
                    if type(value) is not bool:
                        raise ValueError(f"{key!r} must be a boolean")
                elif action.nargs in ("+", "*"):
                    value = (
                        [str(item) for item in value]
                        if isinstance(value, list)
                        else [str(value)]
                    )
                elif action.type:
                    value = action.type(value)
                if action.choices is not None and value not in action.choices:
                    raise ValueError(
                        f"invalid {key!r} value {value!r}, expected one of {action.choices}"
                    )
                parser.set_defaults(**{key: value})
                action.required = False
        except (
            OSError,
            ValueError,
            TypeError,
            AttributeError,
            KeyError,
            argparse.ArgumentTypeError,
        ) as exc:
            parser.error(f"{options.config}: {exc}")
    return parser.parse_args(argv)
