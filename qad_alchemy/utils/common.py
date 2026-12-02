"""Shared path, environment, run directory, and runtime helpers for toolkit scripts."""

from pathlib import Path


def reserve_run_dir(project, name):
    """Atomically reserve a unique run directory before launching multi-rank processes."""
    from ultralytics.utils.files import increment_path

    requested = Path(project) / name
    while True:
        run = increment_path(requested)
        try:
            run.mkdir(parents=True)
            return run
        except FileExistsError:
            if run == requested and not run.exists():
                raise
