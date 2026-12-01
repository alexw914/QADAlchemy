"""Shared path, environment, run directory, and runtime helpers for toolkit scripts."""

import os
import sys
from pathlib import Path

from .default import WORKSPACE


def ensure_env():
    """Prefer sibling ultralytics source checkout if present; otherwise use system/uv-installed ultralytics."""
    repo = WORKSPACE.parent
    if not (repo / "ultralytics" / "__init__.py").is_file():
        return
    repo_str = str(repo)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    inherited = os.environ.get("PYTHONPATH")
    if not inherited or inherited.split(os.pathsep)[0] != repo_str:
        os.environ["PYTHONPATH"] = os.pathsep.join((repo_str, inherited)) if inherited else repo_str


def reserve_run_dir(project, name):
    """Atomically reserve a unique run directory before launching multi-rank processes."""
    ensure_env()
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


def install_dataloader_cleanup_fix():
    """Shut down InfiniteDataLoader workers cleanly before Python exit tears down child processes."""
    import atexit
    import weakref
    from ultralytics.data.build import InfiniteDataLoader

    if getattr(InfiniteDataLoader, "_clean_shutdown_installed", False):
        return

    live_loaders = weakref.WeakSet()
    original_init = InfiniteDataLoader.__init__

    def shutdown_loader(loader):
        iterator = getattr(loader, "iterator", None)
        shutdown = getattr(iterator, "_shutdown_workers", None)
        if shutdown is not None:
            try:
                shutdown()
            except Exception:
                pass

    def tracked_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        live_loaders.add(self)

    def shutdown_all():
        for loader in list(live_loaders):
            shutdown_loader(loader)

    InfiniteDataLoader.__init__ = tracked_init
    InfiniteDataLoader.__del__ = shutdown_loader
    InfiniteDataLoader._clean_shutdown_installed = True
    # Registered after torch.utils.data._utils, so LIFO atexit runs this before python_exit_status=True.
    atexit.register(shutdown_all)
