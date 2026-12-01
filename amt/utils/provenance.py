"""Run provenance: what code, environment and arguments produced a checkpoint.

Stored inside every checkpoint and as `run_info.json` next to it, so a result
can be traced back to an exact commit and command line."""
from __future__ import annotations

import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _version(module: str) -> str | None:
    try:
        return __import__(module).__version__
    except Exception:  # noqa: BLE001 - a missing optional package is not an error here
        return None


def collect_run_info(extra: dict | None = None) -> dict:
    """Git commit (and whether the tree had uncommitted changes), package
    versions, platform, command line and UTC start time, plus `extra`."""
    status = _git("status", "--porcelain", "--untracked-files=no")
    info = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "versions": {m: _version(m) for m in ("torch", "numpy", "librosa", "mir_eval", "pretty_midi")},
        "argv": list(sys.argv),
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if extra:
        info.update(extra)
    return info
