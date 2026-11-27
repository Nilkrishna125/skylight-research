"""Record which code and configuration produced a benchmark result.

Result directories are named only by the user's config name, and resumability
skips directories that already contain results. These identities let resume
logic refuse to mix results from different configurations or code versions.
"""

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

from .data import make_serializable

REPO_ROOT = Path(__file__).resolve().parents[2]


def stable_hash(value: Any) -> str:
    """SHA-256 of a value's JSON form (dataclasses keep their type names)."""
    text = json.dumps(
        make_serializable(value), sort_keys=True, separators=(",", ":"), default=str
    )
    return hashlib.sha256(text.encode()).hexdigest()


def code_provenance(root: Path = REPO_ROOT) -> Dict[str, Optional[Any]]:
    """Git commit and uncommitted tracked changes of the checkout at ``root``.

    Untracked files are not included. Outside a git checkout every field is None.
    """

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    try:
        commit = git("rev-parse", "HEAD").strip()
        diff = git("diff", "HEAD", "--", ".")
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None, "git_diff_sha256": None}
    return {
        "git_commit": commit,
        "git_dirty": bool(diff),
        "git_diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None,
    }
