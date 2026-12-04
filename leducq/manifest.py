"""Index the exact saved inputs, models, code and results with SHA256 hashes."""
import hashlib
import json
import platform
import subprocess
from pathlib import Path
import numpy as np
import torch


def main():
    files = [Path("pyproject.toml"), Path("requirements-lock.txt")]
    for directory in ("leducq", "tests", "docs", "artifacts", "results"):
        files += [p for p in Path(directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    target = Path("results/manifest.json")
    files = sorted(set(p for p in files if p != target))
    manifest = {"snapshot_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "worktree_status_before_manifest": subprocess.check_output(["git", "status", "--porcelain"], text=True),
                "snapshot_note": "Integrity snapshot of saved artifacts, not an assertion that every historical run used this final source revision.",
                "python": platform.python_version(), "platform": platform.platform(),
                "numpy": np.__version__, "torch": torch.__version__,
                "files": {p.as_posix(): {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size} for p in files}}
    target.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
