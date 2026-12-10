"""Minimal zero-dependency .env loader for local ML scripts."""

from __future__ import annotations

import os
from pathlib import Path

from ml.src.config import REPO_ROOT


def load_env_file(env_path: Path | None = None) -> int:
    """Load key=value pairs from `.env` into `os.environ` if not already set.

    Returns the count of keys loaded (never logs or returns secret values).
    """
    target = env_path or (REPO_ROOT / ".env")
    if not target.exists():
        return 0

    loaded = 0
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        if key and key not in os.environ:
            os.environ[key] = val
            loaded += 1
    return loaded
