"""Environment loading for live runs.

The live scripts used to read `~/.hermes/.env` unconditionally, which made the
package unusable anywhere that file does not exist (including CI, where pytest
could not even collect the test files). Nothing here raises: if there is no env
file, the process environment is used as-is.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_ENV_FILE = Path.home() / ".hermes" / ".env"


def env_file_path() -> Path | None:
    """The env file to read, or None if there is not one.

    `CAB_ENV_FILE` wins when set. Otherwise `~/.hermes/.env` is used if it exists.
    """
    override = os.environ.get("CAB_ENV_FILE")
    if override:
        return Path(override).expanduser()
    if DEFAULT_ENV_FILE.exists():
        return DEFAULT_ENV_FILE
    return None


def load_env_file(path: str | os.PathLike[str] | None = None) -> bool:
    """Load `KEY=value` lines into `os.environ` without overwriting what is set.

    Args:
        path: Explicit env file. Defaults to `CAB_ENV_FILE`, then `~/.hermes/.env`.

    Returns:
        True if a file was read, False if there was nothing to read.
    """
    target = Path(path).expanduser() if path is not None else env_file_path()
    if target is None or not target.is_file():
        return False

    for raw in target.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        os.environ.setdefault(key, value.strip().strip('"').strip("'"))
    return True
