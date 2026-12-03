"""Remembers which personality was chosen at run time, so it survives restarts and reboots."""

import json
import os
import re
import tempfile
from typing import Optional

STATE_FILENAME = "active_personality.json"

# A personality name that is safe to store; a file path is never remembered.
_SAVEABLE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def default_state_path(repo_root: str) -> str:
    """Return the path of the saved-personality file.

    Args:
        repo_root: Root directory of the installation (`/app` in the container).

    Returns:
        Path inside the `data` directory, which the container keeps on a volume.
    """
    return os.path.join(repo_root, "data", STATE_FILENAME)


def is_saveable(name: str) -> bool:
    """Return True when a personality name can be stored (a plain name, not a path).

    Args:
        name: Personality name or JSON path.
    """
    return bool(name) and bool(_SAVEABLE_NAME.match(name))


def load(path: str) -> Optional[str]:
    """Read the saved personality name.

    Args:
        path: Saved-personality file.

    Returns:
        The saved name, or None when the file is missing or unreadable.
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            name = json.load(handle).get("personality")
    except (OSError, ValueError, AttributeError):
        return None
    return name if isinstance(name, str) and is_saveable(name) else None


def save(path: str, name: str) -> None:
    """Write the personality name atomically.

    Args:
        path: Saved-personality file.
        name: Personality name to remember.

    Raises:
        ValueError: If the name is not a plain personality name.
        OSError: If the file cannot be written.
    """
    if not is_saveable(name):
        raise ValueError(f"Cannot remember personality '{name}'.")
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    descriptor, temp_path = tempfile.mkstemp(dir=directory, prefix=".active_personality.")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump({"personality": name}, handle)
            handle.write("\n")
        os.chmod(temp_path, 0o644)  # the name is not secret; the host user can read and delete it
        os.replace(temp_path, path)
    except OSError:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise
