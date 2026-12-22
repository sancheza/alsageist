"""Remembers playback volume across restarts and reboots."""

import json
import math
import os
from typing import Optional

from core import system_utils

STATE_FILENAME = "volume.json"


def default_state_path(repo_root: str) -> str:
    """Return the path of the saved-volume file.

    Args:
        repo_root: Root directory of the installation (`/app` in the container).

    Returns:
        Path inside the `data` directory, which the container keeps on a volume.
    """
    return os.path.join(repo_root, "data", STATE_FILENAME)


def load(path: str) -> Optional[float]:
    """Read the saved playback volume ratio (0.0 to 1.0).

    Args:
        path: Saved-volume JSON file.

    Returns:
        Saved volume ratio rounded to two decimal places, or None when missing or invalid.
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle).get("volume")
    except (OSError, ValueError, AttributeError):
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    value = float(raw)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        return None
    return round(value, 2)


def save(path: str, volume: float) -> None:
    """Write the playback volume ratio atomically.

    Args:
        path: Saved-volume JSON file.
        volume: Playback volume ratio (0.0 to 1.0).

    Raises:
        ValueError: If volume is not finite or outside 0.0..1.0.
        OSError: If the file cannot be written.
    """
    if isinstance(volume, bool) or not isinstance(volume, (int, float)):
        raise ValueError(f"Invalid volume '{volume}'.")
    value = float(volume)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"Volume out of range: {volume}")
    system_utils.write_json_atomic(path, {"volume": round(value, 2)}, prefix=".volume.")
