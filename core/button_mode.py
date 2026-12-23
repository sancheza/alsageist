"""Button modes, and remembering a mode chosen at run time across restarts and reboots."""

import json
import os

from core import system_utils

SIMPLE = "simple"  # every press mutes or unmutes the microphone
ADVANCED = "advanced"  # press: volume; medium hold: sleep/wake; long hold: power off
MODES = (SIMPLE, ADVANCED)
DEFAULT_MODE = SIMPLE
STATE_FILENAME = "button_mode.json"


def default_state_path(repo_root: str) -> str:
    """Return the path of the saved button-mode file.

    Args:
        repo_root: Root directory of the installation (`/app` in the container).

    Returns:
        Path inside the `data` directory, which the container keeps on a volume.
    """
    return os.path.join(repo_root, "data", STATE_FILENAME)


def resolve(path: str, configured: str) -> str:
    """Return the mode to start with: the saved one, unless the configuration changed since.

    A saved choice that was made under a different configured mode is deleted, so
    editing the configuration file always takes effect.

    Args:
        path: Saved button-mode file.
        configured: Mode set by the configuration (BUTTON_MODE).

    Returns:
        SIMPLE or ADVANCED.
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        mode, saved_under = data.get("button_mode"), data.get("configured")
    except (OSError, ValueError, AttributeError):
        return configured
    if saved_under == configured and mode in MODES:
        return mode
    try:
        os.remove(path)
    except OSError as exc:
        print(f"Warning: could not remove the outdated button mode file: {exc}")
    return configured


def save(path: str, mode: str, configured: str) -> None:
    """Write the chosen button mode atomically.

    Args:
        path: Saved button-mode file.
        mode: Mode chosen at run time.
        configured: Mode set by the configuration at the time of the choice.

    Raises:
        ValueError: If mode is not a button mode.
        OSError: If the file cannot be written.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown button mode '{mode}'.")
    system_utils.write_json_atomic(path, {"button_mode": mode, "configured": configured}, prefix=".button_mode.")
