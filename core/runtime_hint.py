"""Helpful error reporting when AlsaGeist scripts run outside their environment.

Uses only the Python standard library so entry points can load it even when
``core`` or third-party dependencies are not installed in the invoking Python.
"""

import os
import shlex
import shutil
import subprocess
import sys
from typing import Optional, Sequence, Tuple

DEFAULT_CONTAINER = "alsageist"
SYSTEMD_UNIT_PATH = "/etc/systemd/system/alsageist.service"
_DOCKER_TIMEOUT_SEC = 2.0


def _in_container() -> bool:
    """Return True when executing inside a container."""
    if os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv"):
        return True
    try:
        with open("/proc/1/cgroup", "rt", encoding="utf-8") as handle:
            content = handle.read()
            return "docker" in content or "containerd" in content or "kubepods" in content
    except OSError:
        return False


def _systemd_uses_docker(unit_path: str = SYSTEMD_UNIT_PATH) -> bool:
    """Return True if the installed systemd unit launches Docker Compose."""
    try:
        with open(unit_path, "rt", encoding="utf-8") as handle:
            return "docker compose" in handle.read()
    except OSError:
        return False


def _docker_container_state(container: str) -> Optional[str]:
    """Return 'running', 'stopped', or None if Docker or the container is unavailable."""
    if not shutil.which("docker"):
        return None
    try:
        result = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", container],
            capture_output=True,
            text=True,
            timeout=_DOCKER_TIMEOUT_SEC,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return "running" if result.stdout.strip().lower() == "true" else "stopped"


def _find_venv_dir(repo_root: str) -> Optional[str]:
    """Return the relative virtual environment directory name if one exists."""
    for name in ("venv", ".venv"):
        candidate = os.path.join(repo_root, name, "bin", "python3")
        if os.path.exists(candidate):
            return name
    return None


def detect_runtime_mode(
    repo_root: str,
    container: str = DEFAULT_CONTAINER,
    systemd_unit_path: str = SYSTEMD_UNIT_PATH,
) -> Tuple[str, Optional[str]]:
    """Detect how AlsaGeist is deployed on this machine.

    Args:
        repo_root: Absolute path to the AlsaGeist repository root.
        container: Expected Docker container name.
        systemd_unit_path: Path to the systemd service unit file.

    Returns:
        Tuple of (mode, detail) where mode is one of ``'inside_container'``,
        ``'docker_running'``, ``'docker_stopped'``, ``'venv'``, or ``'uninstalled'``,
        and detail is the container name or venv directory name when applicable.
    """
    if _in_container():
        return "inside_container", None

    state = _docker_container_state(container)
    if state == "running":
        return "docker_running", container
    if state == "stopped" or _systemd_uses_docker(systemd_unit_path):
        return "docker_stopped", container

    venv_dir = _find_venv_dir(repo_root)
    if venv_dir is not None:
        return "venv", venv_dir

    return "uninstalled", None


def _relative_script_path(script_path: str, repo_root: str) -> str:
    """Return script_path relative to repo_root when inside the repository."""
    abs_script = os.path.abspath(script_path)
    abs_root = os.path.abspath(repo_root)
    try:
        rel = os.path.relpath(abs_script, abs_root)
    except ValueError:
        return script_path
    if rel == ".." or rel.startswith(f"..{os.sep}"):
        return script_path
    return rel


def _needs_interactive_tty(rel_script: str, argv: Sequence[str]) -> bool:
    """Return True when the invoked script command expects interactive stdin."""
    if os.path.basename(rel_script) != "add_intent.py":
        return False
    non_interactive_flags = {"-h", "--help", "-v", "--version", "--check", "--search", "--list", "-q", "--question"}
    return not any(arg in non_interactive_flags or arg.startswith(("--check=", "--search=", "-q=")) for arg in argv)


def format_missing_env_message(
    exc: ModuleNotFoundError,
    script_path: str,
    argv: Optional[Sequence[str]] = None,
    repo_root: Optional[str] = None,
    container: Optional[str] = None,
) -> str:
    """Format an actionable message explaining how to invoke an AlsaGeist script.

    Args:
        exc: The ``ModuleNotFoundError`` raised while importing dependencies.
        script_path: ``__file__`` of the entry-point script.
        argv: Command-line arguments (defaults to ``sys.argv[1:]``).
        repo_root: Repository root override (defaults to parent of ``core/``).
        container: Docker container name override (defaults to ``$ALSAGEIST_CONTAINER`` or ``alsageist``).

    Returns:
        Multi-line error message suitable for printing to stderr.
    """
    root = repo_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    args = list(sys.argv[1:] if argv is None else argv)
    target_container = (container or os.environ.get("ALSAGEIST_CONTAINER", "")).strip() or DEFAULT_CONTAINER
    missing = getattr(exc, "name", None) or str(exc)

    rel_script = _relative_script_path(script_path, root)
    quoted_cmd = " ".join(shlex.quote(part) for part in [rel_script, *args])
    is_main = os.path.basename(rel_script) == "main.py"
    docker_flags = "-it " if _needs_interactive_tty(rel_script, args) else ""

    mode, detail = detect_runtime_mode(root, container=target_container)

    if mode == "docker_running":
        if is_main:
            return (
                f"Error: Missing Python module '{missing}' in the host environment.\n"
                f"AlsaGeist is already running in Docker (container '{detail}'). Manage it with:\n"
                "  sudo systemctl status alsageist\n"
                "  docker compose logs -f"
            )
        return (
            f"Error: Missing Python module '{missing}' in the host environment.\n"
            "AlsaGeist is running in Docker. To run this command, prefix it with docker exec:\n"
            f"  docker exec {docker_flags}{detail} python3 {quoted_cmd}"
        )

    if mode == "docker_stopped":
        if is_main:
            return (
                f"Error: Missing Python module '{missing}' in the host environment.\n"
                "AlsaGeist is configured for Docker. Start the container with:\n"
                "  docker compose up -d"
            )
        return (
            f"Error: Missing Python module '{missing}' in the host environment.\n"
            f"AlsaGeist is configured for Docker (container '{detail}' is not running).\n"
            "Start the container with `docker compose up -d`, then prefix this command with docker exec:\n"
            f"  docker exec {docker_flags}{detail} python3 {quoted_cmd}"
        )

    if mode == "venv":
        return (
            f"Error: Missing Python module '{missing}' in the current Python environment.\n"
            f"AlsaGeist is installed in '{detail}/'. Activate it first or run:\n"
            f"  ./{detail}/bin/python3 {quoted_cmd}"
        )

    return (
        f"Error: Missing Python module '{missing}'.\n"
        "Run inside Docker (`docker exec alsageist python3 ...`) or install dependencies in a virtual environment:\n"
        "  python3 -m venv venv && source venv/bin/activate && pip install -c constraints.txt -e \".[rpi]\""
    )


def exit_with_missing_env(exc: ModuleNotFoundError, script_path: str) -> int:
    """Print the environment guidance message to stderr and return exit code 1.

    Args:
        exc: The ``ModuleNotFoundError`` raised during import.
        script_path: ``__file__`` of the entry-point script.

    Returns:
        Exit status code ``1``.
    """
    print(format_missing_env_message(exc, script_path), file=sys.stderr)
    return 1
