"""Unit tests for core/runtime_hint.py and missing-environment guards in entry scripts."""

import os
import subprocess
import sys
from unittest.mock import MagicMock

import pytest

from core import runtime_hint

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_detect_runtime_mode_inside_container(monkeypatch, tmp_path):
    """Inside a container, never suggest wrapping the command with docker exec."""
    monkeypatch.setattr(runtime_hint, "_in_container", lambda: True)
    mode, detail = runtime_hint.detect_runtime_mode(str(tmp_path))
    assert mode == "inside_container"
    assert detail is None


def test_detect_runtime_mode_docker_running(monkeypatch, tmp_path):
    """Running Docker container is detected as docker_running."""
    monkeypatch.setattr(runtime_hint, "_in_container", lambda: False)
    monkeypatch.setattr(runtime_hint.shutil, "which", lambda cmd: "/usr/bin/docker")
    monkeypatch.setattr(
        runtime_hint.subprocess,
        "run",
        lambda *a, **kw: MagicMock(returncode=0, stdout="true\n"),
    )
    mode, detail = runtime_hint.detect_runtime_mode(str(tmp_path), container="alsageist")
    assert mode == "docker_running"
    assert detail == "alsageist"


def test_detect_runtime_mode_docker_stopped_via_systemd(monkeypatch, tmp_path):
    """A systemd unit invoking docker compose identifies Docker even when docker CLI is unavailable."""
    unit = tmp_path / "alsageist.service"
    unit.write_text("ExecStart=/usr/bin/docker compose up -d\n", encoding="utf-8")

    monkeypatch.setattr(runtime_hint, "_in_container", lambda: False)
    monkeypatch.setattr(runtime_hint.shutil, "which", lambda cmd: None)
    mode, detail = runtime_hint.detect_runtime_mode(
        str(tmp_path),
        container="alsageist",
        systemd_unit_path=str(unit),
    )
    assert mode == "docker_stopped"
    assert detail == "alsageist"


def test_detect_runtime_mode_venv(monkeypatch, tmp_path):
    """When Docker is absent and venv/bin/python3 exists, report venv."""
    venv_py = tmp_path / "venv" / "bin" / "python3"
    venv_py.parent.mkdir(parents=True)
    venv_py.write_text("", encoding="utf-8")

    monkeypatch.setattr(runtime_hint, "_in_container", lambda: False)
    monkeypatch.setattr(runtime_hint.shutil, "which", lambda cmd: None)
    mode, detail = runtime_hint.detect_runtime_mode(
        str(tmp_path),
        systemd_unit_path=str(tmp_path / "missing.service"),
    )
    assert mode == "venv"
    assert detail == "venv"


def test_detect_runtime_mode_uninstalled(monkeypatch, tmp_path):
    """When neither Docker nor venv is present, report uninstalled."""
    monkeypatch.setattr(runtime_hint, "_in_container", lambda: False)
    monkeypatch.setattr(runtime_hint.shutil, "which", lambda cmd: None)
    mode, detail = runtime_hint.detect_runtime_mode(
        str(tmp_path),
        systemd_unit_path=str(tmp_path / "missing.service"),
    )
    assert mode == "uninstalled"
    assert detail is None


def test_format_message_docker_running_ctl(monkeypatch):
    """alsageist_ctl.py suggests prefixing with docker exec when running in Docker."""
    monkeypatch.setattr(runtime_hint, "detect_runtime_mode", lambda *a, **kw: ("docker_running", "alsageist"))
    exc = ModuleNotFoundError("No module named 'core'", name="core")
    msg = runtime_hint.format_missing_env_message(
        exc,
        os.path.join(REPO_ROOT, "scripts", "alsageist_ctl.py"),
        argv=["volume", "40"],
        repo_root=REPO_ROOT,
    )
    assert "docker exec alsageist python3 scripts/alsageist_ctl.py volume 40" in msg


def test_format_message_docker_running_quotes_args(monkeypatch):
    """Arguments with spaces are shell-quoted in the suggested docker exec command."""
    monkeypatch.setattr(runtime_hint, "detect_runtime_mode", lambda *a, **kw: ("docker_running", "alsageist"))
    exc = ModuleNotFoundError("No module named 'core'", name="core")
    msg = runtime_hint.format_missing_env_message(
        exc,
        os.path.join(REPO_ROOT, "scripts", "say.py"),
        argv=["Happy Halloween!"],
        repo_root=REPO_ROOT,
    )
    assert "docker exec alsageist python3 scripts/say.py 'Happy Halloween!'" in msg


def test_format_message_docker_running_interactive_add_intent(monkeypatch):
    """Interactive add_intent.py includes -it in the docker exec hint."""
    monkeypatch.setattr(runtime_hint, "detect_runtime_mode", lambda *a, **kw: ("docker_running", "alsageist"))
    exc = ModuleNotFoundError("No module named 'core'", name="core")
    msg_interactive = runtime_hint.format_missing_env_message(
        exc,
        os.path.join(REPO_ROOT, "scripts", "add_intent.py"),
        argv=[],
        repo_root=REPO_ROOT,
    )
    msg_list = runtime_hint.format_missing_env_message(
        exc,
        os.path.join(REPO_ROOT, "scripts", "add_intent.py"),
        argv=["--list"],
        repo_root=REPO_ROOT,
    )
    assert "docker exec -it alsageist python3 scripts/add_intent.py" in msg_interactive
    assert "docker exec alsageist python3 scripts/add_intent.py --list" in msg_list


def test_format_message_docker_running_main(monkeypatch):
    """main.py points to daemon management rather than launching a second daemon via docker exec."""
    monkeypatch.setattr(runtime_hint, "detect_runtime_mode", lambda *a, **kw: ("docker_running", "alsageist"))
    exc = ModuleNotFoundError("No module named 'sounddevice'", name="sounddevice")
    msg = runtime_hint.format_missing_env_message(
        exc,
        os.path.join(REPO_ROOT, "main.py"),
        argv=[],
        repo_root=REPO_ROOT,
    )
    assert "already running in Docker" in msg
    assert "sudo systemctl status alsageist" in msg
    assert "docker exec" not in msg


def test_format_message_venv(monkeypatch):
    """Bare-metal venv hint suggests activating or running via ./venv/bin/python3."""
    monkeypatch.setattr(runtime_hint, "detect_runtime_mode", lambda *a, **kw: ("venv", "venv"))
    exc = ModuleNotFoundError("No module named 'core'", name="core")
    msg = runtime_hint.format_missing_env_message(
        exc,
        os.path.join(REPO_ROOT, "scripts", "alsageist_ctl.py"),
        argv=["volume", "40"],
        repo_root=REPO_ROOT,
    )
    assert "./venv/bin/python3 scripts/alsageist_ctl.py volume 40" in msg


@pytest.mark.parametrize(
    "script_rel,args",
    [
        ("main.py", []),
        ("scripts/alsageist_ctl.py", ["volume", "40"]),
        ("scripts/prewarm_cache.py", ["--dry-run"]),
        ("scripts/say.py", ["hello"]),
        ("scripts/add_intent.py", ["--list"]),
        ("scripts/summarize_personality.py", ["-p", "grimjaw"]),
    ],
)
def test_entry_scripts_emit_hint_instead_of_traceback_when_uninstalled(script_rel, args):
    """Running any entry script without installed packages exits 1 with guidance and no traceback."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, "-S", os.path.join(REPO_ROOT, script_rel), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    assert "Missing Python module" in result.stderr
