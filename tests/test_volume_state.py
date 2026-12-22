"""Tests for persisting playback volume across restarts and reboots."""

import os
from unittest.mock import MagicMock

import pytest

from core import config, volume_state
from services.agent import AlsaGeistAgent
from tests.agent_helpers import make_bare_agent


def test_volume_state_round_trip_and_replacement(tmp_path):
    """A saved volume is read back, and a later save replaces it."""
    path = str(tmp_path / "data" / "volume.json")
    assert volume_state.load(path) is None
    volume_state.save(path, 0.35)
    assert volume_state.load(path) == 0.35
    volume_state.save(path, 0.0)
    assert volume_state.load(path) == 0.0
    assert os.listdir(tmp_path / "data") == ["volume.json"]


def test_volume_state_file_is_readable_by_host_user(tmp_path):
    """The saved volume is world-readable (0644), matching active_personality.json."""
    path = tmp_path / "volume.json"
    volume_state.save(str(path), 0.7)
    assert oct(path.stat().st_mode & 0o777) == "0o644"


@pytest.mark.parametrize(
    "content",
    [
        "",
        "not json",
        "[]",
        "{}",
        '{"volume": "loud"}',
        '{"volume": true}',
        '{"volume": -0.1}',
        '{"volume": 1.2}',
        '{"volume": null}',
    ],
)
def test_volume_state_ignores_invalid_files(tmp_path, content):
    """Corrupt, non-numeric, boolean, or out-of-range files return None."""
    path = tmp_path / "volume.json"
    path.write_text(content, encoding="utf-8")
    assert volume_state.load(str(path)) is None


@pytest.mark.parametrize("bad_value", [-0.1, 1.1, float("nan"), float("inf"), True, "0.5"])
def test_volume_state_rejects_invalid_saves(tmp_path, bad_value):
    """Invalid values raise ValueError rather than writing a broken file."""
    path = str(tmp_path / "volume.json")
    with pytest.raises(ValueError):
        volume_state.save(path, bad_value)


def test_volume_state_lives_in_data_and_is_gitignored():
    """The file lives in data/, which Docker persists, and is ignored by git."""
    assert volume_state.default_state_path("/app") == "/app/data/volume.json"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, ".gitignore"), "r", encoding="utf-8") as handle:
        assert "data/volume.json" in handle.read().split()


def test_set_volume_persists_when_state_file_configured(tmp_path):
    """set_volume writes the applied level unless persist=False."""
    agent = make_bare_agent()
    agent._volume_state_file = str(tmp_path / "volume.json")

    assert agent.set_volume(0.25) == 0.25
    assert volume_state.load(agent._volume_state_file) == 0.25

    assert agent.set_volume(0.5, persist=False) == 0.5
    assert volume_state.load(agent._volume_state_file) == 0.25


def test_unwritable_volume_state_is_warned_not_raised(tmp_path, capsys):
    """A failure to persist volume warns without breaking set_volume."""
    agent = make_bare_agent()
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    agent._volume_state_file = str(blocker / "volume.json")

    assert agent.set_volume(0.4) == 0.4
    assert "could not remember volume" in capsys.readouterr().out


def test_startup_volume_precedence(tmp_path):
    """Startup prefers --volume CLI flag > saved data/volume.json > $VOLUME/default."""
    agent = AlsaGeistAgent.__new__(AlsaGeistAgent)
    state_file = str(tmp_path / "volume.json")
    agent._volume_state_file = state_file

    # 1. No saved state -> uses configured/env default
    assert agent._startup_volume(MagicMock(volume=0.5, volume_from_cli=False)) == 0.5

    # 2. Saved state overrides env/default
    volume_state.save(state_file, 0.2)
    assert agent._startup_volume(MagicMock(volume=0.5, volume_from_cli=False)) == 0.2

    # 3. Explicit --volume on CLI overrides saved state
    assert agent._startup_volume(MagicMock(volume=0.8, volume_from_cli=True)) == 0.8


def test_config_records_whether_volume_was_given():
    """Parsed arguments record whether --volume was passed on the command line."""
    assert config.parse_args([]).volume_from_cli is False
    assert config.parse_args(["--volume", "0.3"]).volume_from_cli is True
    assert config.parse_args(["--volume=0.3"]).volume_from_cli is True
