"""Simple and advanced push-button modes."""

from unittest.mock import MagicMock

import pytest

from core import button_mode, config, voice_commands
from core.control_server import ControlServer
from core.led_controller import ConsoleLEDController, LEDState
from tests.agent_helpers import make_args, make_bare_agent


def test_default_is_simple(monkeypatch):
    monkeypatch.delenv("BUTTON_MODE", raising=False)
    assert config.parse_args([]).button_mode == "simple"


def test_configuration_selects_advanced_and_rejects_unknown(monkeypatch):
    monkeypatch.setenv("BUTTON_MODE", "Advanced")
    assert config.parse_args([]).button_mode == "advanced"
    monkeypatch.setenv("BUTTON_MODE", "fancy")
    assert config.parse_args([]).button_mode == "simple"


def test_saved_choice_lasts_until_the_configuration_changes(tmp_path):
    path = str(tmp_path / "button_mode.json")
    button_mode.save(path, "advanced", "simple")
    assert button_mode.resolve(path, "simple") == "advanced"
    assert button_mode.resolve(path, "advanced") == "advanced"
    assert button_mode.resolve(path, "simple") == "simple"  # outdated choice was deleted


def test_simple_press_toggles_mute_and_led():
    agent = make_bare_agent()
    agent.speak = MagicMock()
    agent._on_button_toggle_mute()
    assert agent.user_muted and agent.audio.is_muted
    assert agent.led.current_state == LEDState.OFF
    assert agent.speak.call_args[0][0] == "Microphone muted."
    agent._on_button_toggle_mute()
    assert not agent.user_muted and not agent.audio.is_muted
    assert agent.led.current_state == LEDState.IDLE
    assert agent.speak.call_args[0][0] == "Microphone unmuted."


def test_simple_press_wakes_a_sleeping_display():
    agent = make_bare_agent()
    agent.speak = MagicMock()
    agent.disable()
    agent._on_button_toggle_mute()
    assert not agent.is_disabled and not agent.user_muted


@pytest.mark.parametrize("mode, holds", [("simple", False), ("advanced", True)])
def test_switching_mode_rewires_the_button(mode, holds):
    agent = make_bare_agent()
    agent.led = ConsoleLEDController(verbose=False)
    agent.set_button_mode(mode)
    assert (agent.led.button_hold_callback is not None) is holds
    assert (agent.led.button_long_hold_callback is not None) is holds


@pytest.mark.parametrize(
    "phrase, command",
    [
        ("simple button mode", voice_commands.COMMAND_BUTTON_SIMPLE),
        ("switch to advanced mode", voice_commands.COMMAND_BUTTON_ADVANCED),
        ("switch to simple mode", voice_commands.COMMAND_BUTTON_SIMPLE),
        ("change to simple mode", voice_commands.COMMAND_BUTTON_SIMPLE),
        ("change to advanced mode", voice_commands.COMMAND_BUTTON_ADVANCED),
        ("change mode to simple", voice_commands.COMMAND_BUTTON_SIMPLE),
        ("switch button mode to advanced", voice_commands.COMMAND_BUTTON_ADVANCED),
        ("please change to simple mode", voice_commands.COMMAND_BUTTON_SIMPLE),
        ("set button mode to simple", voice_commands.COMMAND_BUTTON_SIMPLE),
        ("switch the button to advanced", voice_commands.COMMAND_BUTTON_ADVANCED),
        ("what button mode are you in", voice_commands.COMMAND_BUTTON_QUERY),
    ],
)
def test_voice_phrases(phrase, command):
    assert voice_commands.match_voice_command(phrase) == command


def test_voice_switch_requires_the_password():
    agent = make_bare_agent(voice_command_password="alsageist")
    _, intent = agent._resolve_dialogue_response("advanced button mode")
    assert intent == voice_commands.COMMAND_ACCESS_DENIED
    assert agent.button_mode == "simple"
    reply, _ = agent._resolve_dialogue_response("alsageist")
    assert agent.button_mode == "advanced" and reply == "Advanced button mode."


def test_control_command_queries_and_switches():
    agent = make_bare_agent()
    server = ControlServer(agent=agent, socket_path="/nonexistent")
    assert server.dispatch_command("button-mode")["button_mode"] == "simple"
    assert server.dispatch_command("button-mode", "advanced")["button_mode"] == "advanced"
    assert server.dispatch_command("button-mode", "fancy")["status"] == "error"
    assert server.dispatch_command("status")["button_mode"] == "advanced"


@pytest.mark.parametrize("mode, spoken", [("simple", "Simple button mode."), ("advanced", "Advanced button mode.")])
def test_startup_announcement_states_the_button_mode(mode, spoken):
    agent = make_bare_agent(_button_mode=mode)
    assert spoken in agent._build_startup_announcement()


def test_simple_press_leaves_music_playing():
    agent = make_bare_agent()
    agent.speak = MagicMock()
    agent.stop_song = MagicMock()
    agent.audio.stop_playback = MagicMock()
    agent._song_active = True
    agent._song_listener = MagicMock()

    agent._on_button_toggle_mute()
    assert agent.user_muted and agent.audio.is_muted
    assert agent.led.current_state == LEDState.OFF
    agent._on_button_toggle_mute()
    assert not agent.user_muted and not agent.audio.is_muted
    assert agent.led.current_state == LEDState.SPEAKING

    agent.stop_song.assert_not_called()
    agent.audio.stop_playback.assert_not_called()
    agent.speak.assert_not_called()


def test_unmuting_during_speech_keeps_capture_closed():
    agent = make_bare_agent()
    agent.set_mic_muted(True)
    agent._speaker_busy = lambda: True
    agent.set_mic_muted(False)
    assert not agent.user_muted and agent.audio.is_muted
