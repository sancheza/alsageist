"""Tests for switching personality by voice, with confirmation, and remembering it across restarts."""

import json
import os
from unittest.mock import MagicMock

import pytest

from core import config, personality_state, voice_commands, voice_config
from core.intent_builder import PersonalityProfile, find_personality_file, list_personalities
from services.agent import AlsaGeistAgent
from services.intent_service import PersonaIntentEngine
from tests.agent_helpers import make_bare_agent

KNOWN = {"grimjaw": "Grimjaw the Crypt Skeleton", "jinglebones": "Jinglebones the Christmas Skeleton"}


# ---- remembered personality ----

def test_state_round_trip_and_replacement(tmp_path):
    """A saved name is read back, and a later save replaces it."""
    path = str(tmp_path / "data" / "active_personality.json")
    assert personality_state.load(path) is None
    personality_state.save(path, "jinglebones")
    assert personality_state.load(path) == "jinglebones"
    personality_state.save(path, "grimjaw")
    assert personality_state.load(path) == "grimjaw"
    assert os.listdir(tmp_path / "data") == ["active_personality.json"]


def test_state_file_is_readable_by_the_host_user(tmp_path):
    """The saved name is not secret, so the file is world-readable (not the 0600 a temporary file starts with)."""
    path = tmp_path / "active_personality.json"
    personality_state.save(str(path), "jinglebones")
    assert oct(path.stat().st_mode & 0o777) == "0o644"


@pytest.mark.parametrize("content", ["", "not json", "[]", '{"personality": 5}', '{"personality": "../etc/passwd"}', '{}'])
def test_state_ignores_unusable_files(tmp_path, content):
    """A damaged or hostile state file is treated as no saved choice."""
    path = tmp_path / "active_personality.json"
    path.write_text(content)
    assert personality_state.load(str(path)) is None


def test_state_refuses_paths_and_odd_names(tmp_path):
    """Only plain personality names are stored."""
    for name in ("/tmp/x.json", "../x", "", "a b"):
        assert not personality_state.is_saveable(name)
        with pytest.raises(ValueError):
            personality_state.save(str(tmp_path / "s.json"), name)
    assert personality_state.is_saveable("jinglebones")


def test_state_file_is_inside_the_data_directory():
    """The file lives in data/, which the container keeps on a volume, and is ignored by git."""
    assert personality_state.default_state_path("/app") == "/app/data/active_personality.json"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, ".gitignore"), "r", encoding="utf-8") as handle:
        assert "data/active_personality.json" in handle.read().split()


# ---- installed personalities ----

def test_list_personalities_finds_both_built_ins():
    """Both bundled personalities are listed with their display names."""
    found = list_personalities()
    assert found["grimjaw"] == "Grimjaw the Crypt Skeleton"
    assert found["jinglebones"] == "Jinglebones the Christmas Skeleton"
    assert not any(name.endswith(".override") for name in found)


def test_list_personalities_priority_and_skips(tmp_path):
    """The first directory wins, override and broken files are skipped."""
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    second.mkdir()
    (first / "elf.json").write_text(json.dumps({"display_name": "First Elf"}))
    (second / "elf.json").write_text(json.dumps({"display_name": "Second Elf"}))
    (second / "elf.override.json").write_text(json.dumps({"display_name": "No"}))
    (second / "broken.json").write_text("{")
    (second / ".hidden.json").write_text(json.dumps({"display_name": "Hidden"}))
    (second / "plain.json").write_text(json.dumps({}))
    assert list_personalities([str(first), str(second), str(tmp_path / "missing")]) == {
        "elf": "First Elf",
        "plain": "plain",
    }


# ---- understanding the spoken request ----

@pytest.mark.parametrize("spoken", [
    "jinglebones", "jingle bones", "Jinglebones", "jinglebones the christmas skeleton", "jingle bone",
])
def test_spoken_names_resolve(spoken):
    """Names resolve despite spacing, case and a slightly misheard ending."""
    assert voice_commands.resolve_spoken_personality(spoken, KNOWN) == "jinglebones"


@pytest.mark.parametrize("spoken", ["grim jaw", "grimjaw", "Grimshaw"])
def test_misheard_grimjaw_resolves(spoken):
    """Common mishearings of Grimjaw still resolve."""
    assert voice_commands.resolve_spoken_personality(spoken, KNOWN) == "grimjaw"


@pytest.mark.parametrize("spoken", ["", "santa", "skeleton", "banana"])
def test_unknown_or_ambiguous_names_do_not_resolve(spoken):
    """Unknown names, and words that fit several personalities, resolve to nothing."""
    assert voice_commands.resolve_spoken_personality(spoken, KNOWN) is None


@pytest.mark.parametrize("text", [
    "switch to jinglebones", "Switch to Jingle Bones.", "change personality to jinglebones",
    "become jinglebones", "hey please switch to the jinglebones personality", "go back to grimjaw",
])
def test_switch_phrases_are_requests(text):
    """Different ways of asking are recognized as a personality request."""
    request = voice_commands.match_personality_request(text, KNOWN)
    assert request is not None and request.personality in KNOWN and request.authorized


@pytest.mark.parametrize("text", [
    "switch to offline mode", "change the subject", "be quiet", "become friends", "go back to bed",
    "what is your name", "", "switch to online mode",
])
def test_other_speech_is_not_a_personality_request(text):
    """Mode commands and everyday speech are left alone."""
    assert voice_commands.match_personality_request(text, KNOWN) is None


def test_unknown_name_with_personality_word_is_reported():
    """'Personality' in the phrase makes an unknown name an answerable request."""
    request = voice_commands.match_personality_request("change personality to bob", KNOWN)
    assert request is not None and request.personality is None and request.spoken == "bob"


def test_password_is_required_when_configured():
    """With a password configured, the request is unauthorized unless the password is spoken."""
    assert not voice_commands.match_personality_request("switch to jinglebones", KNOWN, password="alsageist").authorized
    assert voice_commands.match_personality_request("alsageist switch to jinglebones", KNOWN, password="alsageist").authorized
    assert voice_commands.match_personality_request("password is alsageist switch to jinglebones", KNOWN, password="alsageist").authorized
    assert voice_commands.match_personality_request("switch to jinglebones", KNOWN, password="none").authorized


@pytest.mark.parametrize("text,expected", [
    ("yes", True), ("Yes please", True), ("yeah", True), ("sure", True), ("go ahead", True), ("okay", True),
    ("no", False), ("nope", False), ("cancel", False), ("never mind", False), ("no don't", False),
    ("yes no", False), ("banana", None), ("", None),
])
def test_confirmation_answers(text, expected):
    """Spoken answers are read as yes, no, or neither."""
    assert voice_commands.confirmation_answer(text) is expected


# ---- the conversation with the agent ----

@pytest.fixture
def agent():
    """An agent running as Grimjaw, with speech and the switch itself replaced by mocks."""
    grimjaw = PersonalityProfile.load_from_file(find_personality_file("grimjaw"))
    built = make_bare_agent(profile=grimjaw, dialogue_engine=PersonaIntentEngine(grimjaw))
    built.voice_command_password = "alsageist"
    built._pending_personality = None
    built.speak = MagicMock(return_value=True)
    jinglebones = PersonalityProfile.load_from_file(find_personality_file("jinglebones"))
    built.switch_personality = MagicMock(return_value=jinglebones)
    built.basic_info = MagicMock()
    built.basic_info.match_intent.return_value = None
    built.basic_info.respond.return_value = None
    return built


def ask(agent, text):
    return agent._resolve_dialogue_response(text)


def test_full_conversation_with_password_and_confirmation(agent):
    """Request, password, yes: the switch happens once, announced first, ending with the new greeting."""
    reply, intent = ask(agent, "switch to jinglebones")
    assert intent == voice_commands.COMMAND_ACCESS_DENIED and "password" in reply.lower()
    agent.switch_personality.assert_not_called()

    reply, intent = ask(agent, "alsageist")
    assert intent == "system_personality_confirm"
    assert reply == "Switch to Jinglebones the Christmas Skeleton? Say yes to confirm."
    agent.switch_personality.assert_not_called()

    reply, intent = ask(agent, "yes")
    assert intent == "system_personality_switch"
    assert reply.startswith("Ho ho hello! I'm Jinglebones")
    agent.switch_personality.assert_called_once_with("jinglebones")
    assert "Switching to Jinglebones the Christmas Skeleton" in agent.speak.call_args[0][0]
    assert agent._pending_personality is None


def test_password_in_the_request_goes_straight_to_confirmation(agent):
    """Saying the password with the request skips the password question."""
    _, intent = ask(agent, "alsageist switch to jinglebones")
    assert intent == "system_personality_confirm"
    _, intent = ask(agent, "yes")
    assert intent == "system_personality_switch"


def test_no_password_configured_asks_only_for_confirmation(agent):
    """Without a verbal password the visitor is asked only to confirm."""
    agent.voice_command_password = "none"
    _, intent = ask(agent, "switch to jinglebones")
    assert intent == "system_personality_confirm"


def test_saying_no_cancels(agent):
    """A refusal keeps the current personality and says so."""
    ask(agent, "alsageist switch to jinglebones")
    reply, intent = ask(agent, "no")
    assert intent == "system_personality_cancelled" and reply == "Okay, staying as Grimjaw the Crypt Skeleton."
    agent.switch_personality.assert_not_called()
    assert agent._pending_personality is None


def test_wrong_password_drops_the_request(agent):
    """A wrong password does not advance, and the speech is handled as normal dialogue."""
    ask(agent, "switch to jinglebones")
    _, intent = ask(agent, "banana")
    assert intent != "system_personality_confirm"
    assert agent._pending_personality is None
    _, intent = ask(agent, "yes")
    assert intent != "system_personality_switch"
    agent.switch_personality.assert_not_called()


def test_unrelated_speech_after_the_question_cancels_quietly(agent):
    """Anything that is not yes or no abandons the request and is answered normally."""
    ask(agent, "alsageist switch to jinglebones")
    _, intent = ask(agent, "tell me a joke")
    assert intent == "jokes_and_humor"
    _, intent = ask(agent, "yes")
    assert intent != "system_personality_switch"
    agent.switch_personality.assert_not_called()


def test_answer_after_the_window_is_ignored(agent, monkeypatch):
    """A yes that arrives too late does nothing."""
    ask(agent, "alsageist switch to jinglebones")
    name = agent._pending_personality[1]
    agent._pending_personality = ("confirm", name, agent._pending_personality[2] - 60)
    _, intent = ask(agent, "yes")
    assert intent != "system_personality_switch"
    agent.switch_personality.assert_not_called()


def test_unknown_personality_is_reported(agent):
    """An unknown name gets a spoken answer, with no confirmation."""
    reply, intent = ask(agent, "change personality to bob")
    assert intent == "system_personality_unknown" and agent._pending_personality is None


def test_already_active_personality_is_reported(agent):
    """Asking for the personality already running changes nothing."""
    reply, intent = ask(agent, "switch to grimjaw")
    assert intent == "system_personality_already" and reply == "I am already Grimjaw the Crypt Skeleton."
    assert agent._pending_personality is None


def test_failed_switch_keeps_running(agent):
    """A switch that fails (for example the voice is not installed) is reported and nothing else changes."""
    agent.switch_personality.side_effect = FileNotFoundError("Piper model not found")
    ask(agent, "alsageist switch to jinglebones")
    reply, intent = ask(agent, "yes")
    assert intent == "system_personality_failed"
    assert reply == "I could not switch to Jinglebones the Christmas Skeleton."


def test_mode_commands_still_work(agent):
    """Mode switching is not mistaken for a personality switch."""
    agent.set_online = MagicMock()
    _, intent = ask(agent, "alsageist switch to offline mode")
    assert intent == voice_commands.COMMAND_MODE_OFFLINE
    assert agent._pending_personality is None


# ---- remembering the choice ----

def test_successful_switch_is_remembered(tmp_path):
    """After a switch the name is written; a switch by file path is not."""
    built = make_bare_agent()
    built._personality_state_file = str(tmp_path / "active_personality.json")
    built._remember_personality("jinglebones")
    assert personality_state.load(built._personality_state_file) == "jinglebones"
    built._remember_personality("/tmp/custom.json")
    assert personality_state.load(built._personality_state_file) == "jinglebones"


def test_unwritable_state_is_reported_not_raised(tmp_path, capsys):
    """A failure to save is a warning, not a failed switch."""
    built = make_bare_agent()
    blocker = tmp_path / "file"
    blocker.write_text("x")
    built._personality_state_file = str(blocker / "active_personality.json")
    built._remember_personality("jinglebones")
    assert "could not remember" in capsys.readouterr().out


def test_bare_agent_without_state_file_does_not_write(tmp_path):
    """An agent without a state file (as in other tests) never writes one."""
    make_bare_agent()._remember_personality("jinglebones")


def _startup(tmp_path, monkeypatch, *, saved, cli=False, voice_installed=True, requested="grimjaw"):
    built = AlsaGeistAgent.__new__(AlsaGeistAgent)
    built._personality_state_file = str(tmp_path / "active_personality.json")
    if saved:
        personality_state.save(built._personality_state_file, saved)
    model = tmp_path / "voice.onnx"
    if voice_installed:
        model.write_text("model")
    monkeypatch.setattr(voice_config, "resolve_agent_voice_config", lambda **kw: (str(model), 1.15, 0.85))
    args = MagicMock(personality=requested, personality_from_cli=cli, model_path=None)
    return built._startup_personality(args)


def test_startup_uses_the_remembered_personality(tmp_path, monkeypatch):
    """After a restart the remembered personality replaces the $PERSONALITY default."""
    assert _startup(tmp_path, monkeypatch, saved="jinglebones") == "jinglebones"


def test_startup_without_a_saved_choice_uses_the_default(tmp_path, monkeypatch):
    """With nothing remembered the configured personality is used."""
    assert _startup(tmp_path, monkeypatch, saved=None) == "grimjaw"


def test_startup_prefers_an_explicit_command_line_choice(tmp_path, monkeypatch):
    """--personality on the command line is never overridden."""
    assert _startup(tmp_path, monkeypatch, saved="jinglebones", cli=True) == "grimjaw"


def test_startup_ignores_a_remembered_personality_without_its_voice(tmp_path, monkeypatch, capsys):
    """A remembered personality whose voice is gone cannot stop the display from starting."""
    assert _startup(tmp_path, monkeypatch, saved="jinglebones", voice_installed=False) == "grimjaw"
    assert "not usable" in capsys.readouterr().out


def test_startup_ignores_a_remembered_personality_that_no_longer_exists(tmp_path, monkeypatch):
    """A remembered personality with no profile file is ignored."""
    assert _startup(tmp_path, monkeypatch, saved="deleted-persona") == "grimjaw"


def test_config_records_whether_personality_was_given():
    """The parsed arguments say whether --personality was typed on the command line."""
    assert config.parse_args([]).personality_from_cli is False
    assert config.parse_args(["--personality", "jinglebones"]).personality_from_cli is True
    assert config.parse_args(["--personality=jinglebones"]).personality_from_cli is True
