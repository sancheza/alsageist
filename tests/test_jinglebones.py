"""Tests for the Jinglebones persona and the multi-speaker voice support it relies on."""

import json
import os
import re
import subprocess
import sys
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from core import voice_config
from core.intent_builder import PROMPT_RULES, PersonalityProfile, load_personality
from scripts import download_model
from services.intent_service import PersonaIntentEngine
from services.tts_service import PiperTTSService
from tests.agent_helpers import make_bare_agent

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "jinglebones_test_utterances.json")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def profile() -> PersonalityProfile:
    """Load the Jinglebones profile once."""
    return load_personality("jinglebones", apply_overrides=False)


# ---- Profile content ----

def test_profile_identity_and_voice(profile):
    """The profile names the persona and selects speaker 104 of the multi-speaker vctk voice."""
    assert profile.personality == "jinglebones"
    assert profile.display_name == "Jinglebones the Christmas Skeleton"
    assert profile.voice == "en_GB-vctk-medium"
    assert profile.voice_settings == {"tempo": 1.15, "noise": 0.85, "speaker": 104}
    assert voice_config.resolve_speaker_id(profile) == 104


def test_profile_speaker_is_vctk_p256():
    """Speaker 104 is p256 in the vctk voice's own speaker table (when the voice config is installed)."""
    config_path = os.path.join(REPO_ROOT, "models", "piper", "en_GB-vctk-medium.onnx.json")
    if not os.path.exists(config_path):
        pytest.skip("vctk voice config not downloaded.")
    with open(config_path, "r", encoding="utf-8") as handle:
        speaker_map = json.load(handle)["speaker_id_map"]
    assert speaker_map["p256"] == 104


def test_every_intent_has_patterns_and_responses(profile):
    """Every intent matches something; only random_content draws its reply from the other intents."""
    for intent in profile.intents:
        assert intent.patterns, intent.name
        for pattern in intent.patterns:
            re.compile(pattern)
        if intent.name == "random_content":
            assert intent.responses == []
        else:
            assert intent.responses, intent.name


def test_intent_names_are_unique(profile):
    """No two intents share a name, so each can be overridden individually."""
    names = [intent.name for intent in profile.intents]
    assert len(names) == len(set(names))


def test_no_intent_name_starts_with_costume(profile):
    """The engine leaves intents named costume* out of the random-content pool."""
    assert not [i.name for i in profile.intents if i.name.startswith("costume")]


def test_priority_intents_exist(profile):
    """Every priority intent names a real intent."""
    names = {intent.name for intent in profile.intents}
    assert set(profile.priority_intents) <= names


def test_spoken_text_is_plain(profile):
    """Spoken text has no emoji, markdown, stage directions, digits or links."""
    spoken = []
    for intent in profile.intents:
        spoken.extend(intent.responses)
    for lines in (profile.costume_prompts, profile.fallbacks, profile.escalation_lines, profile.low_power_lines):
        spoken.extend(lines)
    spoken.extend(profile.time_responses.values())
    spoken.extend(profile.weather_responses.values())
    spoken.append(profile.startup_greeting)
    for text in spoken:
        assert text.strip() == text and text
        assert not re.search(r"[^\x00-\x7f]|\*|\[|\]|https?:|\d", text.replace("{", "").replace("}", "")), text


def test_announcements_cover_the_keys_grimjaw_defines(profile):
    """Jinglebones announces everything Grimjaw does, with the same placeholders."""
    grimjaw = load_personality("grimjaw", apply_overrides=False)
    assert set(profile.system_announcements) == set(grimjaw.system_announcements)
    for key, text in grimjaw.system_announcements.items():
        assert set(re.findall(r"\{\w+\}", text)) == set(re.findall(r"\{\w+\}", profile.system_announcements[key])), key
    assert set(profile.time_responses) == set(grimjaw.time_responses)
    assert set(profile.weather_responses) == set(grimjaw.weather_responses)
    assert "{time}" in profile.time_responses["standard"] and "{time}" in profile.time_responses["bedtime"]


def test_live_data_intents_keep_the_names_the_info_service_reads(profile):
    """The time and weather intents keep the names BasicInfoService answers."""
    names = {intent.name for intent in profile.intents}
    assert {"time_and_clock", "weather_and_temperature", "goodbye", "random_content"} <= names


def test_utterances_route_to_expected_intents():
    """Every fixture utterance reaches its expected intent."""
    with open(FIXTURE_PATH, "r", encoding="utf-8") as handle:
        utterances = json.load(handle)["utterances"]
    engine = PersonaIntentEngine("jinglebones")
    wrong = []
    for item in utterances:
        engine.reset_conversation()
        _, intent = engine.classify_and_respond(item["text"])
        if intent != item["intent"]:
            wrong.append((item["text"], item["intent"], intent))
    assert not wrong, wrong


def test_every_intent_is_reachable_from_the_fixture():
    """Each intent has at least one fixture utterance, so none is shadowed by an earlier one."""
    with open(FIXTURE_PATH, "r", encoding="utf-8") as handle:
        covered = {item["intent"] for item in json.load(handle)["utterances"]}
    names = {intent.name for intent in load_personality("jinglebones", apply_overrides=False).intents}
    assert names <= covered, sorted(names - covered)


def test_random_content_draws_from_jinglebones_lines():
    """The random pool holds Jinglebones replies and none of Grimjaw's crypt vocabulary."""
    engine = PersonaIntentEngine("jinglebones")
    reply, intent = engine.classify_and_respond("say something")
    assert intent == "random_content" and reply
    assert len(engine._random_content_pool) > 100
    pool_text = " ".join(engine._random_content_pool).lower()
    for word in ("crypt", "mortal", "ghoul", "flesh-bag", "candy bowl"):
        assert word not in pool_text, word


# ---- LLM prompt rules ----

def test_prompt_rules_replace_the_shared_rules(profile):
    """Jinglebones uses its own spoken-dialogue rules; Grimjaw keeps the shared ones."""
    prompt = profile.build_system_prompt()
    assert prompt.startswith("You are Jinglebones the Christmas Skeleton.")
    assert "Halloween porch guardian" not in prompt
    assert "jolly" in prompt.lower()
    grimjaw = load_personality("grimjaw", apply_overrides=False)
    assert grimjaw.prompt_rules is None
    assert grimjaw.build_system_prompt().endswith(PROMPT_RULES)


def test_prompt_rules_survive_serialization_and_overrides(profile):
    """prompt_rules round-trips through to_dict and can be changed by an override."""
    assert PersonalityProfile.from_dict(profile.to_dict()).prompt_rules == profile.prompt_rules
    changed = profile.apply_override({"prompt_rules": "Rules: be brief."})
    assert changed.build_system_prompt().endswith("Rules: be brief.")
    assert "prompt_rules" not in PersonalityProfile("x", "X", "d").to_dict()


# ---- Speaker selection ----

def test_resolve_speaker_id_defaults_and_validation():
    """No speaker setting means a single-speaker voice; bad values are rejected."""
    assert voice_config.resolve_speaker_id(None) is None
    assert voice_config.resolve_speaker_id(PersonalityProfile("x", "X", "d")) is None
    assert voice_config.resolve_speaker_id(PersonalityProfile("x", "X", "d", voice_settings={"speaker": 0})) == 0
    assert voice_config.resolve_speaker_id(PersonalityProfile("x", "X", "d", voice_settings={"speaker": 7.0})) == 7
    for bad in (-1, 2.5, True):
        with pytest.raises(ValueError):
            voice_config.resolve_speaker_id(PersonalityProfile("x", "X", "d", voice_settings={"speaker": bad}))


def test_grimjaw_has_no_speaker():
    """Grimjaw stays on the single-speaker path."""
    grimjaw = load_personality("grimjaw", apply_overrides=False)
    assert voice_config.resolve_speaker_id(grimjaw) is None
    assert "speaker" not in grimjaw.voice_settings


@pytest.fixture
def fake_piper(monkeypatch):
    """Install a fake piper module and return it."""
    module = types.ModuleType("piper")
    module.PiperVoice = MagicMock()
    chunk = MagicMock()
    chunk.audio_float_array = np.full(100, 0.1, dtype=np.float32)
    module.PiperVoice.load.return_value.synthesize.return_value = [chunk]
    module.SynthesisConfig = MagicMock()
    monkeypatch.setitem(sys.modules, "piper", module)
    return module


def _model(tmp_path) -> str:
    path = tmp_path / "voice.onnx"
    path.write_text("model")
    return str(path)


def test_speaker_is_passed_to_piper_synthesis_config(fake_piper, tmp_path):
    """A speaker number reaches Piper's SynthesisConfig."""
    PiperTTSService(model_path=_model(tmp_path), cache_dir=str(tmp_path / "c"), speaker_id=104)
    fake_piper.SynthesisConfig.assert_called_once_with(length_scale=1.15, noise_scale=0.85, speaker_id=104)


def test_single_speaker_voice_sends_no_speaker(fake_piper, tmp_path):
    """Without a speaker number, SynthesisConfig is built exactly as before."""
    PiperTTSService(model_path=_model(tmp_path), cache_dir=str(tmp_path / "c"))
    fake_piper.SynthesisConfig.assert_called_once_with(length_scale=1.15, noise_scale=0.85)


def test_command_fallback_passes_speaker(tmp_path):
    """The piper command fallback selects the same speaker."""
    tts = PiperTTSService(model_path=_model(tmp_path), cache_dir=str(tmp_path / "c"), speaker_id=104, lazy_load=True)
    tts._voice_loaded = True
    tts._voice = None
    process = MagicMock(returncode=0)
    process.communicate.return_value = ((np.ones(100, dtype=np.int16) * 1000).tobytes(), b"")
    with patch("services.tts_service.subprocess.Popen", return_value=process) as popen:
        tts._synthesize_chunk("hello")
    command = popen.call_args[0][0]
    assert command[command.index("--speaker") + 1] == "104"

    plain = PiperTTSService(model_path=_model(tmp_path), cache_dir=str(tmp_path / "c2"), lazy_load=True)
    plain._voice_loaded = True
    plain._voice = None
    with patch("services.tts_service.subprocess.Popen", return_value=process) as popen:
        plain._synthesize_chunk("hello")
    assert "--speaker" not in popen.call_args[0][0]


def test_cache_key_separates_speakers_and_keeps_single_speaker_keys(tmp_path):
    """Two speakers never share cached audio, and single-speaker keys are the same as before."""
    model = _model(tmp_path)
    kwargs = dict(model_path=model, cache_dir=str(tmp_path / "c"), lazy_load=True)
    plain = PiperTTSService(**kwargs)._get_cache_path("hello")
    speaker_a = PiperTTSService(speaker_id=104, **kwargs)._get_cache_path("hello")
    speaker_b = PiperTTSService(speaker_id=3, **kwargs)._get_cache_path("hello")
    assert len({plain, speaker_a, speaker_b}) == 3
    assert PiperTTSService(speaker_id=None, **kwargs)._get_cache_path("hello") == plain


def test_agent_builds_new_voice_when_only_the_speaker_differs(profile, tmp_path):
    """Switching to a persona on the same voice model but another speaker loads a new voice."""
    agent = make_bare_agent(profile=profile)
    model_path, tempo, noise = agent._tts_settings(profile)
    agent.tts = MagicMock(model_path=model_path, length_scale=tempo, noise_scale=noise, speaker_id=3)
    new_tts = MagicMock()
    agent._build_tts = MagicMock(return_value=new_tts)
    assert agent._reuse_or_build_tts(profile) is new_tts

    agent.tts = MagicMock(model_path=model_path, length_scale=tempo, noise_scale=noise, speaker_id=104)
    agent._build_tts = MagicMock()
    assert agent._reuse_or_build_tts(profile) is agent.tts
    agent._build_tts.assert_not_called()


def test_agent_build_tts_uses_the_profile_speaker(profile):
    """The agent constructs the voice with the persona's speaker number."""
    agent = make_bare_agent(profile=profile)
    with patch("services.agent.PiperTTSService") as service:
        agent._build_tts(profile)
    assert service.call_args.kwargs["speaker_id"] == 104


# ---- Voice download and container start ----

def test_download_model_knows_the_vctk_voice():
    """The vctk voice is a pinned download with both digests."""
    config = download_model.VOICE_URLS["vctk"]
    assert config["target_onnx"] == "piper/en_GB-vctk-medium.onnx"
    assert config["target_json"] == "piper/en_GB-vctk-medium.onnx.json"
    assert re.fullmatch(r"[0-9a-f]{64}", config["sha256_onnx"])
    assert re.fullmatch(r"[0-9a-f]{64}", config["sha256_json"])


def test_download_model_dry_run_vctk():
    """--voice vctk --dry-run lists the vctk files."""
    script = os.path.join(REPO_ROOT, "scripts", "download_model.py")
    result = subprocess.run([script, "--voice", "vctk", "--dry-run"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "en_GB-vctk-medium.onnx" in result.stdout
    assert "en_GB-vctk-medium.onnx.json" in result.stdout


def test_entrypoint_downloads_vctk_only_for_jinglebones():
    """The entrypoint fetches the vctk voice only when PERSONALITY=jinglebones."""
    path = os.path.join(REPO_ROOT, "docker", "entrypoint.sh")
    assert subprocess.run(["bash", "-n", path]).returncode == 0
    with open(path, "r", encoding="utf-8") as handle:
        script = handle.read()
    block = script[script.index('"${PERSONALITY:-}" == "jinglebones"'):]
    block = block[: block.index("\nfi\n") + 4]
    assert "download_model.py --voice vctk" in block
    assert script.count("--voice vctk") == 1


def test_wake_prefix_accepts_jinglebones():
    """Voice commands still parse when addressed to Jinglebones by name."""
    from core import voice_commands

    assert voice_commands._PREFIX_PATTERN.sub("", "hey jinglebones please mute") == "mute"
    assert voice_commands._PREFIX_PATTERN.sub("", "hey grimjaw please mute") == "mute"
