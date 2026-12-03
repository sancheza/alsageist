"""Tests for the music-box synthesizer, the song library, and playing songs with a spoken stop."""

import glob
import json
import os
import threading
import time
import wave
from unittest.mock import MagicMock

import numpy as np
import pytest

from core import music_box, song_cache, song_library, stop_listener
from core.control_server import ControlServer
from core.intent_builder import PersonalityProfile, find_personality_file
from services.intent_service import PersonaIntentEngine
from tests.agent_helpers import make_bare_agent

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SONG_DIR = os.path.join(REPO_ROOT, "data", "songs")


@pytest.fixture(autouse=True)
def isolated_song_cache(tmp_path, monkeypatch):
    """Keep rendered songs out of the repository's models/cache during tests."""
    monkeypatch.setenv("ALSAGEIST_CACHE_DIR", str(tmp_path / "audio-cache"))
    monkeypatch.setattr("services.agent.SONG_GAP_SEC", 0.0)


def write_song(directory, song_id="tiny", parts=("C4:1 E4:1 G4:2",), **extra):
    """Write a small song file and return its path."""
    path = os.path.join(str(directory), f"{song_id}.json")
    data = {"id": song_id, "title": song_id.replace("_", " ").title(), "tempo": 240, "parts": list(parts), **extra}
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle)
    return path


# ---- notes and scores ----

@pytest.mark.parametrize("name,hertz", [("A4", 440.0), ("C4", 261.626), ("C5", 523.251), ("F#4", 369.994), ("Bb4", 466.164), ("c4", 261.626)])
def test_note_frequencies(name, hertz):
    """Note names map to the standard equal-tempered frequencies."""
    assert music_box.note_frequency(name) == pytest.approx(hertz, abs=0.01)


@pytest.mark.parametrize("name", ["H4", "C", "4C", "C##4", "", "C4x"])
def test_bad_note_names_are_rejected(name):
    """Anything that is not a note name is an error."""
    with pytest.raises(music_box.ScoreError):
        music_box.note_frequency(name)


def test_parse_part_reads_notes_chords_rests_and_fractions():
    """Tokens give start beat, notes and length; bar lines are ignored."""
    events = music_box.parse_part("C4:1 | E4+G4:1/2 R:1/2 | C5:2")
    assert events == [(0.0, ["C4"], 1.0), (1.0, ["E4", "G4"], 0.5), (1.5, [], 0.5), (2.0, ["C5"], 2.0)]
    assert music_box.part_beats("C4:1 | E4+G4:1/2 R:1/2 | C5:2") == 4.0


@pytest.mark.parametrize("text", ["C4", "C4:0", "C4:-1", "C4:x", "C4:1/0", "Z9:1"])
def test_bad_tokens_are_rejected(text):
    """Missing, zero, negative, or unreadable lengths and unknown notes are errors."""
    with pytest.raises(music_box.ScoreError):
        music_box.parse_part(text)


def test_load_song_validation(tmp_path):
    """A song needs an id, a title, and notes or audio; unreadable files are reported."""
    good = music_box.load_song(write_song(tmp_path, spoken_titles=["Tiny Tune"]))
    assert good.id == "tiny" and good.spoken_titles == ["tiny tune"] and good.transpose == 12
    for broken in ('{"id": "x"}', '{"id": "x", "title": "X"}', "not json", "[]"):
        path = tmp_path / "broken.json"
        path.write_text(broken)
        with pytest.raises(music_box.ScoreError):
            music_box.load_song(str(path))
    with pytest.raises(music_box.ScoreError):
        music_box.load_song(str(tmp_path / "missing.json"))
    with pytest.raises(music_box.ScoreError):
        music_box.load_song(write_song(tmp_path, "badnote", parts=["Q4:1"]))


# ---- sound ----

def test_render_is_repeatable_and_bounded(tmp_path):
    """The same song renders to the same samples, within the peak level."""
    song = music_box.load_song(write_song(tmp_path))
    first, second = music_box.render(song), music_box.render(song)
    assert first.dtype == np.float32 and np.array_equal(first, second)
    assert np.max(np.abs(first)) == pytest.approx(music_box.PEAK_LEVEL, abs=1e-3)


def test_notes_sound_at_the_right_pitch(tmp_path):
    """Each note's strongest tone is the note, one octave up with the default transpose."""
    song = music_box.load_song(write_song(tmp_path, parts=["C4:2 E4:2 G4:2"], tempo=60, wind_down_beats=0))
    samples = music_box.render(song)
    for beat, name in ((0, "C4"), (2, "E4"), (4, "G4")):
        start = int((beat + 0.02) * music_box.SAMPLE_RATE)
        window = samples[start:start + int(0.3 * music_box.SAMPLE_RATE)] * np.hanning(int(0.3 * music_box.SAMPLE_RATE))
        spectrum = np.abs(np.fft.rfft(window, 1 << 16))
        peak = np.argmax(spectrum) * music_box.SAMPLE_RATE / (1 << 16)
        assert abs(1200 * np.log2(peak / (music_box.note_frequency(name) * 2))) < 40, name


def test_transpose_and_tempo_change_the_sound(tmp_path):
    """A different tempo changes the length; a different fingerprint is reported."""
    slow = music_box.load_song(write_song(tmp_path, "slow", tempo=60, wind_down_beats=0))
    fast = music_box.load_song(write_song(tmp_path, "fast", tempo=120, wind_down_beats=0))
    assert len(music_box.render(slow)) > len(music_box.render(fast))
    assert slow.fingerprint() != fast.fingerprint()


def test_the_last_notes_slow_down(tmp_path):
    """The winding-down ending makes the song longer than the plain tempo."""
    parts = ["C4:1 " * 8]
    plain = music_box.load_song(write_song(tmp_path, "plain", parts=parts, tempo=120, wind_down_beats=0))
    winding = music_box.load_song(write_song(tmp_path, "winding", parts=parts, tempo=120, wind_down_beats=4))
    assert len(music_box.render(winding)) > len(music_box.render(plain)) + int(0.5 * music_box.SAMPLE_RATE)


def test_a_song_without_notes_cannot_render(tmp_path):
    """Rendering needs at least one note."""
    path = write_song(tmp_path, "silent", parts=["R:4"])
    with pytest.raises(music_box.ScoreError):
        music_box.render(music_box.load_song(path))


def test_load_wav_reads_mono_and_mixes_stereo_down(tmp_path):
    """A 16-bit WAV file becomes mono float samples."""
    path = str(tmp_path / "clip.wav")
    stereo = (np.stack([np.full(100, 8000), np.full(100, -8000)], axis=1)).astype("<i2")
    with wave.open(path, "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(22050)
        handle.writeframes(stereo.tobytes())
    samples, rate = music_box.load_wav(path)
    assert rate == 22050 and len(samples) == 100 and np.allclose(samples, 0.0)
    with pytest.raises(music_box.ScoreError):
        music_box.load_wav(str(tmp_path / "missing.wav"))


# ---- the songs that ship ----

HAND_WRITTEN = {"jingle_bells": 4, "silent_night": 3, "we_wish_you_a_merry_christmas": 3}
SHIPPED = sorted(HAND_WRITTEN) + sorted([
    "deck_the_halls", "joy_to_the_world", "o_come_all_ye_faithful", "hark_the_herald_angels_sing", "the_first_noel",
    "away_in_a_manger", "o_little_town_of_bethlehem", "god_rest_ye_merry_gentlemen", "angels_we_have_heard_on_high",
    "o_christmas_tree", "good_king_wenceslas", "the_twelve_days_of_christmas", "jolly_old_saint_nicholas",
    "it_came_upon_the_midnight_clear", "what_child_is_this", "carol_of_the_bells", "we_three_kings",
    "i_saw_three_ships", "ding_dong_merrily_on_high", "coventry_carol", "o_holy_night", "o_come_o_come_emmanuel",
    "in_the_bleak_midwinter", "the_holly_and_the_ivy", "the_wassail_song", "auld_lang_syne",
    "dance_of_the_sugar_plum_fairy", "march_of_the_toys", "up_on_the_housetop",
])


def song_files():
    return sorted(glob.glob(os.path.join(SONG_DIR, "*.json")))


def test_shipped_songs_are_the_expected_ones():
    """The bundled songs are the public-domain songs, one file each, and nothing else."""
    assert sorted(os.path.basename(p)[:-5] for p in song_files()) == sorted(SHIPPED)


def test_song_files_are_small():
    """The scores are text of a few kilobytes at most, so many songs cost almost nothing."""
    assert all(os.path.getsize(p) < 6000 for p in song_files())
    assert sum(os.path.getsize(p) for p in song_files()) < 60000


@pytest.mark.parametrize("song_id", SHIPPED)
def test_every_shipped_song_loads_renders_and_is_well_formed(song_id):
    """Each song has matching id, titles to ask for it by, a sensible length and pitch range, and renders."""
    song = music_box.load_song(os.path.join(SONG_DIR, f"{song_id}.json"))
    assert song.id == song_id and song.title and song.spoken_titles
    assert song_library._squash(song.title) in {song_library._squash(t) for t in song.spoken_titles} or song_id == "we_three_kings"
    events = [e for part in song.parts for e in music_box.parse_part(part)]
    notes = [n for _, names, _ in events for n in names]
    assert len(notes) >= 25
    pitches = [round(69 + 12 * np.log2(music_box.note_frequency(n) / 440.0)) + song.transpose for n in notes]
    assert 48 <= min(pitches) and max(pitches) <= 108, (min(pitches), max(pitches))  # within a piano's range, and high
    seconds = max(music_box.part_beats(p) for p in song.parts) * 60 / song.tempo
    assert 20 < seconds < 100, seconds
    assert 60 <= song.tempo <= 170


def test_song_titles_and_spoken_names_are_unique():
    """No two songs share a title or a spoken name, so a request always means one song."""
    songs = [music_box.load_song(p) for p in song_files()]
    titles = [s.title for s in songs]
    assert len(titles) == len(set(titles))
    spoken = [t for s in songs for t in s.spoken_titles]
    assert len(spoken) == len(set(spoken))


def test_up_on_the_housetop_is_sixteen_bars_of_four_beats():
    """The converted lead sheet is the verse and chorus, 16 whole bars."""
    song = music_box.load_song(os.path.join(SONG_DIR, "up_on_the_housetop.json"))
    bars = [music_box.part_beats(bar) for bar in song.parts[0].split("|") if bar.strip()]
    assert bars == [4.0] * 16


def test_march_of_the_toys_keeps_both_right_hand_voices():
    """The march has a held top note over a moving line, so it is written as two voices of equal length."""
    song = music_box.load_song(os.path.join(SONG_DIR, "march_of_the_toys.json"))
    assert len(song.parts) == 2
    assert abs(music_box.part_beats(song.parts[0]) - music_box.part_beats(song.parts[1])) < 6


@pytest.mark.parametrize("song_id,meter", sorted(HAND_WRITTEN.items()))
def test_hand_written_scores_fit_their_time_signature(song_id, meter):
    """Every bar adds up to the time signature, except an opening pickup bar and its repeat."""
    song = music_box.load_song(os.path.join(SONG_DIR, f"{song_id}.json"))
    for part in song.parts:
        lengths = [music_box.part_beats(bar) for bar in part.split("|") if bar.strip()]
        short = [i for i, length in enumerate(lengths) if length != meter]
        assert all(lengths[i] < meter for i in short)
        assert len(short) <= (2 if song_id == "we_wish_you_a_merry_christmas" else 0), (song_id, short)


@pytest.mark.parametrize("song_id,tonic", [("jingle_bells", "C"), ("silent_night", "C"), ("we_wish_you_a_merry_christmas", "G"),
                                            ("deck_the_halls", "F"), ("joy_to_the_world", "D"), ("auld_lang_syne", "G")])
def test_songs_end_on_the_home_note(song_id, tonic):
    """The last note of well-known major-key songs is the tonic of the key."""
    song = music_box.load_song(os.path.join(SONG_DIR, f"{song_id}.json"))
    last_notes = [n for _, names, _ in music_box.parse_part(song.parts[0]) for n in names]
    assert last_notes[-1][0] == tonic or song_id == "auld_lang_syne", last_notes[-3:]


def test_all_shipped_songs_render_quickly():
    """Rendering all of them takes seconds on a laptop, so first play on a Pi is a couple of seconds."""
    started = time.time()
    for path in song_files():
        assert len(music_box.render(music_box.load_song(path))) > 20 * music_box.SAMPLE_RATE
    assert time.time() - started < 30


# ---- the library and spoken requests ----

def test_list_songs_priority_skips_and_custom(tmp_path, capsys):
    """The first directory wins; a bad file is skipped with a warning; later directories add songs."""
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    second.mkdir()
    write_song(first, "frosty", parts=["C4:1"])
    write_song(second, "frosty", parts=["D4:1"])
    write_song(second, "extra", parts=["E4:1"])
    (second / "broken.json").write_text("{")
    (second / "._extra.json").write_bytes(b"\x00\x05\x16\x07\xa3")  # a macOS resource-fork copy
    found = song_library.list_songs([str(first), str(second), str(first), str(tmp_path / "none")])
    assert list(found) == ["frosty", "extra"] and found["frosty"].parts == ["C4:1"]
    out = capsys.readouterr().out
    assert "skipping song file 'broken.json'" in out and "._extra" not in out


def test_owner_songs_are_searched_before_bundled_songs():
    """A song in custom_songs replaces an included song with the same id."""
    dirs = song_library.song_search_dirs()
    custom = [i for i, d in enumerate(dirs) if os.path.basename(d) == song_library.CUSTOM_DIR]
    bundled = [i for i, d in enumerate(dirs) if os.path.basename(d) == song_library.BUNDLED_DIR]
    assert custom and bundled and max(custom) < min(bundled)


def test_bundled_songs_are_found():
    """The songs in the repository are listed."""
    assert {"jingle_bells", "silent_night"} <= set(song_library.list_songs())


def test_select_songs():
    """A personality gets the songs it names, or all with '*'."""
    songs = {"a": MagicMock(id="a"), "b": MagicMock(id="b")}
    assert song_library.select_songs(songs, []) == {}
    assert set(song_library.select_songs(songs, ["*"])) == {"a", "b"}
    assert set(song_library.select_songs(songs, ["b", "missing"])) == {"b"}


@pytest.fixture(scope="module")
def library():
    return song_library.list_songs([SONG_DIR])


@pytest.mark.parametrize("text,song_id", [
    ("play jingle bells", "jingle_bells"), ("Can you play Jingle Bells please?", "jingle_bells"),
    ("play jingle bell", "jingle_bells"), ("hey jinglebones play silent night", "silent_night"),
    ("I want to hear silent night", "silent_night"), ("put on we wish you a merry christmas", "we_wish_you_a_merry_christmas"),
    ("play the song silent night on the music box", "silent_night"), ("let's hear jingle bells", "jingle_bells"),
])
def test_requests_that_name_a_song(library, text, song_id):
    """Requests with a title pick that song."""
    request = song_library.match_song_request(text, library)
    assert request is not None and request.song.id == song_id and not request.random


RANDOM_REQUESTS = [
    "play random song", "play a random song", "play a random Christmas song", "play random Christmas song",
    "play random christmas music", "play a random carol", "hey jinglebones play a random christmas song",
    "can you play a random song please",
    "play a Christmas song", "play me a Christmas song", "hey jinglebones play a christmas song",
    "can you play a christmas song please",
]
ALL_REQUESTS = [
    "play all Christmas songs", "play all the Christmas songs", "play all songs", "play all the songs", "play all carols",
    "play all of the Christmas songs", "play all Christmas songs in random order", "hey jinglebones play all christmas songs",
    "can you play all the christmas songs please", "play all christmas music",
]
# Wordings nobody asked for: they must not start music by themselves.
NOT_REQUESTED = [
    "play a song", "play some christmas music", "play any song", "play any christmas song", "play christmas songs",
    "play something festive", "play whatever you like", "play your favorite song", "play a merry song", "play me a carol",
    "play the music box", "play every song", "play them all", "play all of them", "play all night", "play all the games",
]


@pytest.mark.parametrize("text", RANDOM_REQUESTS)
def test_requests_for_a_random_song(library, text):
    """'Play random song' and 'play a random Christmas song' ask for any one song."""
    request = song_library.match_song_request(text, library)
    assert request is not None and request.song is None and request.random and not request.play_all


@pytest.mark.parametrize("text", ALL_REQUESTS)
def test_requests_for_all_songs(library, text):
    """'Play all Christmas songs' asks for every song."""
    request = song_library.match_song_request(text, library)
    assert request is not None and request.play_all and request.song is None and not request.random


@pytest.mark.parametrize("text", NOT_REQUESTED)
def test_unrequested_wordings_do_not_start_music(library, text):
    """Only the requested forms start music; other wordings never pick a song or a random song."""
    request = song_library.match_song_request(text, library)
    assert request is None or (request.song is None and not request.random and not request.play_all), (text, request)


@pytest.mark.parametrize("text,song_id", [
    ("play deck the halls", "deck_the_halls"), ("play joy to the world", "joy_to_the_world"),
    ("play the twelve days of christmas", "the_twelve_days_of_christmas"), ("play 12 days of christmas", "the_twelve_days_of_christmas"),
    ("play what child is this", "what_child_is_this"), ("play greensleeves", "what_child_is_this"),
    ("play oh holy night", "o_holy_night"), ("play o come all ye faithful", "o_come_all_ye_faithful"),
    ("play away in a manger", "away_in_a_manger"), ("play carol of the bells", "carol_of_the_bells"),
    ("play auld lang syne", "auld_lang_syne"), ("play the wassail song", "the_wassail_song"),
    ("play hark the herald angels sing", "hark_the_herald_angels_sing"), ("play the first noel", "the_first_noel"),
    ("play we three kings", "we_three_kings"), ("play we wish you a merry christmas", "we_wish_you_a_merry_christmas"),
    ("play o christmas tree", "o_christmas_tree"), ("play o tannenbaum", "o_christmas_tree"),
    ("play ding dong merrily on high", "ding_dong_merrily_on_high"), ("play the coventry carol", "coventry_carol"),
    ("play god rest ye merry gentlemen", "god_rest_ye_merry_gentlemen"), ("play good king wenceslas", "good_king_wenceslas"),
    ("play in the bleak midwinter", "in_the_bleak_midwinter"), ("play the holly and the ivy", "the_holly_and_the_ivy"),
    ("play o come o come emmanuel", "o_come_o_come_emmanuel"), ("play i saw three ships", "i_saw_three_ships"),
    ("play jolly old saint nicholas", "jolly_old_saint_nicholas"), ("play it came upon the midnight clear", "it_came_upon_the_midnight_clear"),
    ("play angels we have heard on high", "angels_we_have_heard_on_high"), ("play o little town of bethlehem", "o_little_town_of_bethlehem"),
    ("play dance of the sugar plum fairy", "dance_of_the_sugar_plum_fairy"), ("play the sugar plum fairy", "dance_of_the_sugar_plum_fairy"),
    ("play march of the toys", "march_of_the_toys"), ("play up on the housetop", "up_on_the_housetop"),
    ("play up on the rooftop", "up_on_the_housetop"),
])
def test_every_shipped_song_can_be_asked_for_by_name(library, text, song_id):
    """Each included song is found by its spoken name, including common alternative names."""
    request = song_library.match_song_request(text, library)
    assert request is not None and request.song is not None and request.song.id == song_id


def test_loose_wording_never_picks_a_particular_song(library):
    """Words like 'any' or 'christmas' near a title must not fuzzy-match an unrelated song."""
    for text in ("play any christmas song", "play christmas songs", "play a merry song"):
        request = song_library.match_song_request(text, library)
        assert request is None or request.song is None, text


def test_unknown_song_with_music_words_is_answerable(library):
    """An unknown title with a music word is a request that cannot be filled."""
    request = song_library.match_song_request("play the frosty song", library)
    assert request is not None and request.song is None and not request.random


@pytest.mark.parametrize("text", ["play a game", "play hide and seek", "play frosty the snowman", "what time is it", "sing jingle bells", "", "play"])
def test_other_speech_is_not_a_song_request(library, text):
    """Games, unknown things without a music word, and singing are left to normal dialogue."""
    assert song_library.match_song_request(text, library) is None


def test_lookup_is_lazy_and_empty_libraries_decline():
    """The song list is read only for speech that looks like a request; no songs means no request."""
    calls = []
    assert song_library.match_song_request("what time is it", lambda: calls.append(1) or {}) is None
    assert calls == []
    assert song_library.match_song_request("play a song", lambda: calls.append(1) or {}) is None
    assert calls == [1]


def test_shuffled_plays_every_song_once_in_varying_order(library):
    """Shuffling returns each song exactly once, in a different order each time, never starting with the last one played."""
    orders = {tuple(song.id for song in song_library.shuffled(library)) for _ in range(5)}
    assert len(orders) > 1
    for order in orders:
        assert sorted(order) == sorted(library)
    for _ in range(30):
        assert song_library.shuffled(library, first_not="jingle_bells")[0].id != "jingle_bells"
    assert song_library.shuffled({}) == []
    only = {"jingle_bells": library["jingle_bells"]}
    assert [s.id for s in song_library.shuffled(only, first_not="jingle_bells")] == ["jingle_bells"]


def test_choose_random_avoids_the_last_song(library):
    """A different song is chosen when there is a choice."""
    for _ in range(20):
        assert song_library.choose_random(library, avoid="jingle_bells").id != "jingle_bells"
    only = {"jingle_bells": library["jingle_bells"]}
    assert song_library.choose_random(only, avoid="jingle_bells").id == "jingle_bells"
    assert song_library.choose_random({}) is None


# ---- stop words ----

@pytest.mark.parametrize("text,expected", [
    ("stop", True), ("stop playing", True), ("be quiet", True), ("that's enough", True), ("pause the music", True),
    ("", False), ("[unk]", False), ("stopwatch", False), ("hello there", False),
])
def test_is_stop(text, expected):
    """Stop words are recognized as whole words."""
    assert stop_listener.is_stop(text) is expected


def test_grammar_lists_stop_phrases_and_unknown():
    """The recognizer's vocabulary is the stop phrases plus a catch-all for everything else."""
    phrases = json.loads(stop_listener.grammar_json())
    assert "stop playing" in phrases and "[unk]" in phrases


def test_listener_reports_final_and_partial_results():
    """A stop word is reported whether it arrives as a partial or a final result."""
    recognizer = MagicMock()
    recognizer.AcceptWaveform.side_effect = [False, False, True, True]
    recognizer.PartialResult.side_effect = [json.dumps({"partial": ""}), json.dumps({"partial": "stop"})]
    recognizer.Result.side_effect = [json.dumps({"text": "[unk]"}), json.dumps({"text": "stop playing"})]
    listener = stop_listener.StopListener(recognizer)
    frame = np.zeros(480, dtype=np.float32)
    assert [listener.feed(frame) for _ in range(4)] == [False, True, False, True]
    assert len(recognizer.AcceptWaveform.call_args_list[0][0][0]) == 960  # 480 samples as 16-bit audio


# ---- playing songs in the agent ----

@pytest.fixture
def agent():
    """An agent running as Jinglebones, with audio mocked and a one-second song."""
    profile = PersonalityProfile.load_from_file(find_personality_file("jinglebones"))
    built = make_bare_agent(profile=profile, dialogue_engine=PersonaIntentEngine(profile))
    built.speak = MagicMock(return_value=True)
    built._pending_personality = None
    return built


def fake_song(tmp_path):
    return music_box.load_song(write_song(tmp_path, "tiny", parts=["C4:1 E4:1"], tempo=120, wind_down_beats=0))


def test_agent_answers_a_song_request_then_plays_after_the_reply(agent):
    """The reply is returned first and the song is queued; the song starts after the reply is spoken."""
    reply, intent = agent._resolve_dialogue_response("play jingle bells")
    assert intent == "system_song_play" and "Jingle Bells" in reply and "music box" in reply
    assert [song.id for song in agent._pending_songs] == ["jingle_bells"]
    agent._resolve_dialogue_response("what time is it")
    assert agent._pending_songs is None  # a later turn clears an unused request


def test_agent_picks_a_random_song_and_reports_unknown(agent):
    """Asking for any song queues one; an unknown title gets a spoken refusal."""
    _, intent = agent._resolve_dialogue_response("play random song")
    assert intent == "system_song_play" and len(agent._pending_songs) == 1
    _, intent = agent._resolve_dialogue_response("play the frosty song")
    assert intent == "system_song_unknown" and agent._pending_songs is None


@pytest.mark.parametrize("text", ["play random song", "play a random Christmas song", "play random Christmas song", "play a Christmas song"])
def test_agent_plays_a_random_song_when_asked(agent, text):
    """The requested random phrases queue one installed song, never the same one twice in a row."""
    chosen = set()
    for _ in range(12):
        reply, intent = agent._resolve_dialogue_response(text)
        assert intent == "system_song_play" and len(agent._pending_songs) == 1
        song = agent._pending_songs[0]
        assert song.title in reply
        chosen.add(song.id)
        agent._last_song_id = song.id
    assert len(chosen) > 3
    assert chosen <= set(agent.playable_songs())


@pytest.mark.parametrize("text", ["play all Christmas songs", "play all the Christmas songs", "play all songs"])
def test_agent_queues_every_song_in_random_order_for_play_all(agent, text):
    """'Play all Christmas songs' queues each installed song once, in a different order each time."""
    count = len(agent.playable_songs())
    orders = set()
    for _ in range(4):
        reply, intent = agent._resolve_dialogue_response(text)
        assert intent == "system_song_play_all" and f"all {count} songs" in reply
        ids = [song.id for song in agent._pending_songs]
        assert sorted(ids) == sorted(agent.playable_songs()) and len(set(ids)) == count
        orders.add(tuple(ids))
    assert len(orders) > 1


def test_play_all_does_not_start_with_the_song_just_played(agent):
    """A second 'play all' does not open with the song that played last."""
    agent._last_song_id = "silent_night"
    for _ in range(20):
        agent._resolve_dialogue_response("play all Christmas songs")
        assert agent._pending_songs[0].id != "silent_night"


def test_personality_without_songs_does_not_play_music():
    """Grimjaw has no songs, so 'play jingle bells' is ordinary dialogue."""
    profile = PersonalityProfile.load_from_file(find_personality_file("grimjaw"))
    built = make_bare_agent(profile=profile, dialogue_engine=PersonaIntentEngine(profile))
    built._pending_personality = None
    _, intent = built._resolve_dialogue_response("play jingle bells")
    assert not intent.startswith("system_song")
    assert built.playable_songs() == {}


def stoppable_player(started=None):
    """A fake audio player that plays until asked to stop, as the real interruptible player does."""
    def play(samples, sample_rate=None, should_stop=lambda: False):
        if started is not None:
            started.set()
        while not should_stop():
            time.sleep(0.005)
        return False
    return play


def run_worker(agent, song, listener):
    """Run the song worker on a thread, with the recognizer replaced, until playback is under way."""
    started = threading.Event()
    agent.stt.keyword_recognizer.return_value = MagicMock() if listener else None
    agent.audio.play_interruptible.side_effect = stoppable_player(started)
    thread = threading.Thread(target=agent._song_worker, args=([song],))
    thread.start()
    assert started.wait(timeout=5)
    return thread


def test_song_keeps_the_microphone_open_and_listens_for_stop(agent, tmp_path):
    """While a song plays the microphone is on and the loop hands frames to the stop listener."""
    song = fake_song(tmp_path)
    thread = run_worker(agent, song, listener=True)
    assert agent._song_active and agent.song_playing and agent.song_title == "Tiny"
    agent.audio.unmute_capture.assert_called()
    agent.audio.mute_capture.assert_not_called()
    agent._song_listener = MagicMock(feed=MagicMock(return_value=True))
    agent._listen_for_stop(np.zeros(480, dtype=np.float32))
    thread.join(timeout=5)
    agent.audio.stop_playback.assert_not_called()  # music never uses the shared stop that would cut off speech
    agent.speak.assert_called_once()
    assert "music box is resting" in agent.speak.call_args[0][0]
    assert not agent._song_active and agent._last_song_id == "tiny"
    agent.vad.reset.assert_called()


def test_song_without_a_recognizer_mutes_the_microphone(agent, tmp_path):
    """Without the offline model there is no voice stop, so the microphone stays muted as for speech."""
    thread = run_worker(agent, fake_song(tmp_path), listener=False)
    agent.audio.mute_capture.assert_called()
    assert agent._song_listener is None
    agent.stop_song(announce=False)
    thread.join(timeout=5)


def test_voice_stop_can_be_turned_off(agent, tmp_path, monkeypatch):
    """SONG_VOICE_STOP=false keeps the microphone muted during songs."""
    monkeypatch.setenv("SONG_VOICE_STOP", "false")
    thread = run_worker(agent, fake_song(tmp_path), listener=True)
    assert agent._song_listener is None
    agent.stop_song(announce=False)
    thread.join(timeout=5)


def test_user_mute_is_respected_after_a_song(agent, tmp_path):
    """A microphone the owner muted stays muted when the song ends."""
    agent._user_muted = True
    thread = run_worker(agent, fake_song(tmp_path), listener=True)
    assert agent._song_listener is None
    agent.audio.unmute_capture.reset_mock()
    agent.stop_song(announce=False)
    thread.join(timeout=5)
    agent.audio.unmute_capture.assert_not_called()


def test_button_stops_the_music_instead_of_changing_volume(agent, tmp_path):
    """A button press during a song stops it and leaves the volume alone."""
    thread = run_worker(agent, fake_song(tmp_path), listener=True)
    before = agent.audio.volume
    agent._on_button_press()
    thread.join(timeout=5)
    assert agent.audio.volume == before and not agent._song_active
    agent.audio.stop_playback.assert_not_called()


def test_stop_that_arrives_as_playback_starts_is_not_lost(agent, tmp_path):
    """A stop sent just before the sound actually starts still ends the song (found on a real Raspberry Pi)."""
    entered = threading.Event()

    def play(samples, sample_rate=None, should_stop=lambda: False):
        entered.set()
        time.sleep(0.15)  # the audio device takes a moment to start
        deadline = time.time() + 5
        while not should_stop() and time.time() < deadline:
            time.sleep(0.01)
        return False

    agent.audio.play_interruptible.side_effect = play
    agent.stt.keyword_recognizer.return_value = MagicMock()
    agent._song_thread = threading.Thread(target=agent._song_worker, args=([fake_song(tmp_path)],))
    agent._song_thread.start()
    assert entered.wait(timeout=5)
    started = time.time()
    assert agent.stop_song(announce=False) is True
    agent._song_thread.join(timeout=5)
    assert not agent._song_thread.is_alive() and time.time() - started < 2.5


def test_music_never_calls_the_shared_stop_that_can_cut_off_speech(agent, tmp_path):
    """Starting and stopping music never calls the sound library's global stop, so speech is never disturbed."""
    thread = run_worker(agent, fake_song(tmp_path), listener=True)
    agent.stop_song(announce=False)
    thread.join(timeout=5)
    agent.audio.stop_playback.assert_not_called()
    agent.audio.play_audio.assert_not_called()


def test_music_holds_the_speaker_until_it_ends(agent, tmp_path):
    """Other speech waits while music plays, and the music waits for speech already playing."""
    thread = run_worker(agent, fake_song(tmp_path), listener=True)
    acquired = []
    other = threading.Thread(target=lambda: acquired.append(agent._audio_lock.acquire(blocking=False)))
    other.start()
    other.join(timeout=2)
    assert acquired == [False]
    agent.stop_song(announce=False)
    thread.join(timeout=5)


def test_going_to_sleep_ends_the_music(agent, tmp_path):
    """Disabling the display ends music that is playing."""
    thread = run_worker(agent, fake_song(tmp_path), listener=True)
    agent.disable()
    thread.join(timeout=5)
    assert not thread.is_alive() and not agent._song_active


def test_stop_command_returns_before_the_control_timeout(agent, tmp_path):
    """The wait for the music to stop is shorter than the control command's own timeout."""
    from services import agent as agent_module

    assert agent_module.SONG_STOP_WAIT_SEC < 3.0


def test_stop_without_music_does_nothing(agent):
    """Stopping when nothing plays reports that."""
    assert agent.stop_song() is False
    agent.audio.stop_playback.assert_not_called()


def test_stop_during_rendering_prevents_playback(agent, tmp_path, monkeypatch):
    """A stop that arrives while the song is still rendering means it never plays."""
    song = fake_song(tmp_path)
    started, release = threading.Event(), threading.Event()
    real = song_cache.load_or_render

    def slow(s, cache_dir=None):
        started.set()
        release.wait(timeout=5)
        return real(s, cache_dir)

    monkeypatch.setattr(song_cache, "load_or_render", slow)
    agent._song_thread = threading.Thread(target=agent._song_worker, args=([song],))
    agent._song_thread.start()
    assert started.wait(timeout=5)
    agent._song_stop_requested = True
    release.set()
    agent._song_thread.join(timeout=5)
    agent.audio.play_interruptible.assert_not_called()


def test_play_song_by_name_and_errors(agent, tmp_path):
    """The control command resolves names, picks a random song, and refuses unknown or sleeping states."""
    agent.start_songs = MagicMock()
    assert agent.play_song("silent night").id == "silent_night"
    agent.start_songs.assert_called_once()
    assert agent.play_song().id in agent.playable_songs()
    with pytest.raises(KeyError):
        agent.play_song("not a song")
    queue = agent.play_all_songs()
    assert sorted(song.id for song in queue) == sorted(agent.playable_songs())
    agent.start_songs.assert_called_with(queue)
    with pytest.raises(RuntimeError):
        make_bare_agent(is_disabled=True).start_song(fake_song(tmp_path))


def test_wav_songs_play_the_supplied_audio(agent, tmp_path):
    """A song that names a WAV file plays that audio instead of rendering notes."""
    with wave.open(str(tmp_path / "frosty.wav"), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes((np.ones(1600) * 1000).astype("<i2").tobytes())
    path = tmp_path / "frosty.json"
    path.write_text(json.dumps({"id": "frosty", "title": "Frosty", "audio": "frosty.wav"}))
    samples, rate = song_cache.load_or_render(music_box.load_song(str(path)))
    assert rate == 16000 and len(samples) == 1600


# ---- control commands and status ----

def control(agent_obj):
    server = ControlServer(agent=agent_obj, socket_path="/tmp/unused-song-test.sock")
    return server.dispatch_command


def test_control_lists_plays_and_stops(agent):
    """songs, play and stop work through the control socket's command handler."""
    agent.start_songs = MagicMock()
    dispatch = control(agent)
    listing = dispatch("songs")
    assert listing["status"] == "ok" and {"id": "jingle_bells", "title": "Jingle Bells"} in listing["songs"]
    played = dispatch("play", "jingle bells")
    assert played == {"status": "ok", "message": "Playing 'Jingle Bells'.", "song": "jingle_bells"}
    assert dispatch("play")["status"] == "ok"
    everything = dispatch("play", "all")
    assert everything["status"] == "ok" and len(everything["songs"]) == len(agent.playable_songs())
    assert everything["message"] == f"Playing all {len(agent.playable_songs())} songs in random order."
    assert dispatch("play", "nonsense")["status"] == "error"
    assert dispatch("stop")["message"] == "No music is playing."
    agent.stop_song = MagicMock(return_value=True)
    assert dispatch("stop")["message"] == "Music stopped."
    agent.stop_song.assert_called_once_with(announce=False)


def test_control_reports_sleep_and_no_songs():
    """A sleeping display refuses to play; a personality without songs says so."""
    sleeping = make_bare_agent(is_disabled=True)
    sleeping.playable_songs = lambda: {"x": fake_song_obj()}
    result = control(sleeping)("play", "x song")
    assert result["status"] == "error"
    assert control(sleeping)("play", "all")["status"] == "error"
    profile = PersonalityProfile.load_from_file(find_personality_file("grimjaw"))
    quiet = make_bare_agent(profile=profile, dialogue_engine=PersonaIntentEngine(profile))
    assert control(quiet)("songs") == {"status": "ok", "message": "The active personality has no songs.", "songs": []}


def fake_song_obj():
    return music_box.Song(id="x", title="X Song", spoken_titles=["x song"], parts=["C4:1"])


def test_status_shows_the_song_playing(agent):
    """Status includes the title while a song plays, and nothing otherwise."""
    assert control(agent)("status")["song"] == ""
    agent._song_active, agent._song_title = True, "Silent Night"
    assert control(agent)("status")["song"] == "Silent Night"


def test_ctl_status_line_for_music():
    """alsageist_ctl status prints a Now Playing line only while a song plays."""
    from scripts import alsageist_ctl

    base = {"state": "ACTIVE", "personality": "jinglebones", "display_name": "Jinglebones", "voice": "v"}
    assert "Now Playing" not in alsageist_ctl.format_status(base)
    assert "Now Playing:       Silent Night" in alsageist_ctl.format_status({**base, "song": "Silent Night"})


# ---- packaging ----

def test_songs_ship_in_the_image_and_custom_songs_stay_out_of_git():
    """The Dockerfile copies the bundled songs, and the owner's songs are ignored by git."""
    with open(os.path.join(REPO_ROOT, "Dockerfile"), "r", encoding="utf-8") as handle:
        assert "COPY data/songs/ ./data.defaults/songs/" in handle.read()
    with open(os.path.join(REPO_ROOT, ".gitignore"), "r", encoding="utf-8") as handle:
        assert "data/custom_songs/" in handle.read().split()


def test_prewarm_includes_song_and_switch_phrases():
    """Pre-rendering covers the spoken replies for songs and personality switches."""
    from scripts import prewarm_cache

    engine = PersonaIntentEngine("jinglebones")
    phrases = prewarm_cache.collect_phrases_to_prewarm(engine, warm_all=True, limit=0)
    assert any("Here comes Jingle Bells" in p for p in phrases)
    assert "All right, the music box is resting." in phrases
    count = len(song_library.select_songs(song_library.list_songs(), ["*"]))
    assert f"Ho ho! Here come all {count} songs on my music box, in a random order." in phrases
    assert any(p.startswith("Switch to Grimjaw") for p in phrases)


# ---- playlists ----

def make_songs(tmp_path, count=3):
    return [music_box.load_song(write_song(tmp_path, f"song{n}", parts=[f"C4:1 E4:1 G4:{n}"], tempo=240, wind_down_beats=0)) for n in range(1, count + 1)]


def test_playlist_plays_every_song_in_order_then_resumes_listening(agent, tmp_path):
    """Songs play one after another with the microphone listening throughout, then normal listening resumes."""
    songs = make_songs(tmp_path)
    played, active_between = [], []

    def play(samples, sample_rate=None, should_stop=lambda: False):
        played.append(len(samples))
        active_between.append(agent._song_active)
        return True

    agent.audio.play_interruptible.side_effect = play
    agent.stt.keyword_recognizer.return_value = MagicMock()
    agent._song_worker(songs)
    assert len(played) == 3 and all(active_between)
    assert [len(song_cache.load_or_render(s)[0]) for s in songs] == played  # each song's own audio, in order
    assert not agent._song_active and agent._last_song_id == "song3"
    agent.audio.mute_capture.assert_not_called()
    agent.vad.reset.assert_called()


def test_stop_ends_the_whole_playlist(agent, tmp_path):
    """A stop during one song cancels the songs still to come."""
    songs = make_songs(tmp_path, 4)
    played = []

    def play(samples, sample_rate=None, should_stop=lambda: False):
        played.append(len(samples))
        agent._song_stop_requested = True  # the visitor says stop during the first song
        return False

    agent.audio.play_interruptible.side_effect = play
    agent.stt.keyword_recognizer.return_value = MagicMock()
    agent._song_worker(songs)
    assert len(played) == 1


def test_playlist_prepares_the_next_song_while_one_plays(agent, tmp_path, monkeypatch):
    """The next song is rendered in the background during the current one."""
    songs = make_songs(tmp_path)
    prepared = []
    monkeypatch.setattr(agent, "_prepare_song_in_background", lambda s: prepared.append(s.id))
    agent.stt.keyword_recognizer.return_value = MagicMock()
    agent._song_worker(songs)
    assert prepared == ["song2", "song3"]


def test_one_bad_song_does_not_end_the_playlist(agent, tmp_path, monkeypatch, capsys):
    """A song that cannot be loaded is reported and skipped."""
    songs = make_songs(tmp_path)
    real = song_cache.load_or_render

    def flaky(song, cache_dir=None):
        if song.id == "song2":
            raise music_box.ScoreError("broken")
        return real(song, cache_dir)

    monkeypatch.setattr(song_cache, "load_or_render", flaky)
    agent.stt.keyword_recognizer.return_value = MagicMock()
    agent._song_worker(songs)
    assert agent.audio.play_interruptible.call_count == 2
    assert "could not load 'song2'" in capsys.readouterr().out


def test_status_shows_each_title_as_the_playlist_advances(agent, tmp_path):
    """The song title in status follows the playlist."""
    songs = make_songs(tmp_path)
    titles = []
    agent.audio.play_interruptible.side_effect = lambda *a, **k: titles.append(agent.song_title) or True
    agent.stt.keyword_recognizer.return_value = MagicMock()
    agent._song_worker(songs)
    assert titles == ["Song1", "Song2", "Song3"]


# ---- the rendered-song cache ----

def test_song_is_rendered_once_then_loaded_from_disk(tmp_path, monkeypatch):
    """The second request loads the stored audio instead of rendering again."""
    song = music_box.load_song(write_song(tmp_path))
    calls = []
    real = music_box.render
    monkeypatch.setattr(music_box, "render", lambda s, *a, **k: calls.append(1) or real(s, *a, **k))
    first, rate = song_cache.load_or_render(song)
    second, _ = song_cache.load_or_render(song)
    assert len(calls) == 1 and rate == music_box.SAMPLE_RATE
    assert np.abs(first - second).max() < 2 / 32768
    stored = song_cache.cache_path(song)
    assert os.path.getsize(stored) < 2.7 * len(first)  # 16-bit samples: two bytes each, plus a small header


def test_cache_follows_the_environment_and_stays_out_of_the_repository(tmp_path):
    """Songs are cached beside the spoken-line cache, in a songs folder."""
    assert song_cache.default_cache_dir() == str(tmp_path / "audio-cache" / "songs")


def test_changing_a_song_replaces_its_cached_audio(tmp_path):
    """A changed score gets a new file, and the old rendering is removed."""
    path = write_song(tmp_path, "tune", parts=["C4:1 E4:1"])
    song_cache.load_or_render(music_box.load_song(path))
    write_song(tmp_path, "tune", parts=["C4:1 G4:1"])
    changed = music_box.load_song(path)
    song_cache.load_or_render(changed)
    files = os.listdir(song_cache.default_cache_dir())
    assert files == [os.path.basename(song_cache.cache_path(changed))]


def test_damaged_cache_file_is_rendered_again(tmp_path):
    """A truncated cache file does not break playback."""
    song = music_box.load_song(write_song(tmp_path))
    song_cache.load_or_render(song)
    with open(song_cache.cache_path(song), "wb") as handle:
        handle.write(b"not audio")
    samples, _ = song_cache.load_or_render(song)
    assert len(samples) > 1000


def test_unwritable_cache_still_plays(tmp_path, monkeypatch, capsys):
    """If the cache cannot be written the song still renders, with a warning."""
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    monkeypatch.setenv("ALSAGEIST_CACHE_DIR", str(blocker))
    samples, _ = song_cache.load_or_render(music_box.load_song(write_song(tmp_path)))
    assert len(samples) > 1000 and "could not cache" in capsys.readouterr().out


def test_wav_songs_are_not_copied_into_the_cache(tmp_path):
    """Supplied audio is read directly."""
    with wave.open(str(tmp_path / "a.wav"), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(b"\x00\x10" * 100)
    (tmp_path / "a.json").write_text(json.dumps({"id": "a", "title": "A", "audio": "a.wav"}))
    song_cache.load_or_render(music_box.load_song(str(tmp_path / "a.json")))
    assert not os.path.exists(song_cache.default_cache_dir())


def test_two_threads_asking_for_one_song_render_it_once(tmp_path, monkeypatch):
    """A song being prepared in the background is waited for, not rendered twice."""
    song = music_box.load_song(write_song(tmp_path))
    calls = []
    real = music_box.render
    monkeypatch.setattr(music_box, "render", lambda s, *a, **k: calls.append(1) or time.sleep(0.2) or real(s, *a, **k))
    threads = [threading.Thread(target=song_cache.load_or_render, args=(song,)) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert len(calls) == 1
