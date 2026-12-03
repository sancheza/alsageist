"""Music-box synthesizer: renders a note score as audio that sounds like a jewelry box.

A score is text. Each part is a list of tokens separated by spaces; a bar line ``|`` is
ignored. A token is ``NOTES:BEATS`` where NOTES is one note or several joined by ``+``
(a chord), and BEATS is a number or a fraction such as ``1/3``. A note is a letter
``A``-``G``, an optional ``#`` or ``b``, and an octave number (``C4`` is middle C).
``R`` is a rest::

    "E4:1 E4:1 E4:2 | G4+C5:1 R:1"
"""

import dataclasses
import hashlib
import json
import os
import re
from fractions import Fraction
from typing import List, Optional, Tuple

import numpy as np

SYNTH_VERSION = 1  # change when the sound changes, so cached renderings are made again
SAMPLE_RATE = 22050
PEAK_LEVEL = 0.7

_NOTE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d)$")
_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# A clamped bar (a music-box tine) rings at its fundamental plus a faint high partial.
_PARTIALS = ((1.0, 1.0, 1.0), (6.27, 0.20, 3.5), (17.55, 0.05, 7.0))  # ratio, amplitude, decay speed-up
_DETUNE = 1.0018  # a second, slightly flat-or-sharp tine gives the shimmer
_WIND_DOWN_SLOWEST = 1.8  # the last beats stretch to this multiple of normal length


class ScoreError(ValueError):
    """Raised when a score cannot be read."""


@dataclasses.dataclass
class Song:
    """A playable song."""

    id: str
    title: str
    spoken_titles: List[str]
    tempo: float = 120.0
    transpose: int = 12
    wind_down_beats: float = 4.0
    parts: List[str] = dataclasses.field(default_factory=list)
    audio: Optional[str] = None  # a WAV file next to the score, used instead of the notes
    source_path: Optional[str] = None

    def fingerprint(self) -> str:
        """Return a short hash of everything that affects the rendered sound."""
        payload = json.dumps(
            [SYNTH_VERSION, self.tempo, self.transpose, self.wind_down_beats, self.parts], sort_keys=True
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def note_frequency(name: str) -> float:
    """Return the frequency in Hz of a note name such as ``C#5`` (A4 is 440 Hz).

    Args:
        name: Note name.

    Raises:
        ScoreError: If the name is not a note.
    """
    match = _NOTE.match(name)
    if not match:
        raise ScoreError(f"Not a note: '{name}'")
    letter, accidental, octave = match.group(1).upper(), match.group(2), int(match.group(3))
    semitone = _SEMITONE[letter] + (1 if accidental == "#" else -1 if accidental == "b" else 0)
    return 440.0 * 2.0 ** ((semitone + 12 * (octave + 1) - 69) / 12.0)


def parse_part(text: str) -> List[Tuple[float, List[str], float]]:
    """Read one part of a score.

    Args:
        text: Tokens such as ``"E4:1 G4+C5:0.5 R:1/2"``.

    Returns:
        List of (start beat, note names, beats). A rest has no note names.

    Raises:
        ScoreError: If a token is malformed.
    """
    events: List[Tuple[float, List[str], float]] = []
    position = Fraction(0)
    for token in text.replace("|", " ").split():
        notes_text, separator, beats_text = token.partition(":")
        if not separator:
            raise ScoreError(f"Missing ':' in '{token}'")
        try:
            beats = Fraction(beats_text)
        except (ValueError, ZeroDivisionError) as exc:
            raise ScoreError(f"Bad length in '{token}'") from exc
        if beats <= 0:
            raise ScoreError(f"Length must be positive in '{token}'")
        names = [] if notes_text.upper() == "R" else notes_text.split("+")
        for name in names:
            note_frequency(name)
        events.append((float(position), names, float(beats)))
        position += beats
    return events


def part_beats(text: str) -> float:
    """Return the length of a part in beats."""
    events = parse_part(text)
    return events[-1][0] + events[-1][2] if events else 0.0


def load_song(path: str) -> Song:
    """Read a song file.

    Args:
        path: JSON file with ``id``, ``title``, optional ``spoken_titles``, ``tempo``, ``transpose``,
            ``wind_down_beats``, and either ``parts`` (note text) or ``audio`` (a WAV file name).

    Raises:
        ScoreError: If the file is not a valid song.
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        raise ScoreError(f"Cannot read song '{path}': {exc}") from exc
    if not isinstance(data, dict) or not data.get("id") or not data.get("title"):
        raise ScoreError(f"Song '{path}' needs an id and a title")
    if not data.get("parts") and not data.get("audio"):
        raise ScoreError(f"Song '{path}' needs 'parts' or 'audio'")
    song = Song(
        id=str(data["id"]),
        title=str(data["title"]),
        spoken_titles=[str(t).lower() for t in data.get("spoken_titles", [str(data["title"])])],
        tempo=float(data.get("tempo", 120.0)),
        transpose=int(data.get("transpose", 12)),
        wind_down_beats=float(data.get("wind_down_beats", 4.0)),
        parts=[str(p) for p in data.get("parts", [])],
        audio=data.get("audio"),
        source_path=path,
    )
    for part in song.parts:
        parse_part(part)
    return song


def _beat_to_seconds(beat: float, total_beats: float, seconds_per_beat: float, wind_down: float) -> float:
    """Convert a beat position to time, slowing gradually over the last ``wind_down`` beats."""
    start = total_beats - wind_down
    if wind_down <= 0 or beat <= start:
        return beat * seconds_per_beat
    progress = (beat - start) / wind_down  # 0 to 1 across the wind-down
    stretch_end = _WIND_DOWN_SLOWEST - 1.0
    # integral of a stretch that grows linearly from 1 to the slowest value
    return (start + (beat - start) + stretch_end * wind_down * progress * progress / 2.0) * seconds_per_beat


def _tine(frequency: float, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    """Return one struck tine: a fast attack, a bright partial, and a ring that dies away."""
    ring = float(np.clip(2.4 * (440.0 / frequency) ** 0.35, 0.5, 2.6))  # seconds to fade by 60 dB
    count = int((ring * 1.05 + 0.02) * sample_rate)
    t = np.arange(count) / sample_rate
    signal = np.zeros(count)
    for ratio, amplitude, speed in _PARTIALS:
        partial = frequency * ratio
        if partial > 0.45 * sample_rate:
            continue
        envelope = np.exp(-6.9 * speed * t / ring)
        signal += amplitude * envelope * (
            np.sin(2 * np.pi * partial * t) + 0.6 * np.sin(2 * np.pi * partial * _DETUNE * t + 1.3)
        )
    attack = int(0.002 * sample_rate)
    signal[:attack] *= np.linspace(0.0, 1.0, attack)
    # the comb plucking the tine: a very short bright click
    click_length = int(0.004 * sample_rate)
    click = np.diff(rng.standard_normal(click_length + 1)) * np.exp(-np.arange(click_length) / (0.0012 * sample_rate))
    signal[:click_length] += 0.05 * click
    return signal * (440.0 / frequency) ** 0.12


def _box_resonance(sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    """Return a short impulse response: the small, warm space inside a wooden box."""
    length = int(0.35 * sample_rate)
    t = np.arange(length) / sample_rate
    noise = rng.standard_normal(length) * np.exp(-t / 0.07)
    smooth = np.convolve(noise, np.ones(6) / 6.0, mode="same")  # darken it
    response = smooth * 0.6
    response[0] += 1.0
    for delay, level in ((0.007, 0.35), (0.013, 0.22), (0.021, 0.12)):  # the first reflections
        response[int(delay * sample_rate)] += level
    return response / np.sum(np.abs(response))


def render(song: Song, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Render a song's notes as mono audio.

    The same song always renders to the same samples.

    Args:
        song: Song with ``parts``.
        sample_rate: Output sample rate in Hz.

    Returns:
        Float32 samples with a peak level of ``PEAK_LEVEL``.

    Raises:
        ScoreError: If the song has no notes.
    """
    parts = [parse_part(text) for text in song.parts]
    total_beats = max((events[-1][0] + events[-1][2] for events in parts if events), default=0.0)
    if total_beats <= 0 or not any(names for events in parts for _, names, _ in events):
        raise ScoreError(f"Song '{song.id}' has no notes")
    seconds_per_beat = 60.0 / song.tempo
    rng = np.random.default_rng(int(hashlib.sha256(song.id.encode("utf-8")).hexdigest()[:8], 16))
    tail = 2.8
    end_seconds = _beat_to_seconds(total_beats, total_beats, seconds_per_beat, song.wind_down_beats)
    mix = np.zeros(int((end_seconds + tail) * sample_rate))
    cache = {}
    for events in parts:
        for start_beat, names, _ in events:
            for name in names:
                frequency = note_frequency(name) * 2.0 ** (song.transpose / 12.0)
                if frequency not in cache:
                    cache[frequency] = _tine(frequency, sample_rate, rng)
                tine = cache[frequency]
                jitter = rng.normal(0.0, 0.004)  # a hand-wound mechanism is never perfectly even
                begin = int(max(0.0, _beat_to_seconds(
                    start_beat, total_beats, seconds_per_beat, song.wind_down_beats) + jitter) * sample_rate)
                level = 1.0 + rng.normal(0.0, 0.05)
                mix[begin:begin + len(tine)] += level * tine[:len(mix) - begin]
    response = _box_resonance(sample_rate, rng)
    size = 1 << int(np.ceil(np.log2(len(mix) + len(response))))
    wet = np.fft.irfft(np.fft.rfft(mix, size) * np.fft.rfft(response, size), size)[:len(mix)]
    mixed = 0.78 * mix + 0.22 * wet * (np.max(np.abs(mix)) / max(np.max(np.abs(wet)), 1e-9))
    fade = int(0.05 * sample_rate)
    mixed[-fade:] *= np.linspace(1.0, 0.0, fade)
    return (mixed * (PEAK_LEVEL / max(np.max(np.abs(mixed)), 1e-9))).astype(np.float32)


def load_wav(path: str) -> Tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file as mono float32 samples.

    Args:
        path: WAV file.

    Returns:
        Tuple of (samples, sample rate).

    Raises:
        ScoreError: If the file is not a 16-bit PCM WAV.
    """
    import wave

    try:
        with wave.open(path, "rb") as handle:
            if handle.getsampwidth() != 2:
                raise ScoreError(f"'{path}' is not 16-bit audio")
            channels, rate = handle.getnchannels(), handle.getframerate()
            raw = handle.readframes(handle.getnframes())
    except (OSError, wave.Error, EOFError) as exc:
        raise ScoreError(f"Cannot read WAV '{path}': {exc}") from exc
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, rate
