"""Stop-word listener: hears 'stop' over music, using a small offline recognizer that knows only a few words."""

import json
from typing import Any, List

import numpy as np

# Phrases the recognizer is allowed to hear. Anything else is heard as unknown, so music and
# chatter are far less likely to be mistaken for a command than with general speech recognition.
STOP_PHRASES: List[str] = [
    "stop", "stop playing", "stop the music", "stop the song", "stop it", "stop music",
    "quiet", "be quiet", "enough", "that's enough", "pause", "pause the music",
]
UNKNOWN = "[unk]"
STOP_WORDS = frozenset({"stop", "quiet", "enough", "pause"})


def grammar_json() -> str:
    """Return the recognizer's allowed phrases as the JSON text it expects."""
    return json.dumps(STOP_PHRASES + [UNKNOWN])


def is_stop(text: str) -> bool:
    """Return True when recognized text contains a stop word.

    Args:
        text: Text the recognizer produced.
    """
    return bool(STOP_WORDS.intersection(text.split()))


class StopListener:
    """Feeds microphone frames to a recognizer and reports when a stop word is heard."""

    def __init__(self, recognizer: Any) -> None:
        """Create the listener.

        Args:
            recognizer: A Vosk recognizer built with `grammar_json()`.
        """
        self._recognizer = recognizer

    def feed(self, frame: np.ndarray) -> bool:
        """Listen to one frame of microphone audio.

        Args:
            frame: Mono float32 samples between -1 and 1 (16 kHz).

        Returns:
            True when a stop word has just been heard.
        """
        data = (np.clip(frame, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        if self._recognizer.AcceptWaveform(data):
            return is_stop(json.loads(self._recognizer.Result()).get("text", ""))
        return is_stop(json.loads(self._recognizer.PartialResult()).get("partial", ""))
