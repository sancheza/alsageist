"""Cache of rendered songs: a song is rendered from its score once, then loaded from disk."""

import os
import threading
from typing import Dict, Optional, Tuple

import numpy as np

from core import music_box

_LOCKS: Dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def default_cache_dir() -> str:
    """Return the folder that holds rendered songs: a `songs` folder inside the audio cache.

    Uses $ALSAGEIST_CACHE_DIR when set (the same setting as the spoken-line cache), else `models/cache`.
    """
    base = os.environ.get("ALSAGEIST_CACHE_DIR", "").strip()
    if not base:
        base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "cache")
    return os.path.join(base, "songs")


def cache_path(song: music_box.Song, cache_dir: Optional[str] = None) -> str:
    """Return the cache file for a song. The name includes a fingerprint of everything that affects the sound."""
    return os.path.join(cache_dir or default_cache_dir(), f"{song.id}-{song.fingerprint()}.npy")


def _lock_for(path: str) -> threading.Lock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(path, threading.Lock())


def load_or_render(song: music_box.Song, cache_dir: Optional[str] = None) -> Tuple[np.ndarray, int]:
    """Return a song's audio, rendering it only the first time.

    Songs supplied as WAV audio are read directly. Rendered songs are stored as 16-bit audio, about
    2.6 MB per minute. A song being rendered by one thread is waited for by another that asks for it.

    Args:
        song: Song to load.
        cache_dir: Folder for rendered songs (defaults to `default_cache_dir()`).

    Returns:
        Tuple of (float32 samples, sample rate).

    Raises:
        music_box.ScoreError: If the song cannot be rendered or its audio file cannot be read.
    """
    if song.audio:
        return music_box.load_wav(os.path.join(os.path.dirname(song.source_path or ""), song.audio))
    path = cache_path(song, cache_dir)
    with _lock_for(path):
        try:
            return np.load(path).astype(np.float32) / 32768.0, music_box.SAMPLE_RATE
        except (OSError, ValueError):
            pass  # not cached yet, or damaged: render it
        samples = music_box.render(song)
        _store(song, path, samples)
        return samples, music_box.SAMPLE_RATE


def _store(song: music_box.Song, path: str, samples: np.ndarray) -> None:
    """Write rendered audio, replacing older renderings of the same song. A failure is reported, not raised."""
    directory = os.path.dirname(path)
    temp = f"{path}.{os.getpid()}.tmp"
    try:
        os.makedirs(directory, exist_ok=True)
        with open(temp, "wb") as handle:
            np.save(handle, np.round(samples * 32767).astype(np.int16))
        os.replace(temp, path)
        for name in os.listdir(directory):
            if name.startswith(f"{song.id}-") and name.endswith(".npy") and os.path.join(directory, name) != path:
                os.remove(os.path.join(directory, name))
    except OSError as exc:
        print(f"Warning: could not cache the rendered song '{song.id}': {exc}")
        if os.path.exists(temp):
            os.remove(temp)
