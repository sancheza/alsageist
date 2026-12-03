"""Song library: finds the installed songs and understands spoken requests to play one."""

import difflib
import os
import random
import re
from typing import Callable, Dict, List, Mapping, NamedTuple, Optional, Union

from core import music_box, voice_commands
from core.intent_builder import normalize_query

# Folder names inside the data directories. Songs shipped with the software live in `songs`;
# songs added by the owner (for example licensed audio) live in `custom_songs`.
BUNDLED_DIR = "songs"
CUSTOM_DIR = "custom_songs"

_PLAY_PATTERN = re.compile(
    r"^(?:(?:i\s+(?:want|would\s+like)\s+to\s+hear|let'?s\s+(?:hear|listen\s+to|have)|"
    r"play|put\s+on|start|turn\s+on|sing\s+me\s+a\s+song\s+on)\s+)"
    r"(?:(?:me|us)\s+)?(?P<what>.+)$",
    re.IGNORECASE,
)
# Words that carry no title.
_FILLER = re.compile(
    r"\b(?:the|a|an|some|that|this|song|songs|tune|tunes|music|carol|carols|christmas|holiday|on|in|from|"
    r"your|my|for|me|us|please|box|jewelry|jewellery|called|named|one|version|of|random)\b",
    re.IGNORECASE,
)
_RANDOM = re.compile(r"\brandom\b", re.IGNORECASE)
# "a Christmas song" asks for any one song, the same as "a random Christmas song"
_A_CHRISTMAS_SONG = re.compile(r"^a\s+christmas\s+song(?:\s+please)?$", re.IGNORECASE)
# "all the Christmas songs", "all songs", "all carols", optionally "in random order"
_ALL = re.compile(
    r"^all\s+(?:of\s+)?(?:the\s+)?(?:(?:christmas|holiday)\s+)?(?:songs|carols|music|tunes)"
    r"(?:\s+in\s+(?:a\s+)?random\s+order)?(?:\s+please)?$",
    re.IGNORECASE,
)
_MUSIC_WORDS = re.compile(r"\b(?:song|songs|tune|tunes|music|carol|carols|music\s+box)\b", re.IGNORECASE)
MATCH_CUTOFF = 0.8


class SongRequest(NamedTuple):
    """A spoken request to play a song."""

    song: Optional[music_box.Song]  # the song to play, or None
    random: bool  # True when any song will do
    spoken: str  # the title as spoken, after removing filler words
    play_all: bool = False  # True for every song, in random order


def song_search_dirs() -> List[str]:
    """Return the directories searched for songs, in priority order (the owner's songs come first)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return [
        os.path.join(root, "data", CUSTOM_DIR),
        os.path.join(os.getcwd(), "data", CUSTOM_DIR),
        os.path.join(root, "data", BUNDLED_DIR),
        os.path.join(root, "data.defaults", BUNDLED_DIR),
    ]


def list_songs(search_dirs: Optional[List[str]] = None) -> Dict[str, music_box.Song]:
    """Load the installed songs.

    A song found in an earlier directory takes priority over one with the same id in a later
    directory. A file that cannot be read is skipped and reported.

    Args:
        search_dirs: Optional directories to search (defaults to the standard ones).

    Returns:
        Mapping of song id to song, in file-name order.
    """
    found: Dict[str, music_box.Song] = {}
    seen = set()
    for directory in search_dirs or song_search_dirs():
        real = os.path.realpath(directory)
        if real in seen or not os.path.isdir(directory):
            continue
        seen.add(real)
        for filename in sorted(os.listdir(directory)):
            if filename.startswith(".") or not filename.endswith(".json"):
                continue  # hidden files, such as the '._name' copies macOS leaves, are not songs
            try:
                song = music_box.load_song(os.path.join(directory, filename))
            except music_box.ScoreError as exc:
                print(f"Warning: skipping song file '{filename}': {exc}")
                continue
            found.setdefault(song.id, song)
    return found


def select_songs(songs: Mapping[str, music_box.Song], allowed: List[str]) -> Dict[str, music_box.Song]:
    """Return the songs a personality may play.

    Args:
        songs: All installed songs.
        allowed: The personality's `songs` list: song ids, or `*` for every installed song.

    Returns:
        The allowed songs; empty when the personality has none.
    """
    if "*" in allowed:
        return dict(songs)
    return {song_id: songs[song_id] for song_id in allowed if song_id in songs}


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def resolve_title(spoken: str, songs: Mapping[str, music_box.Song], fuzzy: bool = True) -> Optional[music_box.Song]:
    """Match a spoken title to a song, tolerating spacing and (optionally) slight mishearings.

    Args:
        spoken: Title as transcribed from speech.
        songs: Songs to choose from.
        fuzzy: Also accept a title that is one or two letters off. Off for loose text, where it would
            match unrelated songs.

    Returns:
        The song, or None when nothing (or more than one song) matches.
    """
    target = _squash(spoken)
    if not target:
        return None
    keys: Dict[str, music_box.Song] = {}
    for song in songs.values():
        for title in [song.title, song.id.replace("_", " "), *song.spoken_titles]:
            for form in (title, _FILLER.sub(" ", title)):  # the title as written, and without filler words
                squashed = _squash(form)
                if squashed:
                    keys.setdefault(squashed, song)
    if target in keys:
        return keys[target]
    if not fuzzy:
        return None
    close = difflib.get_close_matches(target, list(keys), n=3, cutoff=MATCH_CUTOFF)
    owners = {keys[key].id for key in close}
    return keys[close[0]] if len(owners) == 1 else None


def match_song_request(
    user_text: str,
    songs: Union[Mapping[str, music_box.Song], Callable[[], Mapping[str, music_box.Song]]],
) -> Optional[SongRequest]:
    """Recognize a spoken request to play music.

    - 'Play jingle bells' names a song.
    - 'Play random song', 'play a random Christmas song' and 'play a Christmas song' ask for any one song.
    - 'Play all Christmas songs' asks for every song, in random order.
    - 'Play the frosty song' (a music word with an unknown title) is a request that cannot be filled.
    Anything else, such as 'play a game', is not a request for music.

    Args:
        user_text: Transcribed speech.
        songs: The songs the active personality may play, or a function returning them (called
            only when the speech looks like a request to play something).

    Returns:
        The request, or None when the speech is not a request to play music.
    """
    if not user_text or not user_text.strip():
        return None
    stripped = voice_commands.strip_prefix(normalize_query(user_text))
    match = _PLAY_PATTERN.match(stripped)
    if not match:
        return None
    songs = songs() if callable(songs) else songs
    if not songs:
        return None
    what = match.group("what")
    if _ALL.match(what):
        return SongRequest(None, False, "", True)
    if _A_CHRISTMAS_SONG.match(what):
        return SongRequest(None, True, "")
    spoken = re.sub(r"\s+", " ", _FILLER.sub(" ", what)).strip()
    song = resolve_title(spoken, songs) or resolve_title(what, songs, fuzzy=False)
    if song is not None:
        return SongRequest(song, False, spoken)
    if _RANDOM.search(what):
        return SongRequest(None, True, spoken)
    return SongRequest(None, False, spoken) if spoken and _MUSIC_WORDS.search(what) else None


def shuffled(songs: Mapping[str, music_box.Song], first_not: Optional[str] = None) -> List[music_box.Song]:
    """Return every song once, in random order.

    Args:
        songs: Songs to order.
        first_not: Id of a song that should not come first (the one played last), when there is a choice.

    Returns:
        The songs in random order.
    """
    order = list(songs.values())
    random.shuffle(order)
    if len(order) > 1 and order[0].id == first_not:
        order.append(order.pop(0))
    return order


def choose_random(songs: Mapping[str, music_box.Song], avoid: Optional[str] = None) -> Optional[music_box.Song]:
    """Pick a song at random, avoiding the one played last when there is a choice.

    Args:
        songs: Songs to choose from.
        avoid: Id of the song to avoid.

    Returns:
        A song, or None when there are no songs.
    """
    choices = [song for song in songs.values() if song.id != avoid] or list(songs.values())
    return random.choice(choices) if choices else None
