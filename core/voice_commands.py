"""Voice command parser for system lifecycle and operational mode management.

Provides high-reliability pattern matching for spoken system commands (shutdown,
mode switching between online and offline, and mode status queries). Designed
to operate with 100% reliability with offline speech recognition engines (Vosk)
by accommodating lowercased unpunctuated text, compounding variations ('off line'
vs 'offline'), and optional conversational prefixes.
"""

import difflib
import re
from typing import Callable, Mapping, NamedTuple, Optional, Tuple, Union

from core.intent_builder import normalize_query

COMMAND_SHUTDOWN = "system_shutdown"
COMMAND_MODE_OFFLINE = "system_mode_offline"
COMMAND_MODE_ONLINE = "system_mode_online"
COMMAND_MODE_AUTO = "system_mode_auto"
COMMAND_MODE_QUERY = "system_mode_query"
COMMAND_VOICE_QUERY = "system_voice_query"
COMMAND_ENGINE_QUERY = "system_engine_query"
COMMAND_FALLBACK_QUERY = "system_fallback_query"
COMMAND_FALLBACK_ENABLE = "system_fallback_enable"
COMMAND_FALLBACK_DISABLE = "system_fallback_disable"
COMMAND_MUTE = "system_mute"
COMMAND_BUTTON_SIMPLE = "system_button_simple"
COMMAND_BUTTON_ADVANCED = "system_button_advanced"
COMMAND_BUTTON_QUERY = "system_button_query"
COMMAND_VOLUME_QUERY = "system_volume_query"
COMMAND_VOLUME_SET = "system_volume_set"
COMMAND_VOLUME_UP = "system_volume_up"
COMMAND_VOLUME_DOWN = "system_volume_down"
COMMAND_ACCESS_DENIED = "system_access_denied"

VOLUME_COMMANDS = {
    COMMAND_VOLUME_QUERY,
    COMMAND_VOLUME_SET,
    COMMAND_VOLUME_UP,
    COMMAND_VOLUME_DOWN,
}

PRIVILEGED_COMMANDS = {
    COMMAND_SHUTDOWN,
    COMMAND_MODE_OFFLINE,
    COMMAND_MODE_ONLINE,
    COMMAND_MODE_AUTO,
    COMMAND_MUTE,
    COMMAND_BUTTON_SIMPLE,
    COMMAND_BUTTON_ADVANCED,
}

# Common polite or wake-word prefixes to strip before command evaluation
_PREFIX_PATTERN = re.compile(
    r"^(?:(?:hey|okay|ok|hello|hi|please|can\s+you|could\s+you|would\s+you|tell\s+me)\s+)*"
    r"(?:(?:grimjaw|jinglebones|alsageist|assistant|creature|skeleton)\s+)*"
    r"(?:(?:please|can\s+you|could\s+you|would\s+you|tell\s+me)\s+)*",
    re.IGNORECASE,
)

# Shutdown commands: "shut down", "power off", "turn off the system", etc.
_SHUTDOWN_PATTERN = re.compile(
    r"^(?:shut\s*down|shutdown|power\s*off|power\s*down)"
    r"(?:\s+(?:the\s+)?(?:system|host|pi|display|alsageist|device|yourself|unit))?$"
    r"|^turn\s*off(?:\s+(?:the\s+)?(?:system|host|pi|display|alsageist|device|yourself|unit))$",
    re.IGNORECASE,
)

# Mute commands: "mute", "mute yourself", "mute the microphone", "mute mic", "set mode to mute", etc.
_MUTE_PATTERN = re.compile(
    r"^(?:mute|silence)(?:\s+(?:the\s+)?(?:microphone|mic|audio|input|device|system|yourself|display|unit))?$"
    r"|^(?:turn\s*off|disable)\s+(?:the\s+)?(?:microphone|mic|audio(?:\s+capture)?)$"
    r"|^(?:turn\s*on|enable|activate|start)\s+(?:the\s+)?(?:mute|muted)(?:\s+mode)?$"
    r"|^(?:switch\s+to\s+|change\s+to\s+|set\s+(?:mode\s+)?(?:to\s+)?|go\s+to\s+|enter\s+)?(?:mute|muted|silent|silence)\s+mode$"
    r"|^(?:switch\s+to\s+|change\s+to\s+|set\s+(?:mode\s+)?(?:to\s+)?|go\s+to\s+|enter\s+)(?:mute|muted|silent|silence)$"
    r"|^(?:go\s+to\s+sleep|enter\s+sleep|standby|enter\s+standby)$",
    re.IGNORECASE,
)

# Button mode switch: "simple button mode", "switch to advanced mode", "set button mode to simple"
_BUTTON_MODE_SET_PATTERN = re.compile(
    r"^(?:(?:switch|change)(?:\s+to)?\s+|set\s+(?:to\s+)?|go\s+(?:to\s+)?|enter\s+|use\s+)?"
    r"(?:(?P<mode>simple|advanced)\s+(?:(?:button|buttons)(?:\s+mode)?|mode)"
    r"|(?:(?:the\s+)?button\s+)?mode\s+(?:to\s+)?(?P<value>simple|advanced))$"
    r"|^(?:switch|change|set)\s+(?:the\s+)?buttons?\s+to\s+(?P<target>simple|advanced)(?:\s+mode)?$",
    re.IGNORECASE,
)

# Button mode query: "what button mode are you in", "button mode"
_BUTTON_MODE_QUERY_PATTERN = re.compile(
    r"^(?:(?:what(?:'?s|\s+is)?|which)\s+)?(?:your\s+|the\s+|current\s+)?button\s+mode"
    r"(?:\s+(?:are\s+you\s+in|is\s+this|is\s+it))?$",
    re.IGNORECASE,
)

# Mode query commands: "what mode are you in", "are you online or offline", "current mode", etc.
_MODE_QUERY_PATTERN = re.compile(
    r"^(?:(?:what(?:'?s|\s+is)?|which)\s+)?(?:your\s+|the\s+|current\s+)?mode(?:\s+(?:are\s+you\s+in|is\s+this|is\s+it))?$"
    r"|^what\s+mode(?:\s+(?:are\s+you\s+in|is\s+this|is\s+it))?$"
    r"|^are\s+you\s+(?:online\s+or\s+offline|offline\s+or\s+online|online|offline|on\s*line|off\s*line)$"
    r"|^(?:current|check|status|system|network)\s+mode$"
    r"|^mode\s+(?:status|check)$",
    re.IGNORECASE,
)

# Voice model query commands: "what is your voice model", "what voice are you using", "voice model", etc.
_VOICE_QUERY_PATTERN = re.compile(
    r"^(?:(?:what(?:'?s|\s+is)?|which)\s+)?(?:your\s+|the\s+|current\s+)?voice(?:\s+model)?(?:\s+(?:are\s+you\s+using|do\s+you\s+use|is\s+this|is\s+it))?$"
    r"|^what\s+voice(?:\s+model)?(?:\s+(?:are\s+you\s+using|do\s+you\s+use|is\s+this|is\s+it))?$"
    r"|^(?:which|what)\s+voice\s+model$"
    r"|^(?:current|check|status|system)\s+voice(?:\s+model)?$"
    r"|^voice\s+model(?:\s+(?:status|check))?$",
    re.IGNORECASE,
)

# Dialogue engine query commands: "what is your dialogue engine", "what engine are you using", etc.
_ENGINE_QUERY_PATTERN = re.compile(
    r"^(?:(?:what(?:'?s|\s+is)?|which)\s+)?(?:your\s+|the\s+|current\s+)?(?:dialog(?:ue)?\s+)?engine(?:\s+(?:are\s+you\s+using|are\s+you\s+running|do\s+you\s+use|is\s+this|is\s+it|is\s+running))?$"
    r"|^what\s+(?:dialog(?:ue)?\s+)?engine(?:\s+(?:are\s+you\s+using|are\s+you\s+running|do\s+you\s+use|is\s+this|is\s+it|is\s+running))?$"
    r"|^are\s+you\s+using\s+(?:intent\s+or\s+llm|llm\s+or\s+intent)$"
    r"|^(?:current|check|status|system)\s+(?:dialog(?:ue)?\s+)?engine$"
    r"|^(?:dialog(?:ue)?\s+engine)(?:\s+(?:status|check))?$"
    r"|^engine\s+(?:status|check)$",
    re.IGNORECASE,
)

# Fallback status query commands: "what is your fallback status", "is fallback enabled", etc.
_FALLBACK_QUERY_PATTERN = re.compile(
    r"^(?:(?:what(?:'?s|\s+is)?)\s+)?(?:your\s+|the\s+|current\s+)?(?:l\s*l\s*m\s+)?fallback(?:\s+status)?(?:\s+(?:is\s+this|is\s+it))?$"
    r"|^(?:what(?:'?s|\s+is)?\s+)?(?:l\s*l\s*m\s+)?fallback\s+status$"
    r"|^is\s+(?:l\s*l\s*m\s+)?fallback(?:\s+(?:on|enabled|active))?$"
    r"|^(?:check|query)\s+(?:l\s*l\s*m\s+)?fallback(?:\s+status)?$"
    r"|^(?:l\s*l\s*m\s+)?fallback\s+(?:status|check)$"
    r"|^are\s+you\s+using\s+(?:l\s*l\s*m\s+)?fallback$",
    re.IGNORECASE,
)

# Fallback enable commands: "enable fallback", "turn on llm fallback", "set fallback to enabled", "fallback on", etc.
_FALLBACK_ENABLE_PATTERN = re.compile(
    r"^(?:enable|turn\s+on|activate|start|switch\s+on)\s+(?:the\s+)?(?:l\s*l\s*m\s+)?fallback$"
    r"|^turn\s+(?:the\s+)?(?:l\s*l\s*m\s+)?fallback\s+on$"
    r"|^switch\s+(?:the\s+)?(?:l\s*l\s*m\s+)?fallback\s+on$"
    r"|^set\s+(?:the\s+)?(?:l\s*l\s*m\s+)?fallback(?:\s+to)?\s+(?:on|enabled|enable|active|true)$"
    r"|^(?:l\s*l\s*m\s+)?fallback\s+(?:on|enable|enabled)$",
    re.IGNORECASE,
)

# Fallback disable commands: "disable fallback", "turn off llm fallback", "set fallback to disabled", "fallback off", etc.
_FALLBACK_DISABLE_PATTERN = re.compile(
    r"^(?:disable|turn\s+off|deactivate|stop|switch\s+off)\s+(?:the\s+)?(?:l\s*l\s*m\s+)?fallback$"
    r"|^turn\s+(?:the\s+)?(?:l\s*l\s*m\s+)?fallback\s+off$"
    r"|^switch\s+(?:the\s+)?(?:l\s*l\s*m\s+)?fallback\s+off$"
    r"|^set\s+(?:the\s+)?(?:l\s*l\s*m\s+)?fallback(?:\s+to)?\s+(?:off|disabled|disable|inactive|false)$"
    r"|^(?:l\s*l\s*m\s+)?fallback\s+(?:off|disable|disabled)$",
    re.IGNORECASE,
)

# Mode switch to offline: "go offline", "switch to offline mode", "disconnect", etc.
_MODE_OFFLINE_PATTERN = re.compile(
    r"^(?:switch\s+to\s+|change\s+to\s+|set\s+(?:mode\s+)?|go\s+|enter\s+|turn\s+)"
    r"(?:off\s*line|offline)(?:\s+mode)?$"
    r"|^offline\s+mode$|^off\s*line\s+mode$"
    r"|^(?:disconnect|disconnect\s+from\s+internet)$",
    re.IGNORECASE,
)

# Mode switch to online: "go online", "switch to online mode", "connect", "reconnect", etc.
_MODE_ONLINE_PATTERN = re.compile(
    r"^(?:switch\s+to\s+|change\s+to\s+|set\s+(?:mode\s+)?|go\s+|enter\s+|turn\s+)"
    r"(?:on\s*line|online)(?:\s+mode)?$"
    r"|^online\s+mode$|^on\s*line\s+mode$"
    r"|^(?:connect|reconnect)(?:\s+to\s+internet)?$",
    re.IGNORECASE,
)

# Mode switch to automatic: "auto mode", "automatic mode", "set mode auto", etc.
_MODE_AUTO_PATTERN = re.compile(
    r"^(?:switch\s+to\s+|change\s+to\s+|set\s+(?:mode\s+)?|go\s+|enter\s+)?"
    r"(?:auto|automatic)(?:\s+mode)?$",
    re.IGNORECASE,
)

# Volume query commands: "what is the volume", "current volume", "how loud are you", "volume"
_VOLUME_QUERY_PATTERN = re.compile(
    r"^(?:(?:what(?:'?s|\s+is)?|which|check|tell\s+me)\s+)?(?:your\s+|the\s+|current\s+)?volume(?:\s+(?:level|setting|status|now))?(?:\s+please)?$"
    r"|^(?:what(?:'?s|\s+is)\s+)?(?:your\s+|the\s+|current\s+)?volume\s+(?:set\s+to|at)(?:\s+please)?$"
    r"|^how\s+loud\s+(?:are\s+you|is\s+(?:it|the\s+volume))(?:\s+please)?$"
    r"|^volume\s+(?:level|status|check)(?:\s+please)?$",
    re.IGNORECASE,
)

# Volume up commands: "turn the volume up", "volume up", "increase volume by 20", "louder"
_VOLUME_UP_PATTERN = re.compile(
    r"^(?:(?:(?:turn|crank|bump|put|bring|move)\s+(?:the\s+)?volume\s+up"
    r"|(?:turn|crank|bump|put|bring|move)\s+up\s+(?:the\s+)?volume"
    r"|(?:increase|raise|boost)\s+(?:the\s+)?volume"
    r"|volume\s+up)(?:\s+(?:by\s+)?(?P<step>.+?))?"
    r"|(?:speak\s+|talk\s+|be\s+|a\s+(?:little|bit)\s+)?louder)(?:\s+please)?$",
    re.IGNORECASE,
)

# Volume down commands: "turn the volume down", "volume down", "lower volume", "quieter", "softer"
_VOLUME_DOWN_PATTERN = re.compile(
    r"^(?:(?:(?:turn|drop|put|bring|move)\s+(?:the\s+)?volume\s+down"
    r"|(?:turn|drop|put|bring|move)\s+down\s+(?:the\s+)?volume"
    r"|(?:decrease|lower|reduce)\s+(?:the\s+)?volume"
    r"|volume\s+down)(?:\s+(?:by\s+)?(?P<step>.+?))?"
    r"|(?:speak\s+|talk\s+|be\s+|a\s+(?:little|bit)\s+)?(?:quieter|softer))(?:\s+please)?$",
    re.IGNORECASE,
)

# Set absolute volume: "set volume to 30", "volume 40 percent", "set the volume to thirty"
_VOLUME_SET_PATTERN = re.compile(
    r"^(?:(?:set|change|adjust|make|put|turn)\s+(?:the\s+)?volume|volume)"
    r"(?:\s+(?:to|at))?\s+(?P<val>.+?)(?:\s+please)?$",
    re.IGNORECASE,
)

_NUMBER_UNITS = {
    "zero": 0,
    "oh": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_NUMBER_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fourty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

DEFAULT_VOLUME_STEP_PCT = 10


class VolumeRequest(NamedTuple):
    """A spoken request to inspect or adjust playback volume."""

    command: str  # COMMAND_VOLUME_QUERY, COMMAND_VOLUME_SET, COMMAND_VOLUME_UP, COMMAND_VOLUME_DOWN
    value: Optional[int] = None  # 0..100 for SET, step percentage points for UP/DOWN, None for QUERY


def _parse_spoken_number(text: str, allow_keywords: bool = False) -> Optional[int]:
    """Parse digits or English number words (0-100) from normalized speech.

    Args:
        text: Substring containing the spoken number (with optional trailing 'percent').
        allow_keywords: When True, also recognize 'max', 'maximum', and 'full' as 100.

    Returns:
        Integer percentage clamped to 0..100, or None if not a recognized number.
    """
    cleaned = re.sub(r"\s*(?:percent|percentage)\s*$", "", text.strip(), flags=re.IGNORECASE).strip()
    if not cleaned:
        return None
    if allow_keywords and cleaned in ("max", "maximum", "full"):
        return 100
    if re.fullmatch(r"\d+", cleaned):
        return min(100, max(0, int(cleaned)))
    if cleaned in ("hundred", "one hundred", "a hundred"):
        return 100
    if cleaned in _NUMBER_UNITS:
        return _NUMBER_UNITS[cleaned]
    if cleaned in _NUMBER_TENS:
        return _NUMBER_TENS[cleaned]
    parts = cleaned.split()
    if len(parts) == 2 and parts[0] in _NUMBER_TENS and parts[1] in _NUMBER_UNITS and 1 <= _NUMBER_UNITS[parts[1]] <= 9:
        return _NUMBER_TENS[parts[0]] + _NUMBER_UNITS[parts[1]]
    return None


def _match_volume_stripped(stripped: str) -> Optional[VolumeRequest]:
    """Match a prefix-stripped, normalized utterance against volume voice commands."""
    if _VOLUME_QUERY_PATTERN.match(stripped):
        return VolumeRequest(COMMAND_VOLUME_QUERY, None)

    for pattern, cmd in ((_VOLUME_UP_PATTERN, COMMAND_VOLUME_UP), (_VOLUME_DOWN_PATTERN, COMMAND_VOLUME_DOWN)):
        match = pattern.match(stripped)
        if match:
            step_raw = match.groupdict().get("step")
            if step_raw is None:
                return VolumeRequest(cmd, DEFAULT_VOLUME_STEP_PCT)
            step = _parse_spoken_number(step_raw, allow_keywords=False)
            if step is not None:
                return VolumeRequest(cmd, step)
            return None

    match = _VOLUME_SET_PATTERN.match(stripped)
    if match:
        level = _parse_spoken_number(match.group("val"), allow_keywords=True)
        if level is not None:
            return VolumeRequest(COMMAND_VOLUME_SET, level)

    return None


def match_volume_request(user_text: str, password: Optional[str] = None) -> Optional[VolumeRequest]:
    """Recognize a spoken request to query or change playback volume.

    Args:
        user_text: Transcribed speech.
        password: Optional verbal password (stripped if spoken as a prefix/phrase).

    Returns:
        A ``VolumeRequest`` if the utterance is a volume command, else None.
    """
    if not user_text or not user_text.strip():
        return None
    clean, _, _ = _strip_password(normalize_query(user_text), password)
    stripped = _PREFIX_PATTERN.sub("", clean).strip()
    if not stripped:
        return None
    return _match_volume_stripped(stripped)

_PASSWORD_PREFIX = (
    r"(?:als[aei]|alc[ie]|alz[ae]|alph?a|als?o|els[ae]|elz[ae]|aus[ae]r?|ous[ae]r?|all\s+the|auf(?:\s+die)?)"
)
_PASSWORD_SUFFIX = r"(?:gei[sz]t?|gi?e[sz]t?|gu?e[sz]t?|gu[iy]se?|guys?|gh?o[sz]t?)"
_PASSWORD_WORD = (
    rf"(?:{_PASSWORD_PREFIX}\s*{_PASSWORD_SUFFIX}|poltergeist|altergeist|all\s+suggest|geist)"
)

_DEFAULT_PASSWORD_ALIASES_REGEX = (
    r"\b(?:(?:(?:the|my|verbal)\s+)?password(?:\s+is)?\s+)?"
    + _PASSWORD_WORD +
    r"(?:\s+(?:is\s+the\s+)?password)?\b"
)


def is_verbal_password(user_text: str, password: Optional[str] = "alsageist") -> bool:
    """Check if transcribed user speech matches the verbal password.

    Accommodates compounding variations, phonetic STT transcriptions for
    custom keywords (e.g. 'alphageist', 'auf die geist', 'alsa geist' for 'alsageist'),
    and common conversational prefixes ('password', 'password is').

    Args:
        user_text: Spoken user utterance.
        password: Configured verbal password.

    Returns:
        True if the verbal password is confirmed in user_text.
    """
    if not user_text or not user_text.strip():
        return False
    clean = normalize_query(user_text)
    clean_pwd = normalize_query(password) if password else ""
    if not clean_pwd or clean_pwd in ("none", "off", "false"):
        return True

    if clean_pwd == "alsageist":
        return bool(re.search(_DEFAULT_PASSWORD_ALIASES_REGEX, clean, re.IGNORECASE))

    pwd_regex = (
        r"\b(?:(?:(?:the|my|verbal)\s+)?password(?:\s+is)?\s+)?"
        + re.escape(clean_pwd) +
        r"(?:\s+(?:is\s+the\s+)?password)?\b"
    )
    return bool(re.search(pwd_regex, clean, re.IGNORECASE))


def strip_prefix(clean: str) -> str:
    """Remove polite and wake-word prefixes ('hey', 'please', 'jinglebones') from normalized text.

    Args:
        clean: Normalized transcribed speech.
    """
    return _PREFIX_PATTERN.sub("", clean).strip()


def _strip_password(clean: str, password: Optional[str]) -> Tuple[str, bool, bool]:
    """Remove a spoken verbal password from normalized text.

    Args:
        clean: Normalized transcribed speech.
        password: Configured verbal password, or None / 'none' / 'off' / 'false' for no password.

    Returns:
        Tuple of (text without the password, whether the password was spoken, whether a password is required).
    """
    clean_password = normalize_query(password) if password else ""
    if not clean_password or clean_password in ("none", "off", "false"):
        return clean, False, False
    if clean_password == "alsageist":
        pwd_regex = _DEFAULT_PASSWORD_ALIASES_REGEX
    else:
        pwd_regex = (
            r"\b(?:(?:(?:the|my|verbal)\s+)?password(?:\s+is)?\s+)?"
            + re.escape(clean_password) +
            r"(?:\s+(?:is\s+the\s+)?password)?\b"
        )
    pwd_pattern = re.compile(pwd_regex, re.IGNORECASE)
    if not pwd_pattern.search(clean):
        return clean, False, True
    return re.sub(r"\s+", " ", pwd_pattern.sub(" ", clean)).strip(), True, True


def match_voice_command_detailed(
    user_text: str, password: Optional[str] = None
) -> Tuple[Optional[str], Optional[str]]:
    """Classify transcribed speech as a system voice command, reporting raw and authorized commands.

    Args:
        user_text: Raw or normalized transcribed speech string.
        password: Optional verbal password required for privileged operations.

    Returns:
        Tuple of (effective_command, raw_matched_command). If privileged command
        was matched but password was absent, returns (COMMAND_ACCESS_DENIED, raw_command).
        If no command matched, returns (None, None).
    """
    if not user_text or not user_text.strip():
        return None, None

    clean, has_password, password_required = _strip_password(normalize_query(user_text), password)

    stripped = _PREFIX_PATTERN.sub("", clean).strip()
    if not stripped:
        return None, None

    matched_cmd = None
    # 1. Shutdown command
    if _SHUTDOWN_PATTERN.match(stripped):
        matched_cmd = COMMAND_SHUTDOWN
    # 2. Mute command
    elif _MUTE_PATTERN.match(stripped):
        matched_cmd = COMMAND_MUTE
    # Button mode switch and query
    elif button := _BUTTON_MODE_SET_PATTERN.match(stripped):
        mode = button.group("mode") or button.group("value") or button.group("target")
        matched_cmd = COMMAND_BUTTON_SIMPLE if mode.lower() == "simple" else COMMAND_BUTTON_ADVANCED
    elif _BUTTON_MODE_QUERY_PATTERN.match(stripped):
        matched_cmd = COMMAND_BUTTON_QUERY
    # 3. Mode query command (evaluated before mode-setting to prevent 'are you offline' matching 'offline')
    elif _MODE_QUERY_PATTERN.match(stripped):
        matched_cmd = COMMAND_MODE_QUERY
    # 3. Voice model query command
    elif _VOICE_QUERY_PATTERN.match(stripped):
        matched_cmd = COMMAND_VOICE_QUERY
    # 4. Dialogue engine query command
    elif _ENGINE_QUERY_PATTERN.match(stripped):
        matched_cmd = COMMAND_ENGINE_QUERY
    # 5. Fallback query command
    elif _FALLBACK_QUERY_PATTERN.match(stripped):
        matched_cmd = COMMAND_FALLBACK_QUERY
    # 6. Fallback enable command
    elif _FALLBACK_ENABLE_PATTERN.match(stripped):
        matched_cmd = COMMAND_FALLBACK_ENABLE
    # 7. Fallback disable command
    elif _FALLBACK_DISABLE_PATTERN.match(stripped):
        matched_cmd = COMMAND_FALLBACK_DISABLE
    # 8. Switch to offline mode
    elif _MODE_OFFLINE_PATTERN.match(stripped):
        matched_cmd = COMMAND_MODE_OFFLINE
    # 9. Switch to online mode
    elif _MODE_ONLINE_PATTERN.match(stripped):
        matched_cmd = COMMAND_MODE_ONLINE
    # 10. Switch to automatic mode
    elif _MODE_AUTO_PATTERN.match(stripped):
        matched_cmd = COMMAND_MODE_AUTO
    # 11. Volume query or adjustment
    else:
        vol_req = _match_volume_stripped(stripped)
        if vol_req is not None:
            matched_cmd = vol_req.command

    if matched_cmd is None:
        return None, None

    # Check privilege authorization if password is required
    if password_required:
        if matched_cmd in PRIVILEGED_COMMANDS and not has_password:
            return COMMAND_ACCESS_DENIED, matched_cmd

    return matched_cmd, matched_cmd


def match_voice_command(user_text: str, password: Optional[str] = None) -> Optional[str]:
    """Classify transcribed speech as a system voice command.

    Handles offline recognition nuances such as unpunctuated text, phonetic
    word splits ('off line'), and conversational phrasing. Evaluates query
    patterns before mode-setting patterns to avoid ambiguous collisions.

    If a verbal password is provided and not disabled, checks that privileged
    commands (e.g. shutdown, mode switching) include the password.

    Args:
        user_text: Raw or normalized transcribed speech string.
        password: Optional verbal password required for privileged operations.

    Returns:
        One of the COMMAND_* string constants if a command is recognized, or None.
    """
    effective_cmd, _ = match_voice_command_detailed(user_text, password=password)
    return effective_cmd


# Personality switch: "switch to jinglebones", "change personality to grimjaw", "become the christmas skeleton"
_SWITCH_PERSONALITY_PATTERN = re.compile(
    r"^(?:switch|change|swap|turn|become|be|go\s+back)(?:\s+(?:over\s+)?(?:to|into))?\s+(?P<rest>.+)$",
    re.IGNORECASE,
)
_PERSONALITY_WORDS = re.compile(r"\b(?:personality|persona|character)\b", re.IGNORECASE)
_PERSONALITY_FILLER = re.compile(r"\b(?:the|my|a|new|different|another|of|called|named|to|mode)\b", re.IGNORECASE)

# Spoken answers to a confirmation question. A refusal is checked first.
_NO_PATTERN = re.compile(r"\b(?:no|nope|nah|cancel|never\s*mind|don'?t|do\s+not|stop|negative|wait)\b", re.IGNORECASE)
_YES_PATTERN = re.compile(
    r"\b(?:yes|yeah|yep|yup|sure|confirm(?:ed)?|do\s+it|go\s+ahead|affirmative|correct|okay|ok)\b",
    re.IGNORECASE,
)

PERSONALITY_MATCH_CUTOFF = 0.8


class PersonalityRequest(NamedTuple):
    """A spoken request to change personality."""

    personality: Optional[str]  # installed personality name, or None when the spoken name is unknown
    spoken: str  # the name as spoken, after removing filler words
    authorized: bool  # False when a verbal password is required and was not spoken


def _squash(text: str) -> str:
    """Lowercase text and keep only letters and digits, so 'jingle bones' equals 'jinglebones'."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def resolve_spoken_personality(spoken: str, known: Mapping[str, str]) -> Optional[str]:
    """Match a spoken personality name to an installed personality.

    Matches the personality name or its display name ('Jinglebones the Christmas
    Skeleton' also answers to 'jinglebones'), ignoring spaces and case, then allows
    one slightly misheard name when it points to a single personality.

    Args:
        spoken: Name as transcribed from speech.
        known: Mapping of personality name to display name.

    Returns:
        The personality name, or None when nothing (or more than one personality) matches.
    """
    target = _squash(spoken)
    if not target:
        return None
    keys = {}
    for name, display in known.items():
        for label in (name, display, display.split(" the ")[0]):
            squashed = _squash(label)
            if squashed:
                keys.setdefault(squashed, name)
    if target in keys:
        return keys[target]
    close = difflib.get_close_matches(target, list(keys), n=3, cutoff=PERSONALITY_MATCH_CUTOFF)
    owners = {keys[key] for key in close}
    return owners.pop() if len(owners) == 1 else None


def match_personality_request(
    user_text: str,
    known: Union[Mapping[str, str], Callable[[], Mapping[str, str]]],
    password: Optional[str] = None,
) -> Optional[PersonalityRequest]:
    """Recognize a spoken request to switch personality.

    A phrase such as 'switch to jinglebones' is a request when the name matches an
    installed personality. A phrase that says 'personality', 'persona' or 'character' is
    a request even when the name is unknown, so the visitor hears that it was not understood.

    Args:
        user_text: Transcribed speech.
        known: Mapping of installed personality name to display name, or a function returning it
            (called only when the speech looks like a switch request).
        password: Configured verbal password, or None for no password.

    Returns:
        The request, or None when the speech is not a personality switch.
    """
    if not user_text or not user_text.strip():
        return None
    clean, has_password, password_required = _strip_password(normalize_query(user_text), password)
    stripped = _PREFIX_PATTERN.sub("", clean).strip()
    match = _SWITCH_PERSONALITY_PATTERN.match(stripped)
    if not match:
        return None
    rest = match.group("rest")
    explicit = bool(_PERSONALITY_WORDS.search(rest))
    spoken = re.sub(r"\s+", " ", _PERSONALITY_FILLER.sub(" ", _PERSONALITY_WORDS.sub(" ", rest))).strip()
    personality = resolve_spoken_personality(spoken, known() if callable(known) else known)
    if personality is None and not explicit:
        return None
    return PersonalityRequest(personality, spoken, has_password or not password_required)


def confirmation_answer(user_text: str) -> Optional[bool]:
    """Interpret a spoken answer to a yes-or-no question.

    Args:
        user_text: Transcribed speech.

    Returns:
        True for yes, False for no, None when the speech is neither.
    """
    clean = normalize_query(user_text or "")
    if _NO_PATTERN.search(clean):
        return False
    if _YES_PATTERN.search(clean):
        return True
    return None
