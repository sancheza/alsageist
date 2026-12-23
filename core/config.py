"""core/config.py - Command-line configuration and argument parsing for AlsaGeist.

Defines all CLI flags, environment variable fallbacks, and parameter bounds
for the autonomous conversational display engine.
"""

import argparse
import os
import sys
from typing import List, Optional

from core import button_mode
from core.env_utils import env_bool, env_float, env_int

VERSION = "1.2.0"


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser for AlsaGeist.

    Returns:
        Configured argparse.ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        description="AlsaGeist: Autonomous Voice-Driven Conversational Display Engine."
    )
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=f"%(prog)s {VERSION}",
    )
    env_llm_fallback = env_bool("LLM_FALLBACK", False)
    parser.add_argument(
        "--llm-fallback",
        action="store_true",
        default=env_llm_fallback,
        help="Fetch custom LLM response for indeterminate prompts instead of generic canned response (default: $LLM_FALLBACK or false).",
    )
    parser.add_argument(
        "--no-llm-fallback",
        action="store_false",
        dest="llm_fallback",
        help="Disable LLM fallback for indeterminate prompts.",
    )
    parser.add_argument(
        "--engine",
        choices=["intent", "llm"],
        default=(os.environ.get("ENGINE", "").strip() or "intent").lower(),
        help="Dialogue engine: 'intent' (fast offline banter engine) or 'llm' (neural LLM). (default: $ENGINE or intent)",
    )
    parser.add_argument(
        "--personality",
        default=os.environ.get("PERSONALITY", "").strip() or "grimjaw",
        help="Personality profile identifier or JSON path (default: $PERSONALITY or grimjaw).",
    )
    parser.add_argument(
        "--model-path",
        default=os.environ.get("MODEL_PATH", "").strip() or None,
        help="Path to Piper ONNX model file (default: $MODEL_PATH or resolved from personality profile).",
    )
    parser.add_argument(
        "--input-device",
        default=None,
        help="Optional input audio hardware device name or index.",
    )
    parser.add_argument(
        "--output-device",
        default=None,
        help="Optional output audio hardware device name or index.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=env_float("VAD_THRESHOLD", 0.0035),
        help="Minimum audio RMS energy threshold for speech detection (default: 0.0035 or $VAD_THRESHOLD). Increase if false-triggering in loud rooms.",
    )
    parser.add_argument(
        "--volume",
        type=float,
        default=env_float("VOLUME", 0.5),
        help="Playback audio output volume multiplier between 0.0 and 1.0 (default: 0.5 or $VOLUME).",
    )
    parser.add_argument(
        "--mic-gain",
        type=float,
        default=env_float("MIC_GAIN", 1.5),
        help="Microphone digital input gain multiplier (default: 1.5 or $MIC_GAIN).",
    )
    parser.add_argument(
        "--min-speech-sec",
        type=float,
        default=env_float("MIN_SPEECH_SEC", 0.15),
        help="Minimum sustained speech duration in seconds required to accept an utterance (default: 0.15s or $MIN_SPEECH_SEC).",
    )
    parser.add_argument(
        "--silence-timeout",
        type=float,
        default=env_float("SILENCE_TIMEOUT", 0.9),
        help="Trailing silence in seconds required before speech is considered finished (default: 0.9s or $SILENCE_TIMEOUT).",
    )
    parser.add_argument(
        "--vad-multiplier",
        type=float,
        default=env_float("VAD_MULTIPLIER", 2.2),
        help="Speech must exceed the ambient noise floor by this factor (default: 2.2 or $VAD_MULTIPLIER).",
    )
    parser.add_argument(
        "--tempo",
        type=float,
        default=env_float("TEMPO", None),
        help="Piper phoneme length scale / tempo (default: from personality profile or 1.15).",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=env_float("NOISE", None),
        help="Piper generator noise level (default: from personality profile or 0.85).",
    )
    parser.add_argument(
        "--led-pin",
        type=int,
        default=env_int("LED_PIN", 25),
        help="Raspberry Pi GPIO pin number for status LED (default: 25 or $LED_PIN).",
    )
    parser.add_argument(
        "--button-pin",
        type=int,
        default=env_int("BUTTON_PIN", 23),
        help="Raspberry Pi GPIO pin number for push button (default: 23 or $BUTTON_PIN).",
    )
    env_button_mode = os.environ.get("BUTTON_MODE", "").strip().lower() or button_mode.DEFAULT_MODE
    if env_button_mode not in button_mode.MODES:
        print(f"Warning: BUTTON_MODE='{env_button_mode}' is not 'simple' or 'advanced'; using '{button_mode.DEFAULT_MODE}'.")
        env_button_mode = button_mode.DEFAULT_MODE
    parser.add_argument(
        "--button-mode",
        choices=list(button_mode.MODES),
        default=env_button_mode,
        help="'simple' (every press mutes or unmutes) or 'advanced' (volume, sleep and power-off) (default: $BUTTON_MODE or simple).",
    )
    parser.add_argument(
        "--button-hold-sec",
        type=float,
        default=env_float("BUTTON_HOLD_SEC", 5.0),
        help="Push button hold duration in seconds to trigger sleep mode (default: 5.0s or $BUTTON_HOLD_SEC).",
    )
    parser.add_argument(
        "--button-shutdown-sec",
        type=float,
        default=env_float("BUTTON_SHUTDOWN_SEC", 10.0),
        help="Push button long-hold duration in seconds to trigger system shutdown (default: 10.0s or $BUTTON_SHUTDOWN_SEC).",
    )
    parser.add_argument(
        "--no-greeting",
        action="store_true",
        help="Disable spoken greeting announcement upon startup.",
    )
    parser.add_argument(
        "--verbose-boot",
        action=argparse.BooleanOptionalAction,
        default=env_bool("VERBOSE_BOOT_ANNOUNCEMENT", True),
        help="Enable or disable detailed diagnostic startup announcement (default: true or $VERBOSE_BOOT_ANNOUNCEMENT).",
    )
    parser.add_argument(
        "--voice-command-password",
        default=os.environ.get("VOICE_COMMAND_PASSWORD", "").strip() or "alsageist",
        help="Verbal password required for privileged voice commands (default: 'alsageist' or $VOICE_COMMAND_PASSWORD). Set to 'none' to disable.",
    )
    return parser


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        args: Optional list of argument strings (defaults to sys.argv[1:]).

    Returns:
        Parsed arguments namespace.
    """
    parser = build_arg_parser()
    parsed = parser.parse_args(args)
    # Personality and volume named on the command line are never replaced by remembered state.
    argv = sys.argv[1:] if args is None else args
    parsed.personality_from_cli = any(a == "--personality" or a.startswith("--personality=") for a in argv)
    parsed.volume_from_cli = any(a == "--volume" or a.startswith("--volume=") for a in argv)
    parsed.button_mode_from_cli = any(a == "--button-mode" or a.startswith("--button-mode=") for a in argv)
    return parsed
