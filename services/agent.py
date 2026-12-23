"""Autonomous conversational agent orchestrator.

Owns the subsystem lifecycle (audio, VAD, STT, dialogue, TTS, LED, control server)
and exposes a thread-safe control API used by the button handlers and the IPC
control server. Entry points (main.py) only parse arguments and call start().
"""

import argparse
import os
import random
import re
import threading
import time
from typing import Optional, Tuple

from core import (
    button_mode,
    music_box,
    personality_state,
    song_cache,
    song_library,
    stop_listener,
    system_utils,
    voice_commands,
    voice_config,
    volume_state,
    wifi_manager,
)
from core.audio_io import AudioIO
from core.config import VERSION
from core.control_server import ControlServer
from core.dialogue_interface import DialogueEngine
from core.env_utils import env_bool, env_float
from core.intent_builder import (
    DEFAULT_ANNOUNCEMENTS,
    DEFAULT_GREETING_TEMPLATE,
    PersonalityProfile,
    list_personalities,
    load_personality,
)
from core.led_controller import LEDState, create_led_controller
from core.logger import InteractionLogger
from core.power_monitor import (
    UNDER_VOLTAGE_NOW,
    PowerMonitor,
    read_status as read_power_status,
    read_undervoltage_alarm,
)
from core.utterance_filter import classify_utterance
from core.vad import VoiceActivityDetector
from services.basic_info_service import INTENT_TIME, INTENT_WEATHER, BasicInfoService, safe_format
from services.intent_service import PersonaIntentEngine
from services.llm_service import ConversationalLLMService
from services.network_monitor import NetworkMonitor
from services.stt_service import SpeechToTextService
from services.tts_service import PiperTTSService

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IDLE_RESET_SEC = 10.0  # silence after which the next visitor starts a fresh conversation
LOW_POWER_QUIET_SEC = 10.0  # no spoken low-power line within this time of a conversation
SONG_STOP_WAIT_SEC = 2.0  # longest wait for the music to stop (shorter than the control command timeout)
SONG_GAP_SEC = 1.5  # silence between songs when several play in a row
PERSONALITY_ANSWER_WINDOW_SEC = 25.0  # time allowed to give the password or answer yes or no
# One-off answers (live data and LLM replies): their audio is not cached, so they do not fill
# the memory and SD-card caches or push the pre-warmed profile lines out of them.
UNCACHED_INTENTS = (INTENT_TIME, INTENT_WEATHER, "llm_generated", "llm_fallback_custom")
# Intents the rule engine returns when no rule matched; the LLM fallback answers these.
UNRECOGNIZED_INTENTS = ("fallback_unrecognized", "costume_inquiry", "lingerer_escalation")
TURN_DEADLINE_SEC = 30.0  # STT may take 22 s when every cloud backend is tried
ERROR_PAUSE_SEC = 1.0
LOOP_ERROR_PAUSE_SEC = 1.0
MAX_ADAPTED_NOISE_FLOOR = 0.02
DEFAULT_LOW_POWER_LINE = "My power supply is too weak. Please check the power adapter."


class AlsaGeistAgent:
    """Autonomous conversational agent orchestrator."""

    # Song state. These are replaced, never changed in place, so a shared default is safe.
    _song_active = False
    _song_listener = None
    _song_thread = None
    _song_stop_requested = False
    _song_title = ""
    _last_song_id = None
    _pending_songs = None

    _button_mode = button_mode.DEFAULT_MODE
    _button_mode_state_file = None

    def __init__(self, args: argparse.Namespace) -> None:
        """Initialize all subsystems.

        Args:
            args: Command line arguments.
        """
        self.args = args
        self.running = False
        self._stopped = False
        self.is_disabled = False
        self.is_initializing = True
        self.start_time = time.time()
        self._state_lock = threading.RLock()
        self._audio_lock = threading.RLock()
        self._switch_lock = threading.Lock()
        self._playback_generation = 0
        self._mic_lock = threading.Lock()  # guards only the short mute/unmute decisions, never playback
        self._user_muted = False  # set by the mute command; playback never unmutes over it
        self._last_activity_time = time.time()
        self._idle_reset_done = False
        self._consecutive_filtered_turns = 0
        self._pending_privileged_command = None
        self._pending_personality = None  # (stage, personality name, timestamp) while a switch awaits an answer
        self._pending_songs = None  # songs to start once the spoken introduction has finished
        self._song_active = False  # a song is playing; the microphone listens for a stop word instead of speech
        self._song_listener = None
        self._song_thread = None
        self._song_stop_requested = False
        self._song_title = ""
        self._last_song_id = None
        self._personality_state_file = personality_state.default_state_path(REPO_ROOT)
        self._volume_state_file = volume_state.default_state_path(REPO_ROOT)

        self._button_mode_state_file = button_mode.default_state_path(REPO_ROOT)
        self._button_mode = self._startup_button_mode(args)

        personality = self._startup_personality(args)
        self.profile: Optional[PersonalityProfile] = self._load_profile(personality)

        # Start control server immediately so socket is available during model loading
        self.control_server = ControlServer(agent=self)
        try:
            self.control_server.start()
        except Exception as exc:
            print(f"Warning: Could not start control server early: {exc}")

        try:
            print(f"Initializing AlsaGeist subsystems (Dialogue Engine: {args.engine.upper()})...")

            self.led = create_led_controller(
                verbose=True,
                led_pin=getattr(args, "led_pin", None),
                button_pin=getattr(args, "button_pin", None),
                hold_time_sec=getattr(args, "button_hold_sec", None),
                long_hold_time_sec=getattr(args, "button_shutdown_sec", None),
            )
            self.audio = self._build_audio()
            self.vad = self._build_vad()
            self.stt = self._build_stt()

            self.llm_fallback_enabled = getattr(args, "llm_fallback", False)
            self.voice_command_password = (
                getattr(args, "voice_command_password", None)
                if getattr(args, "voice_command_password", None) is not None
                else os.environ.get("VOICE_COMMAND_PASSWORD", "alsageist")
            )
            self.dialogue_engine, self.llm_fallback_service = self._build_dialogue(self.profile, personality)
            self.tts = self._build_tts(self.profile)

            log_dir = os.environ.get("LOG_DIR", "").strip() or os.path.join(REPO_ROOT, "logs")
            self.logger = InteractionLogger.from_env(log_dir=log_dir, persona_name=self.persona_name)
            self.basic_info = BasicInfoService(profile=self.profile)

            self.network = NetworkMonitor(probe=lambda: self._check_internet())
            self.network.start_probe()

            self._wire_button()

            monitor_enabled = env_bool("LOW_POWER_MONITOR", True)
            announce_enabled = env_bool("LOW_POWER_ANNOUNCE", True)
            self.power_monitor: Optional[PowerMonitor] = (
                PowerMonitor.from_env(announce=self._announce_low_power if announce_enabled else None)
                if monitor_enabled
                else None
            )
        except Exception:
            self.control_server.stop()
            raise

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    def _startup_personality(self, args: argparse.Namespace) -> str:
        """Choose the personality to start with.

        Order: a personality named on the command line, then the one remembered from the
        last switch (when its profile and voice are installed), then $PERSONALITY or grimjaw.

        Args:
            args: Parsed command-line arguments.

        Returns:
            Personality name or JSON path.
        """
        requested = getattr(args, "personality", "grimjaw")
        if getattr(args, "personality_from_cli", False):
            return requested
        saved = personality_state.load(self._personality_state_file)
        if not saved or saved == requested:
            return requested
        profile = self._load_profile(saved)
        voice_path = (
            voice_config.resolve_agent_voice_config(
                profile=profile,
                model_path=getattr(args, "model_path", None) or os.environ.get("MODEL_PATH"),
                repo_root=REPO_ROOT,
            )[0]
            if profile
            else None
        )
        if voice_path and os.path.isfile(voice_path):
            print(f"Starting as the remembered personality '{saved}' (instead of '{requested}').")
            return saved
        print(f"Warning: remembered personality '{saved}' is not usable (profile or voice missing); using '{requested}'.")
        return requested

    def _remember_personality(self, name_or_path: str) -> None:
        """Save the active personality so the next start uses it. A failure is reported, not raised."""
        path = getattr(self, "_personality_state_file", None)
        if not path or not personality_state.is_saveable(name_or_path):
            return
        try:
            personality_state.save(path, name_or_path)
        except (OSError, ValueError) as exc:
            print(f"Warning: could not remember the personality '{name_or_path}': {exc}")

    @staticmethod
    def _load_profile(name_or_path: str, strict: bool = False) -> Optional[PersonalityProfile]:
        """Load a personality profile.

        Args:
            name_or_path: Personality name or JSON path.
            strict: If True, raise when the profile cannot be loaded.

        Returns:
            The loaded profile, or None when loading fails and strict is False.

        Raises:
            FileNotFoundError: If strict and the profile file does not exist.
        """
        try:
            return load_personality(name_or_path)
        except Exception as exc:
            if strict:
                raise
            print(f"Warning: Could not load personality '{name_or_path}': {exc}")
            return None

    def _startup_volume(self, args: argparse.Namespace) -> float:
        """Choose the playback volume to start with.

        Order: ``--volume`` on the command line, then the volume remembered from the
        last runtime change, then ``$VOLUME`` or ``0.5``.

        Args:
            args: Parsed command-line arguments.

        Returns:
            Volume ratio between 0.0 and 1.0.
        """
        requested = round(min(1.0, max(0.0, float(getattr(args, "volume", 0.5)))), 2)
        if getattr(args, "volume_from_cli", False):
            return requested
        path = getattr(self, "_volume_state_file", None)
        saved = volume_state.load(path) if path else None
        if saved is not None:
            return saved
        return requested

    def _remember_volume(self, volume: float) -> None:
        """Save the active volume so the next start uses it. A failure is reported, not raised."""
        path = getattr(self, "_volume_state_file", None)
        if not path:
            return
        try:
            volume_state.save(path, volume)
        except (OSError, ValueError) as exc:
            print(f"Warning: could not remember volume '{volume}': {exc}")

    def _startup_button_mode(self, args: argparse.Namespace) -> str:
        """Choose the button mode to start with.

        Order: ``--button-mode`` on the command line, then the mode chosen at run time
        (while BUTTON_MODE is unchanged since), then ``$BUTTON_MODE`` or simple.

        Args:
            args: Parsed command-line arguments.

        Returns:
            'simple' or 'advanced'.
        """
        configured = getattr(args, "button_mode", button_mode.DEFAULT_MODE)
        if getattr(args, "button_mode_from_cli", False):
            return configured
        return button_mode.resolve(self._button_mode_state_file, configured)

    def _wire_button(self) -> None:
        """Register the button callbacks of the active button mode."""
        hold_time_sec = getattr(self.args, "button_hold_sec", 5.0)
        long_hold_time_sec = getattr(self.args, "button_shutdown_sec", 10.0)
        if self._button_mode == button_mode.SIMPLE:
            # No hold callbacks, so a press of any length mutes or unmutes
            on_press, on_hold, on_long_hold = self._on_button_toggle_mute, None, None
        else:
            # With button shutdown disabled the long hold is not registered, so a long press
            # still acts as the sleep/wake hold instead of being swallowed
            on_press, on_hold = self._on_button_press, self._on_button_hold
            on_long_hold = self._on_button_long_hold if env_bool("BUTTON_SHUTDOWN_ENABLED", True) else None
        self.led.set_button_callbacks(
            on_press=on_press,
            on_hold=on_hold,
            on_long_hold=on_long_hold,
            hold_time_sec=hold_time_sec,
            long_hold_time_sec=long_hold_time_sec,
        )

    def _build_audio(self) -> AudioIO:
        """Create the in-memory audio I/O manager."""
        return AudioIO(
            sample_rate=16000,
            channels=1,
            block_size=480,  # 30ms frames
            device_input=self.args.input_device,
            device_output=self.args.output_device,
            volume=self._startup_volume(self.args),
            mic_gain=self.args.mic_gain,
        )

    def _build_vad(self) -> VoiceActivityDetector:
        """Create the voice activity detector (tuned for ambient noise rejection)."""
        return VoiceActivityDetector(
            sample_rate=16000,
            frame_duration_ms=30,
            energy_threshold_multiplier=getattr(self.args, "vad_multiplier", 2.2),
            min_speech_frames=3,
            silence_timeout_sec=self.args.silence_timeout,
            min_energy_threshold=self.args.threshold,
            min_active_speech_sec=self.args.min_speech_sec,
        )

    @staticmethod
    def _build_stt() -> SpeechToTextService:
        """Create the speech-to-text service, exiting with guidance when unconfigured."""
        try:
            return SpeechToTextService(sample_rate=16000)
        except ValueError as exc:
            raise SystemExit(
                f"\n[STT Configuration Error] {exc}\n"
                "Please configure GROQ_API_KEY or GEMINI_API_KEY in your .env file,\n"
                "or place a Vosk offline speech model in models/vosk-model-small-en-us-0.15\n"
            ) from exc

    def _build_dialogue(
        self,
        profile: Optional[PersonalityProfile],
        personality: str,
    ) -> Tuple[DialogueEngine, Optional[ConversationalLLMService]]:
        """Create the dialogue engine and optional LLM fallback for a persona.

        Args:
            profile: Loaded personality profile, or None.
            personality: Personality name or path, used when no profile is loaded.

        Returns:
            Tuple of (dialogue engine, LLM fallback service or None).
        """
        if self.args.engine != "intent":
            try:
                return self._build_llm(profile), None
            except ValueError as exc:
                raise SystemExit(
                    f"\n[Dialogue Engine Configuration Error] {exc}\n"
                    "Please configure GROQ_API_KEY or GEMINI_API_KEY in your .env file to use --engine llm.\n"
                ) from exc

        engine = PersonaIntentEngine(personality_name_or_path=profile or personality)
        fallback = None
        if self.llm_fallback_enabled:
            try:
                fallback = self._build_llm(getattr(engine, "profile", None) or profile)
                print("  [LLM Fallback]: Active for indeterminate prompts.")
            except Exception as exc:
                print(f"  [LLM Fallback Warning]: Could not initialize LLM service: {exc}. Generic fallback will be used.")
        return engine, fallback

    @staticmethod
    def _build_llm(profile: Optional[PersonalityProfile]) -> ConversationalLLMService:
        """Create an LLM dialogue service whose system prompt matches the persona.

        Args:
            profile: Personality profile supplying the prompt, or None for the default prompt.

        Returns:
            Configured ConversationalLLMService.
        """
        if profile:
            # In-character canned lines for when every backend fails (an explicit env override wins)
            fallback = None
            if profile.fallbacks and not os.environ.get("LLM_FALLBACK_RESPONSE"):
                lines = list(profile.fallbacks)
                fallback = lambda: random.choice(lines)  # noqa: E731
            try:
                return ConversationalLLMService(
                    system_prompt=profile.build_system_prompt(),
                    fallback_response=fallback,
                )
            except ValueError:
                raise  # no API key configured: the default service would fail the same way
            except Exception as exc:
                print(f"Warning: Could not build the persona LLM prompt ({exc}); using the default prompt.")
        return ConversationalLLMService()

    def _tts_settings(self, profile: Optional[PersonalityProfile]) -> Tuple[str, float, float]:
        """Resolve the voice model path, tempo and noise for a persona.

        Command-line values take precedence over profile voice settings.

        Args:
            profile: Personality profile supplying voice and voice_settings, or None.

        Returns:
            Tuple of (model_path, tempo, noise).
        """
        return voice_config.resolve_agent_voice_config(
            profile=profile,
            model_path=self.args.model_path or os.environ.get("MODEL_PATH"),
            tempo=self.args.tempo,
            noise=self.args.noise,
            repo_root=REPO_ROOT,
        )

    def _build_tts(self, profile: Optional[PersonalityProfile]) -> PiperTTSService:
        """Create the Piper TTS service for a persona's voice and voice settings.

        Args:
            profile: Personality profile supplying voice and voice_settings, or None.

        Returns:
            Configured PiperTTSService.
        """
        model_path, tempo, noise = self._tts_settings(profile)
        return PiperTTSService(
            model_path=model_path,
            length_scale=tempo,
            noise_scale=noise,
            speaker_id=voice_config.resolve_speaker_id(profile),
        )

    @staticmethod
    def _check_internet(timeout: float = 2.5) -> bool:
        """Check if external internet connectivity is available."""
        return system_utils.check_internet_connectivity(timeout=timeout)

    # ------------------------------------------------------------------
    # Persona accessors
    # ------------------------------------------------------------------

    @property
    def is_online(self) -> bool:
        """Return True while the agent treats the network as reachable."""
        return self.network.is_online

    @is_online.setter
    def is_online(self, online: bool) -> None:
        self.network.is_online = online

    @property
    def active_profile(self) -> Optional[PersonalityProfile]:
        """Return the profile of the active dialogue engine, else the loaded profile."""
        for candidate in (getattr(self.dialogue_engine, "profile", None), self.profile):
            if isinstance(candidate, PersonalityProfile):
                return candidate
        return None

    @property
    def persona_name(self) -> str:
        """Return the active persona's display name."""
        profile = self.active_profile
        if profile:
            return profile.display_name
        return getattr(self.args, "personality", "AlsaGeist")

    def _announcement(self, key: str) -> str:
        """Return a system announcement for the active persona (profile text, else the shared default)."""
        profile = self.active_profile
        return profile.announcement(key) if profile else DEFAULT_ANNOUNCEMENTS[key]

    def _handle_wifi_startup_fallback(self) -> bool:
        """Attempt to connect to fallback Wi-Fi networks if offline at startup.

        Returns:
            True if connection to a fallback Wi-Fi network succeeded, False otherwise.
        """
        fallback_str = os.environ.get("WIFI_FALLBACK_NETWORKS", "")
        connected = wifi_manager.manage_wifi_startup_fallback(
            speak_fn=lambda text: self.speak(text, blocking=True, cooldown_sec=0.2),
            announcement_fn=self._announcement,
            fallback_env_str=fallback_str,
            is_online_fn=self._check_internet,
        )
        if connected:
            self.is_online = True
            return True
        return False

    def _announce_low_power(self, status) -> bool:
        """Say an in-character line about the weak power supply, if nobody is talking to the agent.

        Called by the power monitor while the supply is under-voltage. It declines (returns
        False, so the monitor tries again at its next check) during or just after a conversation
        and while the agent is asleep.

        Args:
            status: The PowerStatus that triggered the call.

        Returns:
            True if the line was spoken.
        """
        if self.is_disabled or time.time() - self._last_activity_time < LOW_POWER_QUIET_SEC:
            return False
        profile = self.active_profile
        lines = list(profile.low_power_lines) if profile and profile.low_power_lines else [DEFAULT_LOW_POWER_LINE]
        line = random.choice(lines)
        print(f"{self.persona_name} (low power): \"{line}\"")
        return self.speak(line, blocking=True)

    # ------------------------------------------------------------------
    # Control API (thread-safe; used by button handlers and the IPC server)
    # ------------------------------------------------------------------

    @property
    def volume(self) -> float:
        """Return the playback volume (0.0 to 1.0)."""
        return self.audio.volume

    def set_volume(self, volume: float, persist: bool = True) -> float:
        """Set the playback volume.

        Args:
            volume: Requested volume; values outside 0.0 to 1.0 are clamped.
            persist: Whether to save the volume to disk for subsequent restarts.

        Returns:
            The volume that was applied.
        """
        applied = round(min(1.0, max(0.0, float(volume))), 2)
        self.audio.volume = applied
        if persist:
            self._remember_volume(applied)
        return applied

    @property
    def engine_name(self) -> str:
        """Return the dialogue engine name ('intent' or 'llm')."""
        return self.args.engine

    @property
    def mic_muted(self) -> bool:
        """Return True while microphone capture is muted."""
        return self.audio.is_muted

    @property
    def user_muted(self) -> bool:
        """Return True if microphone capture was explicitly muted by the user."""
        return self._user_muted

    @property
    def mic_state(self) -> str:
        """Return a descriptive label for the current microphone state."""
        if getattr(self, "is_initializing", False):
            return "INITIALIZING"
        if self.is_disabled:
            return "MUTED (Sleep Mode)"
        if self._user_muted:
            return "MUTED (User)"
        if self.audio.is_muted:
            return "MUTED (Speaking)"
        return "UNMUTED (Capturing)"

    @property
    def led_state_name(self) -> str:
        """Return the current LED state name, or UNKNOWN."""
        state = getattr(self.led, "current_state", None)
        return getattr(state, "name", "UNKNOWN") if state is not None else "UNKNOWN"

    @property
    def button_mode(self) -> str:
        """Return the active button mode ('simple' or 'advanced')."""
        return self._button_mode

    def set_button_mode(self, mode: str) -> str:
        """Switch the button mode and remember it across restarts.

        Args:
            mode: 'simple' or 'advanced'.

        Returns:
            The mode that is now active.

        Raises:
            ValueError: If mode is not a button mode.
        """
        mode = str(mode).strip().lower()
        if mode not in button_mode.MODES:
            raise ValueError(f"Invalid button mode '{mode}'. Use 'simple' or 'advanced'.")
        with self._state_lock:
            self._button_mode = mode
            self._wire_button()
            if self._user_muted and not self.is_disabled:
                self.led.set_state(self._idle_led_state())
        if self._button_mode_state_file:
            configured = getattr(self.args, "button_mode", button_mode.DEFAULT_MODE)
            try:
                button_mode.save(self._button_mode_state_file, mode, configured)
            except (OSError, ValueError) as exc:
                print(f"Warning: could not remember the button mode '{mode}': {exc}")
        return mode

    def _idle_led_state(self) -> LEDState:
        """Return the resting LED state: off while muted in simple button mode, else idle."""
        if self._user_muted and self._button_mode == button_mode.SIMPLE:
            return LEDState.OFF
        return LEDState.IDLE

    def set_mic_muted(self, muted: bool) -> None:
        """Mute or unmute microphone capture.

        A mute set here stays in force through speech playback and sleep/wake until unmuted here.
        Music and speech that are playing carry on. Unmuting during speech takes effect when the
        speech ends, so the microphone does not pick up the speaker.
        """
        playing = self._speaker_busy()
        if playing and not muted and self._song_active and self._song_listener is None:
            self._song_listener = self._build_stop_listener(assume_unmuted=True)
        with self._mic_lock:
            self._user_muted = muted
            if muted:
                self.audio.mute_capture()
            elif not self.is_disabled and (not playing or (self._song_active and self._song_listener is not None)):
                self.audio.unmute_capture()
            if not self.is_disabled and self._button_mode == button_mode.SIMPLE:
                self.led.set_state(LEDState.SPEAKING if playing and not muted else self._idle_led_state())

    def _speaker_busy(self) -> bool:
        """Return True while music or speech is playing or about to play."""
        thread = self._song_thread
        if self._song_active or (thread is not None and thread.is_alive()):
            return True
        if not self._audio_lock.acquire(blocking=False):
            return True
        self._audio_lock.release()
        return False

    @property
    def mode_forced(self) -> bool:
        """Return True while the online/offline mode is fixed by a control command."""
        return self.network.mode_forced

    def set_online(self, online: Optional[bool]) -> None:
        """Force the online or offline operating mode, or return to automatic detection.

        A forced mode stays until set_online(None); the periodic connectivity check
        does not change it.

        Args:
            online: True or False to force a mode, None for automatic detection.
        """
        with self._state_lock:
            self.network.set_forced(online)

    def set_llm_fallback(self, enabled: bool) -> bool:
        """Enable or disable dynamic LLM fallback at runtime.

        When enabled, initializes ConversationalLLMService on demand.

        Args:
            enabled: True to enable LLM fallback, False to disable.

        Returns:
            True if fallback is now enabled, False otherwise.

        Raises:
            ValueError: If enabled is requested but neither GROQ_API_KEY nor GEMINI_API_KEY is configured.
        """
        with self._switch_lock:
            if enabled:
                fallback = self.llm_fallback_service or self._build_llm(self.profile)
                with self._state_lock:
                    self.llm_fallback_service = fallback
                    self.llm_fallback_enabled = True
                return True
            else:
                with self._state_lock:
                    self.llm_fallback_enabled = False
                return False

    def disable(self) -> None:
        """Enter sleep mode: stop playback, mute the microphone, turn the LED off."""
        with self._state_lock:
            with self._mic_lock:
                self.is_disabled = True
                self._song_stop_requested = True
                self.audio.mute_capture()
            self.audio.stop_playback()
            self.reset_dialogue()
            self.vad.reset()
            self.led.set_state(LEDState.OFF)

    def enable(self) -> None:
        """Leave sleep mode: unmute the microphone and resume the idle LED."""
        with self._state_lock:
            with self._mic_lock:
                self.is_disabled = False
                if not self._user_muted:
                    self.audio.unmute_capture()
            self.vad.reset()
            self.led.set_state(self._idle_led_state())

    def toggle(self) -> bool:
        """Toggle between sleep and active mode.

        Returns:
            True if the agent is disabled after the toggle.
        """
        with self._state_lock:
            if self.is_disabled:
                self.enable()
            else:
                self.disable()
            return self.is_disabled

    def reset_dialogue(self) -> None:
        """Reset conversational context for the next visitor."""
        self.dialogue_engine.reset_conversation()
        if self.llm_fallback_service is not None:
            self.llm_fallback_service.reset_conversation()

    def switch_personality(self, name_or_path: str) -> PersonalityProfile:
        """Replace the active persona: profile, dialogue engine, LLM prompt, voice and info service.

        Every replacement component is built before any is installed, so a failure
        leaves the running persona unchanged. Building (loading a voice model can take
        tens of seconds on a Raspberry Pi) happens outside the state lock, which is held
        only for the swap, so button and control commands stay responsive. The current
        voice is reused when the new persona resolves to the same model and settings.

        Args:
            name_or_path: Personality name or JSON path.

        Returns:
            The newly active profile.

        Raises:
            FileNotFoundError: If the personality profile cannot be found.
        """
        with self._switch_lock:  # one switch at a time
            profile = self._load_profile(name_or_path, strict=True)
            engine, fallback = self._build_dialogue(profile, name_or_path)
            tts = self._reuse_or_build_tts(profile)
            info = BasicInfoService(
                profile=profile,
                cached_weather=self.basic_info.cached_weather,
                cached_weather_time=self.basic_info.cached_weather_time,
            )

            with self._state_lock:
                self.profile = profile
                self.dialogue_engine = engine
                self.llm_fallback_service = fallback
                self.tts = tts
                self.basic_info = info
                self.logger.persona_name = profile.display_name
            self._remember_personality(name_or_path)
            return profile

    def _reuse_or_build_tts(self, profile: PersonalityProfile) -> PiperTTSService:
        """Return the running TTS when the persona needs the same voice, else build a new one."""
        model_path, tempo, noise = self._tts_settings(profile)
        current = self.tts
        if (
            getattr(current, "model_path", None) == model_path
            and getattr(current, "length_scale", None) == tempo
            and getattr(current, "noise_scale", None) == noise
            and getattr(current, "speaker_id", None) == voice_config.resolve_speaker_id(profile)
        ):
            return current

        # The running voice stays installed until the new one has loaded, so a failed load
        # (missing model file, out of memory) leaves the agent able to speak.
        return self._build_tts(profile)

    def request_shutdown(self) -> None:
        """Announce power-off and shut down the host, without blocking the caller.

        An explicit control command always acts; BUTTON_SHUTDOWN_ENABLED limits only the button.
        """
        threading.Thread(target=self._power_off_host, daemon=True, name="AlsaGeist-Shutdown").start()

    # ------------------------------------------------------------------
    # Speech output
    # ------------------------------------------------------------------

    def _play_speech_audio(
        self,
        audio_data,
        sample_rate: int,
        blocking: bool = True,
        cooldown_sec: float = 0.25,
        force: bool = False,
    ) -> None:
        """Play synthesized audio while muting capture and managing LED state.

        Only one caller plays at a time. The trailing cooldown runs outside the audio
        lock so other callers are not held up by it. The caller that started the most
        recent playback is the one that unmutes the microphone, so a clip that starts
        during another's cooldown is never cut off by an early unmute. The mute and
        unmute decisions share a short lock so they cannot interleave.

        Args:
            audio_data: Synthesized audio PCM or numpy buffer.
            sample_rate: Sample rate in Hz.
            blocking: Whether audio playback should block execution.
            cooldown_sec: Trailing pause in seconds to allow room resonance to dissipate.
            force: Play even while the agent is disabled (the power-off announcement).
        """
        if self.is_disabled and not force:
            return
        if not blocking:
            threading.Thread(
                target=self._play_speech_audio,
                args=(audio_data, sample_rate),
                kwargs={"blocking": True, "cooldown_sec": cooldown_sec},
                daemon=True,
                name="AlsaGeist-SpeechPlayback",
            ).start()
            return
        generation = -1
        try:
            with self._audio_lock:
                with self._mic_lock:
                    self._playback_generation += 1
                    generation = self._playback_generation
                    self.led.set_state(LEDState.SPEAKING)
                    self.audio.mute_capture()
                self.audio.play_audio(audio_data, sample_rate=sample_rate, blocking=True)
        finally:
            if generation >= 0:
                if cooldown_sec > 0:
                    time.sleep(cooldown_sec)
                with self._mic_lock:
                    if generation == self._playback_generation and not self.is_disabled:
                        if not self._user_muted:
                            self.audio.unmute_capture()
                        self.vad.reset()
                        self.led.set_state(self._idle_led_state())

    def speak(
        self,
        text: str,
        blocking: bool = True,
        cooldown_sec: float = 0.25,
    ) -> bool:
        """Synthesize and play speech text.

        Args:
            text: Plain-text string to speak.
            blocking: Whether audio playback should block execution.
            cooldown_sec: Trailing pause in seconds.

        Returns:
            True if synthesis and playback succeeded, False otherwise (including when disabled).
        """
        if self.is_disabled:
            return False
        try:
            audio_data, sample_rate = self.tts.synthesize(text)
            self._play_speech_audio(audio_data, sample_rate, blocking=blocking, cooldown_sec=cooldown_sec)
            return True
        except Exception as exc:
            print(f"Speech playback error: {exc}")
            return False

    def _announce_mode(self, online: bool) -> None:
        """Announce current online or offline operational mode."""
        if online:
            msg = self._announcement("online_mode")
        else:
            msg = self._announcement("offline_mode")
        print(f"\n{self.persona_name} (network): \"{msg}\"")
        self.speak(msg, blocking=True, cooldown_sec=0.0)

    # ------------------------------------------------------------------
    # Button handlers
    # ------------------------------------------------------------------

    def _on_button_toggle_mute(self) -> None:
        """Handle a simple-mode press: mute or unmute the microphone and say which.

        Music and speech that are playing carry on; the LED alone shows the change then.
        A press while asleep wakes and unmutes.
        """
        muting = not (self.is_disabled or self._user_muted)
        if self.is_disabled:
            self.enable()
        playing = self._speaker_busy()
        if not playing:
            self.reset_dialogue()
        self.set_mic_muted(muting)
        self.vad.reset()
        print(f"\n[BUTTON] Button pressed: microphone {'muted' if muting else 'unmuted'}.")
        if not playing:
            self.speak(self._announcement("muted" if muting else "unmuted"), blocking=True)

    def _on_button_press(self) -> None:
        """Handle arcade button press: cycle volume by 10% and announce new level."""
        if self.is_disabled:
            return

        if self.stop_song(announce=False):
            print("\n[BUTTON] Button pressed: music stopped.")
            return

        current_vol = round(self.audio.volume, 2)
        if current_vol >= 0.99:
            new_vol = 0.0
        else:
            new_vol = min(1.0, round(current_vol + 0.10, 2))

        self.set_volume(new_vol)
        pct = int(round(new_vol * 100))
        print(f"\n[BUTTON] Volume button pressed: {pct}%")

        # Stop ongoing playback, interrupt speech, and state new volume
        self.audio.stop_playback()
        self.reset_dialogue()
        self.vad.reset()

        vol_msg = self._format_volume_announcement(pct)

        # Ensure the volume announcement is audible even when cycled to 0%
        if new_vol <= 0.05:
            self.audio.volume = 0.5
            try:
                self.speak(vol_msg, blocking=True, cooldown_sec=0.0)
            finally:
                self.set_volume(new_vol, persist=False)
        else:
            self.speak(vol_msg, blocking=True, cooldown_sec=0.0)

    def _on_button_hold(self) -> None:
        """Handle 5-second arcade button hold: toggle mute/disabled state."""
        if not self.is_disabled:
            print(f"\n[BUTTON] 5-second hold detected: Disabling and muting {self.persona_name} (Mic & Speaker OFF)...")
        else:
            print("\n[BUTTON] 5-second hold detected: Re-enabling and unmuting display (Normal operation)...")
        self.toggle()

    def _on_button_long_hold(self) -> None:
        """Handle 10-second arcade button hold: announce Powering Off and shutdown the pi."""
        if not env_bool("BUTTON_SHUTDOWN_ENABLED", True):
            print("\n[BUTTON] Long hold detected; button shutdown is disabled (BUTTON_SHUTDOWN_ENABLED=false).")
            return
        print("\n[BUTTON] 10-second hold detected: Announcing shutdown and powering off...")
        self._power_off_host()

    def _power_off_host(self) -> None:
        """Announce power-off, then shut down the host; return to normal operation if that fails."""
        self.audio.stop_playback()
        self.reset_dialogue()
        with self._state_lock:
            with self._mic_lock:
                self.is_disabled = True
                self.audio.mute_capture()
            self.vad.reset()

        # The announcement must be audible, but the visitor's volume setting is kept
        saved_volume = self.audio.volume
        if saved_volume <= 0.05:
            self.audio.volume = 0.5

        try:
            audio_data, sample_rate = self.tts.synthesize(self._announcement("powering_off"))
            self._play_speech_audio(audio_data, sample_rate, blocking=True, cooldown_sec=0.0, force=True)
        except Exception as exc:
            print(f"Shutdown announcement error: {exc}")
        finally:
            self.audio.volume = saved_volume
            self.led.set_state(LEDState.OFF)

        if not system_utils.trigger_host_shutdown():
            print("Shutdown failed: no poweroff method succeeded. Returning to normal operation.")
            self.enable()

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Run the real-time hands-free conversational loop."""
        self.is_initializing = False
        self.running = True
        self.led.start()
        self.audio.start_capture()
        self.led.set_state(LEDState.IDLE)
        self.control_server.start()
        self.network.apply_first_result()
        if not self.is_online:
            self._handle_wifi_startup_fallback()
        if self.is_online:
            self.basic_info.prefetch_weather()
        self._note_activity()

        profile_title = "CONVERSATIONAL DISPLAY"
        voice_desc = "Local ONNX"
        profile = self.active_profile
        if profile:
            profile_title = profile.display_name.upper()
            voice_desc = f"{profile.voice} (Local ONNX)"
        elif getattr(self.args, "model_path", None):
            voice_desc = f"{os.path.basename(self.args.model_path)} (Local ONNX)"

        print("\n" + "=" * 70)
        print(f" ALSA-GEIST [{profile_title}] IS ACTIVE & LISTENING")
        print(f" Engine: {self.args.engine.upper()} | Voice: {voice_desc}")
        print(f" Interaction Logging: Active -> {self.logger.jsonl_path}")
        print(" Speak into your microphone to start a conversation.")
        print(" Press Ctrl+C to stop.")
        print("=" * 70 + "\n")

        # Spoken announcements upon startup
        if not getattr(self.args, "no_greeting", False):
            self._play_startup_greeting()
            if not self.is_online and not getattr(self.args, "verbose_boot", True):
                self._announce_mode(online=False)

        # Start the power monitor last: its first check may speak, and that must come after the
        # greeting and outside the quiet period that follows startup
        self._note_activity()
        if self.power_monitor is not None:
            self.power_monitor.start()

        try:
            while self.running:
                try:
                    self._loop_once()
                except Exception as exc:  # isolation point: one bad turn must not stop the service
                    self._recover_from_loop_error(exc)
        except KeyboardInterrupt:
            print("\nShutting down AlsaGeist...")
        finally:
            self.stop()

    def _loop_once(self) -> None:
        """Run one pass of the main loop: poll the network, read a frame, handle any utterance."""
        if self.is_disabled:
            time.sleep(0.05)
            self._note_activity()
            return

        now = time.time()
        self._poll_network(now)
        self._reset_if_idle(now)

        frame = self.audio.read_frame(timeout=0.05)
        if frame is None:
            return

        if self._song_active:
            self._listen_for_stop(frame)
            return

        _is_speech, completed, utterance = self.vad.process_frame(frame)

        if self.vad.is_speaking:
            self._note_activity()
            if self.led.current_state != LEDState.LISTENING:
                self.led.set_state(LEDState.LISTENING)
        elif self.led.current_state == LEDState.LISTENING and not completed:
            self.led.set_state(LEDState.IDLE)

        if completed and utterance is not None:
            self._note_activity()
            self._handle_utterance(utterance)
            self._note_activity()  # idle time counts from the end of the reply
            if not self.is_disabled:
                self.led.set_state(self._idle_led_state())

    def _recover_from_loop_error(self, exc: Exception) -> None:
        """Report an unexpected error from the main loop and get ready for the next turn."""
        print(f"Unexpected error in main loop: {type(exc).__name__}: {exc}")
        try:
            self.led.set_state(LEDState.ERROR)
            self.audio.drain_input_queue()
            self.vad.reset()
        except Exception as cleanup_exc:  # isolation point: cleanup must not end the loop either
            print(f"  (recovery cleanup failed: {cleanup_exc})")
        time.sleep(LOOP_ERROR_PAUSE_SEC)
        if not self.is_disabled:
            self.led.set_state(self._idle_led_state())

    def _note_activity(self) -> None:
        """Record visitor activity and re-arm the idle conversation reset."""
        self._last_activity_time = time.time()
        self._idle_reset_done = False

    def _reset_if_idle(self, now: float) -> None:
        """Reset the conversation once after IDLE_RESET_SEC without activity.

        Args:
            now: Current time in seconds since the epoch.
        """
        if not self._idle_reset_done and now - self._last_activity_time > IDLE_RESET_SEC:
            self.reset_dialogue()
            self._idle_reset_done = True

    def _check_network_if_cloud_stt_failed(self) -> None:
        """Ask for an immediate connectivity probe when every cloud STT backend just failed.

        The probe, not the error, decides whether to go offline: if only the cloud service
        is down while the network is up, the mode stays online.
        """
        if self.stt.last_cloud_failed is True:
            self._request_network_check()

    def _request_network_check(self) -> None:
        """Make the main loop probe connectivity now instead of waiting for the next interval."""
        self.network.request_check()

    def _poll_network(self, now: float) -> None:
        """Apply a finished connectivity probe, announcing any change, and start the next when due.

        Args:
            now: Current time in seconds since the epoch.
        """
        changed = self.network.poll(now)
        if changed is not None:
            self._announce_mode(online=changed)

    def _filter_utterance(
        self, user_text: Optional[str], audio_rms: float
    ) -> Tuple[bool, str, str]:
        """Check if transcribed user text should be filtered as silence or ambient artifact.

        Args:
            user_text: Transcribed string from STT.
            audio_rms: Root-mean-square energy of the audio segment.

        Returns:
            Tuple of (should_filter, matched_intent, filter_status).
        """
        return classify_utterance(user_text, audio_rms)

    def _execute_voice_command(self, command: str) -> Tuple[str, str]:
        """Execute a matched system voice command and return response text and intent name.

        Args:
            command: Matched voice command identifier from core.voice_commands.

        Returns:
            Tuple of (response_text, matched_intent).
        """
        if command == voice_commands.COMMAND_ACCESS_DENIED:
            return self._announcement("access_denied"), command

        if command == voice_commands.COMMAND_SHUTDOWN:
            return self._announcement("powering_off"), command

        if command == voice_commands.COMMAND_MUTE:
            self.set_mic_muted(True)
            return self._announcement("muted"), command

        if command in (voice_commands.COMMAND_BUTTON_SIMPLE, voice_commands.COMMAND_BUTTON_ADVANCED):
            mode = button_mode.SIMPLE if command == voice_commands.COMMAND_BUTTON_SIMPLE else button_mode.ADVANCED
            self.set_button_mode(mode)
            return self._announcement(f"button_mode_{mode}"), command

        if command == voice_commands.COMMAND_BUTTON_QUERY:
            return self._announcement(f"button_mode_{self.button_mode}"), command

        if command == voice_commands.COMMAND_MODE_OFFLINE:
            self.set_online(False)
            return self._announcement("offline_mode"), command

        if command == voice_commands.COMMAND_MODE_ONLINE:
            self.set_online(True)
            return self._announcement("online_mode"), command

        if command == voice_commands.COMMAND_MODE_AUTO:
            self.set_online(None)
            msg = self._announcement("online_mode") if self.is_online else self._announcement("offline_mode")
            return msg, command

        if command == voice_commands.COMMAND_MODE_QUERY:
            msg = self._announcement("status_online") if self.is_online else self._announcement("status_offline")
            return msg, command

        if command == voice_commands.COMMAND_VOICE_QUERY:
            raw_voice = getattr(self.tts, "model_path", "") or (self.profile.voice if self.profile else "")
            voice_name = os.path.splitext(os.path.basename(raw_voice))[0] if raw_voice else "unknown"
            clean_name = re.sub(r"[_\-]+", " ", voice_name).strip()
            template = self._announcement("voice_model_template") or "My voice model is {model}."
            return template.format(model=clean_name), command

        if command == voice_commands.COMMAND_ENGINE_QUERY:
            engine_type = getattr(self.args, "engine", "intent").lower()
            key = "engine_llm" if engine_type == "llm" else "engine_intent"
            return self._announcement(key), command

        if command == voice_commands.COMMAND_FALLBACK_QUERY:
            msg = self._announcement("fallback_enabled") if self.llm_fallback_enabled else self._announcement("fallback_disabled")
            return msg, command

        if command == voice_commands.COMMAND_FALLBACK_ENABLE:
            try:
                self.set_llm_fallback(True)
                return self._announcement("fallback_enabled"), command
            except Exception as exc:
                print(f"Failed to enable LLM fallback via voice: {exc}")
                return "Could not enable L L M fallback. Check API key configuration.", command

        if command == voice_commands.COMMAND_FALLBACK_DISABLE:
            self.set_llm_fallback(False)
            return self._announcement("fallback_disabled"), command

        return self._announcement("offline_mode"), command

    def _format_volume_announcement(self, percent: int) -> str:
        """Format the spoken volume level using the active profile's template."""
        fallback = f"Volume {percent} percent."
        profile = self.active_profile
        if profile and getattr(profile, "system_announcements", None):
            tmpl = profile.system_announcements.get("volume_template")
            if tmpl:
                return safe_format(tmpl, fallback, percent=percent)
        return fallback

    def _execute_volume_command(self, request: voice_commands.VolumeRequest) -> Tuple[str, str]:
        """Execute a spoken volume query or adjustment and return reply and intent."""
        current_pct = int(round(self.audio.volume * 100))
        if request.command == voice_commands.COMMAND_VOLUME_QUERY:
            return self._format_volume_announcement(current_pct), request.command

        if request.command == voice_commands.COMMAND_VOLUME_SET:
            target_pct = 0 if request.value is None else request.value
        elif request.command == voice_commands.COMMAND_VOLUME_UP:
            step = voice_commands.DEFAULT_VOLUME_STEP_PCT if request.value is None else request.value
            target_pct = min(100, current_pct + step)
        else:
            step = voice_commands.DEFAULT_VOLUME_STEP_PCT if request.value is None else request.value
            target_pct = max(0, current_pct - step)

        applied = self.set_volume(target_pct / 100.0)
        return self._format_volume_announcement(int(round(applied * 100))), request.command

    # ------------------------------------------------------------------
    # Songs
    # ------------------------------------------------------------------

    def playable_songs(self) -> dict:
        """Return the songs the active personality may play, by song id (empty when it has none)."""
        profile = self.active_profile
        if profile is None or not getattr(profile, "songs", None):
            return {}
        return song_library.select_songs(song_library.list_songs(), profile.songs)

    @property
    def song_playing(self) -> bool:
        """Return True while a song is playing."""
        return bool(self._song_active)

    @property
    def song_title(self) -> str:
        """Return the title of the song now playing (empty when none)."""
        return self._song_title if self._song_active else ""

    def _begin_song_request(self, request: "song_library.SongRequest") -> Tuple[str, str]:
        """Answer a spoken request to play music and queue the songs to start after the answer is spoken.

        Args:
            request: The recognized request.

        Returns:
            Tuple of (response_text, matched_intent).
        """
        songs = self.playable_songs()
        if request.play_all:
            queue = song_library.shuffled(songs, first_not=self._last_song_id)
            if not queue:
                return self._announcement("song_unknown"), "system_song_unknown"
            self._pending_songs = queue
            return self._announcement("song_playlist_template").format(count=len(queue)), "system_song_play_all"
        song = request.song
        if song is None and request.random:
            song = song_library.choose_random(songs, avoid=self._last_song_id)
        if song is None:
            return self._announcement("song_unknown"), "system_song_unknown"
        self._pending_songs = [song]
        return self._announcement("song_playing_template").format(title=song.title), "system_song_play"

    def play_song(self, name: Optional[str] = None) -> "music_box.Song":
        """Start a song by name, or any song when no name is given.

        Args:
            name: Song id or title, or None for a random song.

        Returns:
            The song that is starting.

        Raises:
            KeyError: If the personality has no song with that name.
            RuntimeError: If the display is asleep.
        """
        songs = self.playable_songs()
        song = song_library.choose_random(songs, avoid=self._last_song_id) if not name else song_library.resolve_title(name, songs)
        if song is None:
            raise KeyError(f"No song named '{name}'." if name else "No songs are available.")
        self.start_songs([song])
        return song

    def play_all_songs(self) -> list:
        """Start every song the personality has, once each, in random order.

        Returns:
            The songs in the order they will play.

        Raises:
            KeyError: If the personality has no songs.
            RuntimeError: If the display is asleep.
        """
        queue = song_library.shuffled(self.playable_songs(), first_not=self._last_song_id)
        if not queue:
            raise KeyError("No songs are available.")
        self.start_songs(queue)
        return queue

    def start_song(self, song: "music_box.Song") -> None:
        """Play one song in the background, replacing any music already playing."""
        self.start_songs([song])

    def start_songs(self, songs: list) -> None:
        """Play songs one after another in the background, replacing any music already playing.

        Args:
            songs: Songs to play, in order.

        Raises:
            RuntimeError: If the display is asleep.
        """
        if self.is_disabled:
            raise RuntimeError("Display is disabled (sleep mode); enable it first.")
        self.stop_song(announce=False)
        self._song_stop_requested = False
        thread = threading.Thread(target=self._song_worker, args=(list(songs),), daemon=True, name="AlsaGeist-Song")
        self._song_thread = thread
        thread.start()

    def stop_song(self, announce: bool = True) -> bool:
        """Stop the music: the song that is playing and any songs still to come.

        Args:
            announce: Speak a short acknowledgement afterwards.

        Returns:
            True if music was playing or starting.
        """
        thread = self._song_thread
        if not self._song_active and (thread is None or not thread.is_alive()):
            return False
        # The music thread polls this flag, so a stop works even before the sound has started, and it
        # never touches speech that may be playing.
        self._song_stop_requested = True
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=SONG_STOP_WAIT_SEC)
            if thread.is_alive():
                print("Warning: the music did not stop within the expected time.")
        if announce:
            self.speak(self._announcement("song_stopped"), blocking=False)
        return True

    def _build_stop_listener(self, assume_unmuted: bool = False) -> Optional["stop_listener.StopListener"]:
        """Create the stop-word listener, or None when voice stop is off or unavailable."""
        if not env_bool("SONG_VOICE_STOP", True) or (self._user_muted and not assume_unmuted):
            return None
        try:
            recognizer = self.stt.keyword_recognizer(stop_listener.grammar_json(), sample_rate=self.audio.sample_rate)
        except Exception as exc:  # a recognizer problem must not stop the music from playing
            print(f"Warning: spoken stop is unavailable ({exc}); use the button or alsageist_ctl.py stop.")
            return None
        return stop_listener.StopListener(recognizer) if recognizer is not None else None

    def _prepare_song_in_background(self, song: "music_box.Song") -> None:
        """Render a song into the cache while the current one plays, so there is no wait between songs."""
        def work() -> None:
            try:
                song_cache.load_or_render(song)
            except Exception as exc:  # a problem here shows up when the song's turn comes
                print(f"Warning: could not prepare '{song.id}': {exc}")

        threading.Thread(target=work, daemon=True, name="AlsaGeist-SongPrep").start()

    def _song_worker(self, songs: list) -> None:
        """Play songs in order, keeping the microphone open for a spoken stop until the last one ends."""
        generation = -1
        try:
            with self._audio_lock:  # one thing at a time on the speaker: speech waits for the music, and the reverse
                first = True
                for index, song in enumerate(songs):
                    if self._song_stop_requested or self.is_disabled:
                        break
                    try:
                        samples, rate = song_cache.load_or_render(song)
                    except Exception as exc:  # one bad song must not end the playlist
                        print(f"Song Error: could not load '{song.id}': {type(exc).__name__}: {exc}")
                        continue
                    if self._song_stop_requested:
                        break
                    if first:
                        first = False
                        generation = self._begin_music()
                    self._song_title = song.title
                    self._last_song_id = song.id
                    if index + 1 < len(songs):
                        self._prepare_song_in_background(songs[index + 1])
                    print(f"[SONG] Playing '{song.title}'" + (" (say stop to end it)" if self._song_listener else ""))
                    gain = env_float("SONG_VOLUME", 1.0)
                    self.audio.play_interruptible(
                        samples * gain if gain != 1.0 else samples,
                        sample_rate=rate,
                        should_stop=lambda: self._song_stop_requested or self.is_disabled,
                    )
                    if index + 1 < len(songs):
                        deadline = time.time() + SONG_GAP_SEC
                        while time.time() < deadline and not (self._song_stop_requested or self.is_disabled):
                            time.sleep(0.1)
        except Exception as exc:  # render or audio-device errors must not end the service
            print(f"Song Error: {type(exc).__name__}: {exc}")
        finally:
            self._song_active = False
            self._song_listener = None
            if generation >= 0:
                time.sleep(0.4)  # let the last notes die away before listening for speech again
                with self._mic_lock:
                    if generation == self._playback_generation and not self.is_disabled:
                        if not self._user_muted:
                            self.audio.unmute_capture()
                        self.vad.reset()
                        self.led.set_state(self._idle_led_state())

    def _begin_music(self) -> int:
        """Set up the microphone, LED and stop listener for the start of music. Returns the playback generation."""
        listener = self._build_stop_listener()
        with self._mic_lock:
            self._playback_generation += 1
            generation = self._playback_generation
            self.led.set_state(LEDState.SPEAKING)
            self._song_listener = listener
            if listener is not None:
                self.audio.unmute_capture()
            else:
                self.audio.mute_capture()
            self._song_active = True
        return generation

    def _listen_for_stop(self, frame) -> None:
        """Pass one microphone frame to the stop-word listener while a song plays."""
        listener = self._song_listener
        if listener is None:
            return
        try:
            heard = listener.feed(frame)
        except Exception as exc:  # recognizer errors end voice stop, not the music
            print(f"Warning: spoken stop stopped working ({exc}).")
            self._song_listener = None
            return
        if heard:
            print("[SONG] Stop heard; stopping the music.")
            self._note_activity()
            self.stop_song(announce=True)

    def _personality_label(self, name: str) -> str:
        """Return the spoken name of an installed personality (its display name)."""
        return list_personalities().get(name, name)

    def _begin_personality_request(self, request: "voice_commands.PersonalityRequest") -> Tuple[str, str]:
        """Start a spoken personality switch: check the name, then ask for the password or a yes.

        Args:
            request: The recognized request.

        Returns:
            Tuple of (response_text, matched_intent).
        """
        if request.personality is None:
            return self._announcement("personality_unknown"), "system_personality_unknown"
        label = self._personality_label(request.personality)
        current = self.active_profile
        if current is not None and current.personality == request.personality:
            return self._announcement("personality_already_template").format(name=label), "system_personality_already"
        if not request.authorized:
            self._pending_personality = ("password", request.personality, time.time())
            return self._announcement("access_denied"), voice_commands.COMMAND_ACCESS_DENIED
        self._pending_personality = ("confirm", request.personality, time.time())
        return self._announcement("personality_confirm_template").format(name=label), "system_personality_confirm"

    def _continue_personality_request(self, user_text: str) -> Optional[Tuple[str, str]]:
        """Handle the answer to a pending personality switch.

        Args:
            user_text: Transcribed speech.

        Returns:
            Tuple of (response_text, matched_intent), or None when the speech is not an answer
            (the request is dropped and the speech is handled as normal dialogue).
        """
        stage, name, started = self._pending_personality
        self._pending_personality = None
        if time.time() - started > PERSONALITY_ANSWER_WINDOW_SEC:
            return None
        if stage == "password":
            if voice_commands.is_verbal_password(user_text, password=getattr(self, "voice_command_password", None)):
                self._pending_personality = ("confirm", name, time.time())
                return (
                    self._announcement("personality_confirm_template").format(name=self._personality_label(name)),
                    "system_personality_confirm",
                )
            return None
        answer = voice_commands.confirmation_answer(user_text)
        if answer is None:
            return None
        if not answer:
            current = self.active_profile
            keep = current.display_name if current else "myself"
            return self._announcement("personality_cancelled_template").format(name=keep), "system_personality_cancelled"
        return self._execute_personality_switch(name)

    def _execute_personality_switch(self, name: str) -> Tuple[str, str]:
        """Switch to the confirmed personality, announcing it before the (slow) voice load.

        Args:
            name: Installed personality name.

        Returns:
            Tuple of (response_text, matched_intent). On success the text is the new persona's greeting,
            spoken in the new voice.
        """
        label = self._personality_label(name)
        self.speak(self._announcement("personality_switching_template").format(name=label), blocking=True, cooldown_sec=0.2)
        try:
            profile = self.switch_personality(name)
        except Exception as exc:  # any load failure (missing profile or voice, out of memory) leaves the current persona
            print(f"Personality switch to '{name}' failed: {exc}")
            return self._announcement("personality_failed_template").format(name=label), "system_personality_failed"
        greeting = profile.startup_greeting or DEFAULT_GREETING_TEMPLATE.format(name=profile.display_name)
        return greeting, "system_personality_switch"

    def _resolve_dialogue_response(self, user_text: str) -> Tuple[str, str]:
        """Resolve persona reply and matched intent from dialogue engine.

        Args:
            user_text: Transcribed user prompt.

        Returns:
            Tuple of (response_text, matched_intent).
        """
        self._pending_songs = None
        # Check if user is answering a previous verbal password challenge
        if getattr(self, "_pending_privileged_command", None):
            pending_cmd, timestamp = self._pending_privileged_command
            if time.time() - timestamp <= 25.0:
                pwd = getattr(self, "voice_command_password", None)
                if voice_commands.is_verbal_password(user_text, password=pwd):
                    self._pending_privileged_command = None
                    return self._execute_voice_command(pending_cmd)
            # Either expired or not a password attempt
            self._pending_privileged_command = None

        # A personality switch waiting for the verbal password or a yes or no
        if getattr(self, "_pending_personality", None):
            answered = self._continue_personality_request(user_text)
            if answered is not None:
                return answered

        # System voice commands (shutdown, mode toggle, volume, mode query) take priority over normal dialogue
        pwd = getattr(self, "voice_command_password", None)
        vol_request = voice_commands.match_volume_request(user_text, password=pwd)
        if vol_request is not None:
            return self._execute_volume_command(vol_request)

        cmd, raw_cmd = voice_commands.match_voice_command_detailed(user_text, password=pwd)
        if cmd is not None:
            if cmd == voice_commands.COMMAND_ACCESS_DENIED and raw_cmd:
                self._pending_privileged_command = (raw_cmd, time.time())
            return self._execute_voice_command(cmd)

        switch = voice_commands.match_personality_request(user_text, list_personalities, password=pwd)
        if switch is not None:
            return self._begin_personality_request(switch)

        song_request = song_library.match_song_request(user_text, self.playable_songs)
        if song_request is not None:
            return self._begin_song_request(song_request)

        # Check for live dynamic info (time and weather) first so any profile or engine
        # can answer questions using live data and the persona's dynamic response templates.
        live_intent = self.basic_info.match_intent(user_text)
        if live_intent is not None:
            return self.basic_info.respond(live_intent, allow_network=self.is_online), live_intent

        reply, matched_intent = self.dialogue_engine.classify_and_respond(user_text)

        live_reply = self.basic_info.respond(matched_intent, allow_network=self.is_online)
        if live_reply is not None:
            return live_reply, matched_intent

        # Escalate indeterminate prompts to custom LLM response if enabled
        if (
            matched_intent in UNRECOGNIZED_INTENTS
            and self.llm_fallback_enabled
            and self.llm_fallback_service is not None
            and self.is_online
        ):
            try:
                print(f"{self.persona_name}: Indeterminate prompt, fetching custom LLM response...")
                custom_reply = self.llm_fallback_service.generate_response(user_text)
                if custom_reply and custom_reply.strip():
                    reply = custom_reply.strip()
                    matched_intent = "llm_fallback_custom"
            except Exception as llm_exc:
                print(f"  (LLM fallback fetch failed: {llm_exc}; using generic fallback)")
        return reply, matched_intent

    def _discard_pending_audio(self) -> None:
        """Drop buffered microphone audio and speech state so a finished turn cannot carry over."""
        self.audio.drain_input_queue()
        self.vad.reset()

    def _log_turn(
        self,
        user_text: str,
        reply: str,
        matched_intent: str,
        audio_dur: float,
        audio_rms: float,
        latencies_ms: dict,
        status: str = "PROCESSED",
        notes: str = "",
    ) -> None:
        """Record one turn in the interaction log."""
        self.logger.log_interaction(
            transcribed_text=user_text,
            response_text=reply,
            engine=self.args.engine,
            matched_intent=matched_intent,
            audio_duration_sec=audio_dur,
            audio_rms=audio_rms,
            latencies_ms=latencies_ms,
            status=status,
            notes=notes,
        )

    def _show_idle_unless_asleep(self) -> None:
        """Show the idle LED, except while the agent is asleep (the LED stays off)."""
        if not self.is_disabled:
            self.led.set_state(self._idle_led_state())

    def _error_pause(self) -> None:
        """Show the error LED, discard pending audio and pause before listening again."""
        self.led.set_state(LEDState.ERROR)
        self._discard_pending_audio()
        time.sleep(ERROR_PAUSE_SEC)

    def _say_or_hide(self, text: str) -> str:
        """Return text for the console, or a placeholder when transcripts are not stored."""
        return text if self.logger.store_text else "[TRANSCRIPT REDACTED]"

    def _handle_utterance(self, utterance_pcm) -> None:
        """Process completed user utterance through STT -> Brain -> TTS -> Playback."""
        t_start = time.time()
        audio_dur = len(utterance_pcm) / self.audio.sample_rate
        audio_rms = self.vad.calculate_rms(utterance_pcm)
        print(f"\n[USER SPEAKS] Processing utterance in RAM ({audio_dur:.2f}s, RMS: {audio_rms:.4f})...")

        # Visual acknowledgement: Flash button LED 3 times rapidly immediately upon hearing speech
        self.led.flash(count=3)
        self.led.set_state(LEDState.THINKING)

        # 1. Speech-to-Text
        try:
            # Automatic offline mode uses the cloud when there is no offline model: the probe only
            # shows that a few hosts are unreachable. A mode forced by command is honoured.
            offline = not self.is_online and (self.mode_forced or self.stt.offline_available)
            user_text = self.stt.transcribe(utterance_pcm, offline=offline)
            self._check_network_if_cloud_stt_failed()
        except Exception as exc:
            self._check_network_if_cloud_stt_failed()
            print(f"STT Error: {exc}")
            self._log_turn(
                "", "", "stt_error", audio_dur, audio_rms,
                {"stt": int((time.time() - t_start) * 1000)},
                status="ERROR", notes=f"STT Exception: {exc}",
            )
            self._error_pause()
            return

        t_stt = time.time()
        stt_ms = int((t_stt - t_start) * 1000)

        should_filter, matched_intent, filter_status = self._filter_utterance(user_text, audio_rms)
        if should_filter:
            self._consecutive_filtered_turns += 1
            if self._consecutive_filtered_turns >= 2:
                # Ambient noise is false-triggering utterances: adapt noise floor upward
                # Half the clip's RMS, capped: the clip may contain speech, and a high floor would
                # leave the microphone deaf until it decays
                self.vad.noise_floor = max(self.vad.noise_floor, min(audio_rms * 0.5, MAX_ADAPTED_NOISE_FLOOR))
                backoff_sec = min(2.0, 0.5 * (self._consecutive_filtered_turns - 1))
            else:
                backoff_sec = 0.0

            if filter_status == "FILTERED_SILENCE":
                print("  (Silence / ambient noise filtered)")
            else:
                shown = f'"{user_text}"' if self.logger.store_text else "[REDACTED]"
                print(f"  (Filtered ambient background artifact / timecode: {shown})")
            self._show_idle_unless_asleep()
            self._discard_pending_audio()
            self._log_turn(
                user_text or "", "", matched_intent, audio_dur, audio_rms,
                {"stt": stt_ms}, status=filter_status,
            )
            if backoff_sec > 0:
                time.sleep(backoff_sec)
            return

        self._consecutive_filtered_turns = 0

        if (time.time() - t_start) > TURN_DEADLINE_SEC:
            print("Warning: Utterance processing deadline exceeded; aborting turn.")
            self._log_turn(
                user_text, "", "turn_timeout", audio_dur, audio_rms,
                {"stt": stt_ms}, status="TIMEOUT",
                notes=f"Speech recognition took longer than {TURN_DEADLINE_SEC:.0f}s",
            )
            self._show_idle_unless_asleep()
            self._discard_pending_audio()
            return

        print(f"User: \"{self._say_or_hide(user_text)}\"  ({stt_ms}ms)")

        # 2. Dialogue Reasoning
        try:
            reply, matched_intent = self._resolve_dialogue_response(user_text)
        except Exception as exc:
            print(f"Dialogue Error: {exc}")
            self._log_turn(
                user_text, "", "dialogue_error", audio_dur, audio_rms,
                {"stt": stt_ms, "dialogue": int((time.time() - t_stt) * 1000)},
                status="ERROR", notes=f"Dialogue Exception: {exc}",
            )
            self._error_pause()
            return

        t_llm = time.time()
        llm_ms = int((t_llm - t_stt) * 1000)
        print(f"{self.persona_name} ({matched_intent}): \"{self._say_or_hide(reply)}\"  ({llm_ms}ms)")

        if matched_intent == voice_commands.COMMAND_SHUTDOWN:
            self._log_turn(
                user_text, reply, matched_intent, audio_dur, audio_rms,
                {"stt": stt_ms, "dialogue": llm_ms},
            )
            self.request_shutdown()
            return

        # 3. Local Piper TTS Synthesis in RAM
        try:
            audio_data, sample_rate = self.tts.synthesize(reply, cache=matched_intent not in UNCACHED_INTENTS)
        except Exception as exc:
            print(f"TTS Error: {exc}")
            self._log_turn(
                user_text, reply, matched_intent, audio_dur, audio_rms,
                {"stt": stt_ms, "dialogue": llm_ms, "tts": int((time.time() - t_llm) * 1000)},
                status="ERROR", notes=f"TTS Exception: {exc}",
            )
            self._error_pause()
            return

        t_tts = time.time()
        tts_ms = int((t_tts - t_llm) * 1000)
        total_latency_ms = int((t_tts - t_start) * 1000)
        print(f"[Total TTFB Latency: {total_latency_ms}ms] Playing response...")

        # 4. Log Interaction Record
        self._log_turn(
            user_text, reply, matched_intent, audio_dur, audio_rms,
            {"stt": stt_ms, "dialogue": llm_ms, "tts": tts_ms, "total": total_latency_ms},
        )

        # 5. Audio Playback to Speaker (Mute mic capture to prevent self-triggering)
        restore_volume = None
        if matched_intent in voice_commands.VOLUME_COMMANDS and self.audio.volume <= 0.05:
            restore_volume = self.audio.volume
            self.audio.volume = 0.5
        try:
            self._play_speech_audio(audio_data, sample_rate, blocking=True, cooldown_sec=0.25)
        except Exception as exc:  # audio device errors (unplugged, underrun) must not end the service
            print(f"Playback Error: {exc}")
            self._error_pause()
            return
        finally:
            if restore_volume is not None:
                self.set_volume(restore_volume, persist=False)

        songs, self._pending_songs = self._pending_songs, None
        if songs:
            self.start_songs(songs)

    def _check_audio_cache_status(self) -> Tuple[int, int]:
        """Check how many phrases in the active dialogue profile are pre-warmed in disk cache.

        Returns:
            Tuple of (unwarmed_count, total_count).
        """
        try:
            engine = getattr(self, "engine", None)
            tts = getattr(self, "tts", None)
            if engine is None or tts is None or not hasattr(tts, "cache_path"):
                return 0, 0
            from scripts.prewarm_cache import collect_phrases_to_prewarm
            phrases = collect_phrases_to_prewarm(engine, warm_all=True, limit=0)
            if not phrases:
                return 0, 0
            missing = sum(1 for p in phrases if not os.path.isfile(tts.cache_path(p)))
            return missing, len(phrases)
        except Exception:
            return 0, 0

    def _build_startup_announcement(self) -> str:
        """Construct the spoken on-boot announcement string.

        When verbose boot announcement is enabled (the default), compiles product name,
        software version, active persona, Wi-Fi SSID (or offline mode status), local IP,
        current output volume percentage, and any active hardware under-voltage warnings,
        followed by the persona's startup greeting. When disabled, returns only the concise
        persona greeting.

        Returns:
            Spoken greeting announcement text.
        """
        profile = self.active_profile
        greeting = (
            profile.startup_greeting
            if profile and profile.startup_greeting
            else (
                DEFAULT_GREETING_TEMPLATE.format(name=self.persona_name)
                if self.is_online
                else f"I am {self.persona_name}. System ready."
            )
        )

        if not getattr(self.args, "verbose_boot", True):
            return greeting

        parts = [
            f"AlsaGeist version {VERSION}.",
            f"{self.persona_name} persona active.",
        ]

        engine_type = getattr(self.args, "engine", "intent").lower()
        if engine_type == "llm":
            parts.append(self._announcement("engine_llm"))
        else:
            parts.append(self._announcement("engine_intent"))
            if getattr(self, "llm_fallback_enabled", False):
                parts.append(self._announcement("fallback_enabled"))
            else:
                parts.append(self._announcement("fallback_disabled"))

        parts.append(self._announcement(f"button_mode_{self.button_mode}"))

        if self.is_online:
            parts.append("Online mode active.")
            ssid = wifi_manager.get_current_wifi_ssid()
            if ssid:
                parts.append(f"Connected to Wi-Fi {ssid}.")
            else:
                parts.append("Connected to network.")
            ip = system_utils.get_local_ip()
            if ip:
                parts.append(f"IP address {ip}.")
        else:
            parts.append("Operating in offline mode.")

        vol_pct = int(round(self.audio.volume * 100))
        parts.append(f"Volume {vol_pct} percent.")

        missing, total = self._check_audio_cache_status()
        if total > 0:
            if missing > 0:
                parts.append(f"Warning: {missing} responses not pre-warmed.")
            else:
                parts.append("Audio cache fully pre-warmed.")

        try:
            is_low_power = False
            if read_undervoltage_alarm():
                is_low_power = True
            else:
                status = read_power_status()
                if status is not None and bool(status.raw & UNDER_VOLTAGE_NOW):
                    is_low_power = True
            if is_low_power:
                parts.append("Warning: Power supply under-voltage detected.")
        except Exception:
            pass

        parts.append(greeting)
        return " ".join(parts)

    def _play_startup_greeting(self) -> None:
        """Play an initial greeting announcement when the agent first wakes up."""
        greeting_text = self._build_startup_announcement()
        print(f"\n{self.persona_name} (startup): \"{greeting_text}\"")
        self.speak(greeting_text, blocking=True, cooldown_sec=0.0)

    def stop(self) -> None:
        """Clean up all audio streams, control server, and LED threads."""
        with self._state_lock:
            if self._stopped:
                return
            self._stopped = True
            self.running = False
            if self.power_monitor is not None:
                self.power_monitor.stop()
            try:
                self.control_server.stop()
            except Exception:
                pass
            self.audio.stop_playback()
            self.audio.stop_capture()
            self.led.stop()
            print("AlsaGeist terminated cleanly.")
