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

from core import system_utils, voice_commands, voice_config, wifi_manager
from core.audio_io import AudioIO
from core.config import VERSION
from core.control_server import ControlServer
from core.dialogue_interface import DialogueEngine
from core.env_utils import env_bool
from core.intent_builder import (
    DEFAULT_ANNOUNCEMENTS,
    DEFAULT_GREETING_TEMPLATE,
    PersonalityProfile,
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

        personality = getattr(args, "personality", "grimjaw")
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

            # With button shutdown disabled the long hold is not registered, so a long press still
            # acts as the sleep/wake hold instead of being swallowed
            self.led.set_button_callbacks(
                on_press=self._on_button_press,
                on_hold=self._on_button_hold,
                on_long_hold=self._on_button_long_hold if env_bool("BUTTON_SHUTDOWN_ENABLED", True) else None,
                hold_time_sec=getattr(args, "button_hold_sec", 5.0),
                long_hold_time_sec=getattr(args, "button_shutdown_sec", 10.0),
            )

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

    def _build_audio(self) -> AudioIO:
        """Create the in-memory audio I/O manager."""
        return AudioIO(
            sample_rate=16000,
            channels=1,
            block_size=480,  # 30ms frames
            device_input=self.args.input_device,
            device_output=self.args.output_device,
            volume=self.args.volume,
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

    def set_volume(self, volume: float) -> float:
        """Set the playback volume.

        Args:
            volume: Requested volume; values outside 0.0 to 1.0 are clamped.

        Returns:
            The volume that was applied.
        """
        applied = round(min(1.0, max(0.0, float(volume))), 2)
        self.audio.volume = applied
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

    def set_mic_muted(self, muted: bool) -> None:
        """Mute or unmute microphone capture.

        A mute set here stays in force through speech playback and sleep/wake until unmuted here.
        """
        with self._mic_lock:
            self._user_muted = muted
            if muted:
                self.audio.mute_capture()
            elif not self.is_disabled:
                self.audio.unmute_capture()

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
            self.led.set_state(LEDState.IDLE)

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
                        self.led.set_state(LEDState.IDLE)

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

    def _on_button_press(self) -> None:
        """Handle arcade button press: cycle volume by 10% and announce new level."""
        if self.is_disabled:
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

        vol_msg = f"Volume {pct} percent."
        profile = self.active_profile
        if profile and getattr(profile, "system_announcements", None):
            tmpl = profile.system_announcements.get("volume_template")
            if tmpl:
                vol_msg = safe_format(tmpl, vol_msg, percent=pct)

        # Ensure the volume announcement is audible even when cycled to 0%
        if new_vol <= 0.05:
            self.audio.volume = 0.5
            try:
                self.speak(vol_msg, blocking=True, cooldown_sec=0.0)
            finally:
                self.set_volume(new_vol)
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
                self.led.set_state(LEDState.IDLE)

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
            self.led.set_state(LEDState.IDLE)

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

    def _resolve_dialogue_response(self, user_text: str) -> Tuple[str, str]:
        """Resolve persona reply and matched intent from dialogue engine.

        Args:
            user_text: Transcribed user prompt.

        Returns:
            Tuple of (response_text, matched_intent).
        """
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

        # System voice commands (shutdown, mode toggle, mode query) take priority over normal dialogue
        pwd = getattr(self, "voice_command_password", None)
        cmd, raw_cmd = voice_commands.match_voice_command_detailed(user_text, password=pwd)
        if cmd is not None:
            if cmd == voice_commands.COMMAND_ACCESS_DENIED and raw_cmd:
                self._pending_privileged_command = (raw_cmd, time.time())
            return self._execute_voice_command(cmd)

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
            self.led.set_state(LEDState.IDLE)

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
        try:
            self._play_speech_audio(audio_data, sample_rate, blocking=True, cooldown_sec=0.25)
        except Exception as exc:  # audio device errors (unplugged, underrun) must not end the service
            print(f"Playback Error: {exc}")
            self._error_pause()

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
