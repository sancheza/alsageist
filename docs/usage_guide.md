# AlsaGeist User & Operations Guide

Instructional guide for operating, configuring, and customizing AlsaGeist across all operational scenarios.

---

## 1. Feature Highlights

AlsaGeist is a real-time conversational display engine designed for interactive props, skull animatronics, and Halloween candy bowl sentinels.

| Feature | Description |
| :--- | :--- |
| **Hands-Free Conversational Loop** | Real-time Voice Activity Detection (VAD) samples microphone audio in RAM and detects speech boundaries without requiring push-to-talk. |
| **Instant Offline Banter** | Grimjaw has over 170 deterministic intents and Jinglebones over 90, matched locally in under 5 milliseconds with zero internet connection. |
| **Local Neural TTS** | High-fidelity character speech synthesized locally via Piper ONNX neural voices. |
| **Hybrid Cloud Fallback** | Optional streaming cloud STT (Groq Whisper Large v3 or Google Gemini) and dynamic LLM fallback for open-ended conversation. |
| **Physical Controls** | Arcade push-button: press to mute or unmute (simple mode, default), or volume, sleep and power-off (advanced mode). |
| **Dynamic Status LED** | Pulse-width modulation (PWM) feedback indicates ambient listening, speech detection, thinking, and speaking. |
| **Live Socket IPC** | Local Unix domain socket allows real-time adjustments (volume, personality hot-swap, speech broadcast) without daemon restarts. |
| **Zero Disk Wear** | Turn audio capture and synthesis execute in memory arrays to prevent SD card degradation. |

---

## 2. Running AlsaGeist

AlsaGeist supports three execution models: interactive foreground mode, Docker container mode, and background systemd service mode.

### 2.1 Interactive Terminal Mode (Foreground)

#### Objective: Launch AlsaGeist directly in the terminal for real-time testing and immediate console logging.

1. Activate your Python virtual environment:

```bash
cd ~/alsageist
source venv/bin/activate
```

2. Start the application:

```bash
./main.py
```

Expected output:
```text
======================================================================
 ALSA-GEIST [GRIMJAW THE CRYPT SKELETON] IS ACTIVE & LISTENING
 Engine: INTENT | Voice: en_GB-alan-medium (Local ONNX)
 Interaction Logging: Active -> logs/interactions.jsonl
 Speak into your microphone to start a conversation.
 Press Ctrl+C to stop.
======================================================================

🟢 [LED: IDLE (Breathing ~ ~ ~)]
```

Speak into the microphone. Press `Ctrl+C` to cleanly exit.

---

### 2.2 Docker Container Mode

#### Objective: Start, monitor, and stop AlsaGeist running inside an isolated Docker container.

1. Start the container in background daemon mode:

```bash
docker compose up -d
```

Expected output:
```text
[+] Running 1/1
 ✔ Container alsageist  Started
```

2. Inspect live container logs:

```bash
docker compose logs -f
```

3. Stop the container:

```bash
docker compose down
```

4. Restart the container:

```bash
docker compose restart
```

---

### 2.3 Autonomous Background Service (systemd)

#### Objective: Control the native background service on Raspberry Pi OS.

1. Check current service state:

```bash
sudo systemctl status alsageist.service
```

Expected output:
```text
● alsageist.service - AlsaGeist Autonomous Conversational Display Engine
     Loaded: loaded (/etc/systemd/system/alsageist.service; enabled)
     Active: active (running)
```

2. Restart the service:

```bash
sudo systemctl restart alsageist.service
```

3. Follow real-time systemd journal logs:

```bash
journalctl -u alsageist.service -f
```

---

## 3. Real-Time Remote Management (`alsageist_ctl.py`)

The control client communicates with a running AlsaGeist instance (native or Docker) over a local Unix domain socket at `/tmp/alsageist-<uid>/alsageist.sock` (directory mode 0700, socket mode 0600). Only the user running the daemon can connect. For Docker, prefix each command with `docker exec alsageist`.

### 3.1 Monitoring Live Health & Dashboard

#### Objective: Inspect active personality, volume, mode, and process uptime.

Execute the `status` command:

```bash
python3 scripts/alsageist_ctl.py status
```

Expected output:
```text
================================================================
 AlsaGeist Runtime Status
================================================================
  Display State:     ACTIVE (Listening)
  Active Persona:    Grimjaw the Crypt Skeleton (grimjaw)
  Voice Model:       en_GB-alan-medium (Local ONNX)
  Audio Output Vol:  50% (0.5)
  Microphone State:  UNMUTED (Capturing)
  Network Mode:      OFFLINE (auto) (Cloud Speech Recognition: Inactive)
  Dialogue Engine:   INTENT (LLM Fallback: Disabled)
  Hardware LED:      IDLE
  Button Mode:       simple
  Process PID:       1482 (Uptime: 6m 24s)
================================================================
```

*Pass `--json` to output raw JSON formatted data for external automation.*

---

### 3.2 Adjusting Audio Volume

#### Objective: Query or alter playback volume without restarting the daemon.

1. Query current volume:

```bash
python3 scripts/alsageist_ctl.py volume
```

Expected output:
```text
Current Output Volume: 50% (0.5)
```

2. Set absolute volume (0% to 100%):

```bash
python3 scripts/alsageist_ctl.py volume 75
```

3. Increase volume by 10%:

```bash
python3 scripts/alsageist_ctl.py volume +10
```

4. Decrease volume by 15%:

```bash
python3 scripts/alsageist_ctl.py volume -15
```

Volume changes made at run time (by voice, `alsageist_ctl.py`, or the arcade button in advanced mode) are saved in `data/volume.json` and persist across restarts and reboots, overridden only by `--volume` on the command line (falling back to `VOLUME` in `.env` when nothing is saved).

---

### 3.3 Muting & Disabling the Display (Sleep/Wake)

#### Objective: Silence audio and pause listening while keeping the process running.

1. Mute microphone capture only:

```bash
python3 scripts/alsageist_ctl.py mute
```

2. Unmute microphone capture:

```bash
python3 scripts/alsageist_ctl.py unmute
```

3. Put the prop into full standby sleep (mutes mic and speaker, turns off LED):

```bash
python3 scripts/alsageist_ctl.py disable
```

4. Wake the prop from standby sleep:

```bash
python3 scripts/alsageist_ctl.py enable
```

5. Toggle between sleep and active states:

```bash
python3 scripts/alsageist_ctl.py toggle
```

---

### 3.4 Operational Mode Switching (Online vs Offline)

#### Objective: Switch dialogue routing dynamically.

1. Force offline mode (local regex intents and local Piper TTS only):

```bash
python3 scripts/alsageist_ctl.py mode offline
```

2. Enable online mode (cloud STT and LLM fallback):

```bash
python3 scripts/alsageist_ctl.py mode online
```

3. Return to automatic detection (connectivity is probed every 15 minutes):

```bash
python3 scripts/alsageist_ctl.py mode auto
```

> [!NOTE]
> A forced `online` or `offline` mode stays in effect until `mode auto` is sent or the service restarts. `status` shows `(forced)` or `(auto)` next to the network mode.

---

### 3.5 Broadcasting Custom Spoken Announcements

#### Objective: Make the prop speak an immediate custom phrase through the hardware speaker.

```bash
python3 scripts/alsageist_ctl.py say "Happy Halloween, mortals! Beware the crypt!"
```

Expected output:
```text
Spoke: "Happy Halloween, mortals! Beware the crypt!"
```

---

### 3.6 Switching Personalities

#### Objective: Change the active character persona without restarting AlsaGeist, and keep the choice across restarts and reboots.

**Starting Host & Directory:** Raspberry Pi, any directory (Docker: prefix the command with `docker exec alsageist`)

```bash
python3 scripts/alsageist_ctl.py personality grimjaw
```

Expected output:
```text
✅ Personality switched to 'Grimjaw the Crypt Skeleton'.
```

Loading a new voice takes about 20 seconds on a Raspberry Pi 3. The new voice must already be installed (section 7.6); otherwise the command fails and the running persona continues.

A switch made by this command or by voice (section 4.3) is saved in `data/active_personality.json`. The saved personality is used at the next start:

| Order | Source | Used when |
| :--- | :--- | :--- |
| 1 | `--personality` on the command line | Always. |
| 2 | `data/active_personality.json` | A personality was switched at run time, and its profile and voice are installed. |
| 3 | `PERSONALITY` in `.env` | Nothing is saved. |
| 4 | `grimjaw` | None of the above is set. |

To make `.env` apply again, delete the saved choice and restart:

```bash
rm data/active_personality.json
```

---

### 3.7 Safe System Shutdown

#### Objective: Orderly poweroff the Raspberry Pi host.

```bash
python3 scripts/alsageist_ctl.py shutdown --yes
```

Expected output:
```text
Host system shutdown initiated.
```

---

### 3.8 Toggling Generative LLM Fallback

#### Objective: Enable, disable, or query dynamic LLM fallback at runtime without restarting the daemon.

1. Query current fallback status:

```bash
python3 scripts/alsageist_ctl.py fallback
```

Expected output:
```text
✅ LLM fallback is disabled.
```

2. Enable dynamic LLM fallback (initializes cloud LLM service on demand):

```bash
python3 scripts/alsageist_ctl.py fallback on
```

Expected output:
```text
✅ LLM fallback enabled.
```

3. Disable dynamic LLM fallback:

```bash
python3 scripts/alsageist_ctl.py fallback off
```

Expected output:
```text
✅ LLM fallback disabled.
```

4. Toggle state between enabled and disabled:

```bash
python3 scripts/alsageist_ctl.py fallback toggle
```

---

## 4. Hardware Button & LED Signaling

The physical illuminated arcade button on GPIO 23 and LED on GPIO 25 provide direct hardware control without terminal access.

### 4.1 Button Modes

**Simple is the default.**

| Mode | Action | Result |
| :--- | :--- | :--- |
| **Simple** (default) | Press (any length) | Mutes or unmutes the microphone and says which. Muting turns the LED off. Music and speech keep playing, and the press is then silent. A press while asleep wakes and unmutes. |
| **Advanced** | Short press (< 5 s) | Raises the volume by 10% (100% wraps to 0%) and announces it. Stops music instead while a song plays. Ignored while asleep. |
| **Advanced** | Medium hold (5 s) | Sleep or wake: microphone, speaker and LED off, or back on. |
| **Advanced** | Long hold (10 s) | Says "Powering off." and shuts down the Raspberry Pi. |

> [!IMPORTANT]
> Simple mode has no power-off hold. Say *"shut down"* or run `alsageist_ctl.py shutdown --yes` before unplugging the Raspberry Pi.

#### Objective: Choose the mode.

**Starting Host & Directory:** Raspberry Pi, `~/alsageist`

| Method | How | Takes effect |
| :--- | :--- | :--- |
| Config file | `BUTTON_MODE=simple` or `BUTTON_MODE=advanced` in `.env` | After the restart below |
| Voice | *"switch to simple mode"* or *"change to advanced mode"*, with the verbal password | At once |
| Control command | `alsageist_ctl.py button-mode simple` or `advanced` | At once |

Restart after editing `.env`:

```bash
sudo systemctl restart alsageist.service
```

> For Docker, recreate the container instead:
>
> ```bash
> docker compose up -d
> ```

Switch at run time:

```bash
python3 scripts/alsageist_ctl.py button-mode advanced
```

> For Docker: `docker exec alsageist python3 scripts/alsageist_ctl.py button-mode advanced`

Expected output:
```text
✅ Button mode set to advanced.
```

The startup announcement states the active button mode (when `VERBOSE_BOOT_ANNOUNCEMENT=true`).

A mode chosen by voice or control command is saved in `data/button_mode.json` and survives restarts and reboots. Changing `BUTTON_MODE` in `.env` replaces the saved choice. `--button-mode` on the command line overrides both.

---

### 4.2 Status LED Signaling Reference

| State | Pattern | Operational Meaning |
| :--- | :--- | :--- |
| `IDLE` | 0.5 Hz smooth breathing pulse (5%–85% brightness) | Resting state on the porch, actively listening for visitor speech. |
| `LISTENING` | Solid 100% illumination | Speech energy detected; actively streaming microphone frames into RAM. |
| `FLASH` | 3 rapid pulses (~7 Hz) | Acknowledgment: confirmed speech capture complete. |
| `THINKING` | Heartbeat double-pulse (~1.1 Hz "lub-dub... pause") | Processing: transcribing speech, matching intent, or rendering TTS audio. |
| `SPEAKING` | 3–4 Hz organic audio-reactive flicker | Playing character response audio through the amplified speaker. |
| `ERROR` | 5 Hz rapid alert blink | Subsystem exception or network STT timeout. |
| `OFF` | Dark (0% brightness) | Muted by a simple-mode press, asleep, or powered down. |

---

### 4.3 Spoken Voice System Commands

AlsaGeist recognizes spoken system commands for poweroff, mode switching, and operational status queries without requiring button presses or terminal access. These commands are parsed directly before dialogue intents and execute reliably in pure offline mode.

| Command Goal | Example Spoken Phrases | System Action | Response Spoken |
| :--- | :--- | :--- | :--- |
| **Shutdown Host** | *"shut down"*, *"power off"*, *"power down"*, *"grimjaw shut down"*, *"shut down the system"* | Initiates safe host poweroff (`trigger_host_shutdown`) | *"Powering off."* |
| **Mute Microphone** | *"mute"*, *"mute yourself"*, *"set mode to mute"*, *"grimjaw mute"*, *"mute the mic"*, *"mute microphone"* | Mutes microphone capture (`set_mic_muted(True)`) | *"Microphone muted."* |
| **Switch Button Mode** | *"switch to simple mode"*, *"change to advanced mode"*, *"simple button mode"*, *"set button mode to simple"* | Changes what the arcade button does (section 4.1). Needs the verbal password. | *"Simple button mode."* or *"Advanced button mode."* |
| **Query Button Mode** | *"what button mode are you in"*, *"button mode"* | Reports the active button mode | *"Simple button mode."* or *"Advanced button mode."* |
| **Switch to Offline Mode** | *"go offline"*, *"switch to offline mode"*, *"offline mode"*, *"set mode offline"*, *"disconnect"* | Forces offline mode (`set_online(False)`) | *"NOW IN OFFLINE MODE"* |
| **Switch to Online Mode** | *"go online"*, *"switch to online mode"*, *"online mode"*, *"set mode online"*, *"reconnect"* | Forces online mode (`set_online(True)`) | *"NOW IN ONLINE MODE"* |
| **Query Active Mode** | *"what mode are you in"*, *"what is your mode"*, *"are you online or offline"*, *"current mode"*, *"check mode"* | Queries current network operating mode | *"I am in online mode."* or *"I am in offline mode."* |
| **Query Voice Model** | *"what is your voice model"*, *"what voice model are you using"*, *"what voice are you using"*, *"voice model"*, *"current voice model"* | Queries active Piper neural voice model | *"My voice model is <model>."* (e.g. *"My voice model is en GB alan medium."*) |
| **Switch Personality** | *"switch to Jinglebones"*, *"change personality to Grimjaw"*, *"become Jinglebones"*, *"go back to Grimjaw"* | Asks for the verbal password (unless it was spoken in the same sentence), then asks *"Switch to <name>? Say yes to confirm."*. After *"yes"*, switches and saves the choice (section 3.6). | *"Switching to <name>. One moment."*, then the new persona's greeting in the new voice. |
| **Query Dialogue Engine** | *"what is your dialogue engine"*, *"what engine are you using"*, *"dialogue engine"*, *"current engine"*, *"are you using intent or llm"* | Queries active conversational dialogue engine | *"The dialogue engine is intent."* or *"The dialogue engine is neural L L M."* |
| **Adjust or Query Volume** | *"set volume to 30"*, *"volume forty percent"*, *"turn the volume up"*, *"turn volume down by 20"*, *"louder"*, *"quieter"*, *"what is the volume"* | Sets, steps (±10% by default), or queries playback volume | *"Volume 30 percent."* |

A switch needs the verbal password (when one is configured) and a spoken *"yes"* within 25 seconds of each question. *"No"* or any other answer cancels it. A name that is not installed, or a voice that is not installed, gets a spoken refusal and the current persona continues. Names match with or without spaces (*"jingle bones"*), and one misheard letter is tolerated.

Spoken commands accommodate offline speech recognizer formatting (unpunctuated lowercase words, phonetic splits such as *"off line"* or *"on line"*), as well as polite wake prefixes (*"grimjaw"*, *"please"*, *"can you"*). Their spoken response lines are pre-warmed in `models/cache/` for zero-latency playback.

---

### 4.4 Playing Songs on the Music Box

A personality with songs (Jinglebones) plays instrumental songs rendered by a built-in music-box synthesizer.

| What | Where | Size |
| :--- | :--- | :--- |
| Score (note text) | `data/songs/<id>.json` | About 1 KB per song |
| Rendered audio | `models/cache/songs/` on the Raspberry Pi | About 2.6 MB per minute of music, 16-bit mono |

A song renders the first time it plays (a few seconds on a Raspberry Pi 3). Every later play loads the stored audio at once. While one song plays, the next song in a playlist is prepared in the background. `prewarm_cache.py` renders every song ahead of time (section 7.5). The audio cache is not part of git.

#### Objective: Ask for a song, and stop it.

| Goal | Spoken | Command (`alsageist_ctl.py`) |
| :--- | :--- | :--- |
| Play a named song | *"play Jingle Bells"*, *"I want to hear Silent Night"* | `play "jingle bells"` |
| Play a random song | *"play random song"*, *"play a random Christmas song"*, *"play a Christmas song"* | `play` |
| Play every song, once each, in random order | *"play all Christmas songs"*, *"play all songs"* | `play all` |
| List the songs | | `songs` |
| Stop the music (and any songs still to come) | *"stop"*, *"stop playing"*, *"stop the music"*, *"be quiet"*, *"that's enough"* | `stop` |
| Stop the music | Advanced mode: press the arcade button (the volume is unchanged) | |

The personality introduces the song, then plays it. *"Sing Jingle Bells"* is a different request: the personality speaks the lyrics. A playlist leaves 1.5 seconds of silence between songs, and the microphone keeps listening for a stop throughout.

**Starting Host & Directory:** Raspberry Pi, any directory (Docker: prefix with `docker exec alsageist`)

```bash
python3 scripts/alsageist_ctl.py songs
```

Expected output (shortened):
```text
✅ Songs: Angels We Have Heard on High (angels_we_have_heard_on_high), Auld Lang Syne (auld_lang_syne), ...
```

While a song plays, `status` shows `Now Playing:       Silent Night`.

**Spoken stop**

- The microphone stays on during a song and listens only for a few stop words, using the offline speech model (`models/vosk-model-small-en-us-0.15`).
- The speaker is close to the microphone. At volume 50%, music reaches the microphone about 15 times louder than normal speech. Speak up, or press the button.
- Set `SONG_VOICE_STOP=false` to keep the microphone muted during songs. The advanced-mode button and `alsageist_ctl.py stop` still work.

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `SONG_VOLUME` | `1.0` | Song loudness relative to the volume setting (`0.0` to `1.0`). |
| `SONG_VOICE_STOP` | `true` | Listen for a spoken stop during songs. |

**Included songs (32)**

| Song | Id |
| :--- | :--- |
| Angels We Have Heard on High | `angels_we_have_heard_on_high` |
| Auld Lang Syne | `auld_lang_syne` |
| Away in a Manger | `away_in_a_manger` |
| Carol of the Bells | `carol_of_the_bells` |
| Dance of the Sugar Plum Fairy | `dance_of_the_sugar_plum_fairy` |
| Deck the Halls | `deck_the_halls` |
| Ding Dong Merrily on High | `ding_dong_merrily_on_high` |
| God Rest Ye Merry, Gentlemen | `god_rest_ye_merry_gentlemen` |
| Good King Wenceslas | `good_king_wenceslas` |
| Hark! The Herald Angels Sing | `hark_the_herald_angels_sing` |
| I Saw Three Ships | `i_saw_three_ships` |
| In the Bleak Midwinter | `in_the_bleak_midwinter` |
| It Came Upon the Midnight Clear | `it_came_upon_the_midnight_clear` |
| Jingle Bells | `jingle_bells` |
| Jolly Old Saint Nicholas | `jolly_old_saint_nicholas` |
| Joy to the World | `joy_to_the_world` |
| March of the Toys | `march_of_the_toys` |
| O Christmas Tree | `o_christmas_tree` |
| O Come, All Ye Faithful | `o_come_all_ye_faithful` |
| O Come, O Come, Emmanuel | `o_come_o_come_emmanuel` |
| O Holy Night | `o_holy_night` |
| O Little Town of Bethlehem | `o_little_town_of_bethlehem` |
| Silent Night | `silent_night` |
| The Coventry Carol | `coventry_carol` |
| The First Noel | `the_first_noel` |
| The Holly and the Ivy | `the_holly_and_the_ivy` |
| The Twelve Days of Christmas | `the_twelve_days_of_christmas` |
| The Wassail Song | `the_wassail_song` |
| Up on the Housetop | `up_on_the_housetop` |
| We Three Kings | `we_three_kings` |
| We Wish You a Merry Christmas | `we_wish_you_a_merry_christmas` |
| What Child Is This | `what_child_is_this` |

All are public-domain melodies. Jingle Bells, Silent Night and We Wish You a Merry Christmas are written out directly. The others come from public-domain scores:

| Songs | Source |
| :--- | :--- |
| 26 carols | LilyPond sources of *A Collection of Christmas Carols* (github.com/bbloomf/christmas-carols) |
| Dance of the Sugar Plum Fairy | Right-hand melody of a public-domain piano score (Artform, jamescarterpiano.com) |
| March of the Toys | Right-hand opening section of a MuseScore piano score marked Public Domain Mark 1.0, from the PDMX dataset (Long et al.) |
| Up on the Housetop | The OpenEWLD public-domain lead sheet (github.com/00sapo/OpenEWLD) |

A song file's `source` field says which.

Songs that are still under copyright are not included. They can be added as custom songs (below).

**Adding your own songs**

**Starting Host & Directory:** Raspberry Pi, `~/alsageist`

Put song files in `data/custom_songs/`. The folder is ignored by git and is part of the `data` volume. A personality whose profile lists `"songs": ["*"]` plays every installed song. A song file with the same id as an included song replaces it.

1. A song written as notes, `data/custom_songs/<id>.json`:

```json
{
  "id": "my_song",
  "title": "My Song",
  "spoken_titles": ["my song"],
  "tempo": 120,
  "transpose": 12,
  "wind_down_beats": 4,
  "parts": ["C4:1 E4:1 G4:2 | G4+C5:4"]
}
```

| Field | Meaning |
| :--- | :--- |
| `id`, `title` | Required. The id is the file's name without `.json`. |
| `spoken_titles` | Names that match when requested by voice. |
| `tempo` | Beats per minute (a beat is a quarter note). |
| `transpose` | Semitones added when playing. `12` plays one octave higher, as a music box does. |
| `wind_down_beats` | Number of final beats that slow down, as a music box winding down. `0` turns it off. |
| `parts` | Each part is notes separated by spaces. `C4:1` is middle C for one beat, `F#4:0.5` half a beat, `Bb3:1/3` a third of a beat, `R:1` a one-beat rest, `E4+G4:2` a two-beat chord. `\|` marks a bar and is ignored. |

2. A song supplied as audio, `data/custom_songs/<id>.json` next to a 16-bit WAV file:

```json
{
  "id": "my_recording",
  "title": "My Recording",
  "spoken_titles": ["my recording"],
  "audio": "my_recording.wav"
}
```

Restart is not needed: songs are read when requested.

---

## 5. Offline vs. Online Operational Modes

AlsaGeist adapts automatically based on network connectivity and API keys configured in `.env`.

### 5.1 Pure Offline Mode (Default)

In Pure Offline Mode, AlsaGeist operates with **zero internet connection**:
* Spoken phrases are matched against deterministic regex rules in `data/personalities/grimjaw.json`.
* Voice responses load from pre-warmed audio cache files in `models/cache/` (typically under 100 ms on a Raspberry Pi 3).
* Any unrecognized phrase triggers one of Grimjaw's snarky canned fallback lines.
* **Requirements:** No API keys required. Ideal for outdoor installations with weak Wi-Fi.

### 5.2 Hybrid Online Mode

When internet access and API keys are present, AlsaGeist enables cloud acceleration:
* **Cloud STT:** Uses Groq Whisper Large v3 (sub-second audio transcription) or Google Gemini Flash STT.
* **Dynamic LLM Fallback:** When a visitor asks an unfamiliar question not covered by the 170+ offline intents, Grimjaw queries an LLM to generate a witty, in-character response under 2 sentences.
* **Automatic Resilience:** If every cloud transcription service fails, the local Vosk model answers that question and AlsaGeist probes the network immediately (at most once every 30 seconds). If the network is down it switches to offline mode, announces "NOW IN OFFLINE MODE", and later questions skip the cloud entirely. If only a cloud service is down while the network is up, it stays online and tries the next service. Connectivity is also probed every 15 minutes, which brings it back online and announces "NOW IN ONLINE MODE". A mode set with `alsageist_ctl.py mode online` or `mode offline` is never changed automatically.

### 5.3 Generative LLM Fallback (`LLM_FALLBACK`)

By default, AlsaGeist uses deterministic regex intent matching against local persona definitions (`data/personalities/<persona>.json`). When a visitor utterance matches an intent, the response is loaded from pre-rendered audio cache files, typically in under 100 ms on a Raspberry Pi 3. When an utterance does not match any predefined pattern, AlsaGeist defaults to a snarky canned fallback line.

Enabling **Generative LLM Fallback** (`LLM_FALLBACK=true` or `./scripts/alsageist_ctl.py fallback on`) escalates unrecognized visitor utterances to a cloud LLM service (`services/llm_service.py` using Groq LLaMA or Google Gemini Flash). The LLM generates a custom, in-character dialogue line strictly constrained by the persona's system prompt (under 2 sentences).

#### Trade-offs: Pros and Cons

| Category | Pros | Cons |
| :--- | :--- | :--- |
| **Conversational Breadth** | Answers novel or open-ended visitor questions outside the fixed regex intents (170+ for Grimjaw). | Responses are generative rather than manually curated. |
| **Response Latency** | Keeps interactions conversational when unexpected questions arise. | Adds 500–1,500 ms roundtrip cloud network latency before neural TTS synthesis begins (compared to a cached deterministic intent, which adds under 100 ms after speech-to-text). |
| **Resource Usage** | Runs cloud inference only when local regex patterns fail to match (level 3 escalation). | Consumes external cloud API rate limits and token quotas. |
| **Network Reliability** | Automatically falls back to local canned responses if offline or if cloud APIs time out. | Requires stable internet connectivity and valid API keys (`GROQ_API_KEY` or `GEMINI_API_KEY`). |

#### Configuration Methods

| Method | Syntax | Scope |
| :--- | :--- | :--- |
| **Environment File** | `LLM_FALLBACK=true` in `.env` | Applies on daemon startup or service restart. |
| **CLI Argument** | `python3 main.py --llm-fallback` | Applies to foreground execution. |
| **Runtime Socket Control** | `python3 scripts/alsageist_ctl.py fallback on` | Toggles the running daemon immediately without restart. |

### 5.4 Wi-Fi Failover on Startup (`WIFI_FALLBACK_NETWORKS`)

On service startup, if the system cannot connect to its primary network or has no active internet connection:
1. Grimjaw vocalizes: *"WiFi network not found."*
2. NetworkManager scans the airwaves for visible SSIDs (`nmcli dev wifi list`).
3. AlsaGeist compiles candidates from saved NetworkManager connection profiles and the `WIFI_FALLBACK_NETWORKS` environment variable.
4. Candidates not physically visible in the scan are skipped to avoid connection timeouts.
5. For each visible candidate:
   - Grimjaw vocalizes: *"Attempting to connect to WiFi network {ssid}."*
   - AlsaGeist attempts connection via `nmcli`.
   - On success: Grimjaw vocalizes *"Attempting to connect to WiFi network {ssid} succeeded."*, updates the system to online mode, prefetches weather data, and resumes startup.
   - On failure: Grimjaw vocalizes *"Attempting to connect to WiFi network {ssid} failed."* and advances to the next visible candidate.
6. If all candidates fail or none are visible, AlsaGeist announces offline mode and starts the local offline dialogue engine.

#### 5.4.1 Method A: Adding Networks via `.env`

Add candidate networks to `WIFI_FALLBACK_NETWORKS` in `.env` as a semicolon-separated list:

```ini
# Semicolon-separated list of fallback Wi-Fi networks in SSID:PASSWORD format
WIFI_FALLBACK_NETWORKS="HomeNet:SecretPass; CoffeeShop:LattePass"
```

* **Passphrases with Delimiters:** Enclose the SSID or password in quotes if it contains colons or semicolons (for example, `'OfficeNet':'pass:word;123'`).
* **Open Networks:** Omit the password after the colon (for example, `GuestNet:`).

#### 5.4.2 Method B: Adding Networks via NetworkManager

Adding networks directly to NetworkManager stores credentials in `/etc/NetworkManager/system-connections/` (root-only mode `0600`) and makes them available to AlsaGeist automatically.

##### Objective: Connect and save a new Wi-Fi profile using `nmcli`.

Run the connection command on the Raspberry Pi:

```bash
sudo nmcli dev wifi connect "<SSID>" password "<PASSWORD>"
```

Expected output:

```text
Device 'wlan0' successfully activated with 'd4b8e89f-723a-4934-8c01-7fa38c928491'.
```

##### Objective: Assign connection priority to preferred networks.

Configure higher numerical priorities to prioritize a home or primary network over mobile hotspots:

```bash
sudo nmcli connection modify "<SSID>" connection.autoconnect-priority 10
```

##### Objective: Add or edit networks interactively using a text interface.

Launch the curses-based NetworkManager configuration tool:

```bash
sudo nmtui
```

Select **Activate a connection** to browse visible networks, or **Edit a connection** to manually enter hidden SSIDs and security keys.

#### 5.4.3 Listing Saved Wi-Fi Networks

##### Objective: Inspect all saved Wi-Fi profiles recognized by NetworkManager and AlsaGeist.

List active and saved Wi-Fi connection profiles:

```bash
nmcli -t -f NAME,TYPE con show | grep -E ':(802-11-wireless|wifi)$' | cut -d: -f1
```

Expected output:

```text
HomeNet
CoffeeShop
preconfigured
```

### 5.5 Configuring Operational Parameters in `.env`

Edit your `.env` file to select modes:

```ini
# Personality Profile
PERSONALITY=grimjaw

# Enable or disable dynamic LLM fallback for unrecognized questions
LLM_FALLBACK=true

# Optional Wi-Fi Fallback Networks
WIFI_FALLBACK_NETWORKS="HomeNet:SecretPass; CoffeeShop:LattePass"

# Diagnostic boot announcement (product name, version, button mode, Wi-Fi SSID, IP, volume)
VERBOSE_BOOT_ANNOUNCEMENT=true

# Cloud API Keys (Leave blank for 100% offline mode)
GROQ_API_KEY=gsk_your_groq_key_here
GEMINI_API_KEY=your_gemini_key_here

# Hardware Calibration
VOLUME=0.5
MIC_GAIN=1.5
VAD_THRESHOLD=0.0035

# Push-button mode: simple or advanced
BUTTON_MODE=simple
```

### 5.6 Interaction Logs & Privacy

| Setting | Default | Effect |
| :--- | :--- | :--- |
| `LOG_MAX_MB` | `5` | Size at which `logs/interactions.jsonl` and `logs/conversations.log` rotate |
| `LOG_BACKUPS` | `3` | Rotated copies kept per file (`.1` is the newest) |
| `LOG_TRANSCRIPTS` | `false` | `true` stores visitor speech and replies in the logs and prints them on the console; `false` stores `[not stored]` and prints `[TRANSCRIPT REDACTED]`. Timings, intents and audio levels are always logged |

* Log files are readable only by the user running AlsaGeist (mode 0600).
* In online mode each utterance is sent to the configured cloud service (Groq or Google) for transcription, and unrecognized questions go to the LLM. In offline mode audio stays on the device.

### 5.7 Under-Voltage and CPU Throttling (Raspberry Pi)

#### Objective: Recognize a weak power supply, understand its effect on response speed, and find the cause.

> [!IMPORTANT]
> When the power supply cannot hold the Raspberry Pi's voltage, the firmware throttles the CPU. Every CPU-bound step then runs slower: loading the voice model, synthesizing a new line, offline speech recognition, and starting playback. Nothing fails and no error appears; replies are only slower.

**Effect on a Raspberry Pi 3 Model B:**

| Condition | ARM clock |
| :--- | :--- |
| Normal | 1200 MHz |
| Throttled by under-voltage | 600 MHz |

Timings measured on a Raspberry Pi 3 Model B while it was throttled to 600 MHz:

| Step | Time |
| :--- | :--- |
| Loading the Piper voice model (`say.py` with a new phrase) | about 35 s |
| Synthesizing a new sentence | 11 to 13 s |
| Offline (Vosk) recognition of a short question | about 7 s |

#### Detect throttling

| Method | Command | What it shows |
| :--- | :--- | :--- |
| Service log (automatic) | `journalctl -u alsageist.service \| grep -i throttl` | Warnings written by the service (see below) |
| Firmware flags | `vcgencmd get_throttled` | Bit field; values and bits are listed below |
| Actual CPU clock | `vcgencmd measure_clock arm` | `600000000` when throttled, `1200000000` at full speed on a Raspberry Pi 3 Model B |
| Kernel log | `journalctl -k \| grep -i voltage` | Timestamped `Undervoltage detected!` and `Voltage normalised` events |
| Live alarm | `cat /sys/class/hwmon/hwmon*/in0_lcrit_alarm 2>/dev/null` | `1` while the supply is under-voltage, `0` otherwise |

Expected output on a throttled Raspberry Pi:
```text
$ vcgencmd get_throttled
throttled=0x50005
$ vcgencmd measure_clock arm
frequency(48)=600000000
$ journalctl -k | grep -i voltage
Oct 17 11:03:51 raspberrypi kernel: hwmon hwmon1: Undervoltage detected!
Oct 17 11:03:57 raspberrypi kernel: hwmon hwmon1: Voltage normalised
```

Values of `vcgencmd get_throttled`:

| Value | Meaning |
| :--- | :--- |
| `0x0` | No under-voltage or throttling since boot |
| `0x50000` | Under-voltage and throttling happened earlier since boot; not happening now |
| `0x50005` | Under-voltage and throttling are happening now, and have happened since boot |

Each bit:

| Bit | Value | Meaning |
| :--- | :--- | :--- |
| 0 | `0x1` | Under-voltage detected now |
| 1 | `0x2` | ARM frequency capped now |
| 2 | `0x4` | Currently throttled |
| 3 | `0x8` | Soft temperature limit active now |
| 16 | `0x10000` | Under-voltage has occurred since boot |
| 17 | `0x20000` | ARM frequency capping has occurred since boot |
| 18 | `0x40000` | Throttling has occurred since boot |
| 19 | `0x80000` | Soft temperature limit has occurred since boot |

> [!NOTE]
> `/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq` can report the maximum clock while the firmware has the CPU at half speed. Use `vcgencmd measure_clock arm` to read the real clock.

> [!NOTE]
> In the Docker deployment, run these commands on the host. The container image does not include `vcgencmd`.

#### Fix under-voltage

1. Use a power supply rated for the board (Raspberry Pi 3 Model B: 5 V, 2.5 A; see the [hardware overview](overview.md)).
2. Use a short, thick power cable, and power the board from a wall adapter, not a computer or hub port.
3. Disconnect USB devices that are not needed.
4. Reboot, then check `vcgencmd get_throttled` while the service is working, for example while it answers a question. Bits 16 to 19 stay set until the next boot, so `0x0` after a reboot under load confirms the fix.

#### Service warnings

The service reads the firmware flags once a minute and checks the kernel's under-voltage alarm every 2 seconds in between, so a dip that lasts only a few seconds (typical on a weak supply) is still reported at the next minute. Measured on a Raspberry Pi 3 Model B, the monitor, polling included, uses about 0.05% of one core. While the CPU is throttled or under-voltage it logs a warning at most every 15 minutes, even when the supply keeps dipping and recovering. After the CPU has stayed clear for 5 minutes it logs a notice, and the next problem warns immediately. A condition that happened earlier since boot is logged once.

| Setting | Default | Effect |
| :--- | :--- | :--- |
| `LOW_POWER_MONITOR` | `true` | `false` turns the whole monitor off: no log warnings, no polling, no spoken line |
| `THROTTLE_CHECK_SEC` | `60` | Seconds between checks; `0` also disables the monitor |
| `THROTTLE_WARN_SEC` | `900` | Minimum seconds between repeated warnings while throttling continues |
| `LOW_POWER_ANNOUNCE` | `true` | `false` turns off the spoken low-power line (the log warnings stay); has no effect when `LOW_POWER_MONITOR=false` |
| `LOW_POWER_ANNOUNCE_SEC` | `3600` | Minimum seconds between spoken low-power lines |

Example log lines (`journalctl -u alsageist.service`):
```text
Warning: CPU throttling: under-voltage detected, currently throttled, CPU 61.2C. Check the power supply and USB cable (the Pi 3 needs a solid 5 V, 2.5 A).
CPU is no longer throttled, CPU 55.0C.
Warning: since boot the CPU reported: under-voltage has occurred, throttling has occurred, CPU 55.0C. Check the power supply and USB cable (the Pi 3 needs a solid 5 V, 2.5 A).
```

* The monitor reads `vcgencmd get_throttled`, falling back to the kernel's under-voltage alarm. On machines with neither it does nothing.

#### Spoken low-power line

While the firmware reports under-voltage, the persona says one line from the profile's `low_power_lines` list out loud, such as "My power levels are low. I need to frighten more children to recharge."

| Rule | Behavior |
| :--- | :--- |
| Frequency | At most once per `LOW_POWER_ANNOUNCE_SEC` (one hour by default) |
| Trigger | Under-voltage detected since the last check; a thermal limit alone does not trigger it |
| Timing | Not spoken during a conversation or within 10 seconds of one, or while the display is asleep. The attempt is repeated at the next check, so a skipped line does not use up the hour |
| Wording | A random line from `low_power_lines` in the active personality profile. A profile without the list says a plain sentence about the power supply |

Turn it off in `.env`:
```ini
LOW_POWER_ANNOUNCE=false
```

After editing `low_power_lines`, run `python3 scripts/prewarm_cache.py --all` so the new lines play without a synthesis delay.

---

## 6. Audio Calibration & Noise Tuning

Environmental conditions (a quiet indoor testing room vs a front porch with wind, rustling leaves, and street traffic) require calibrating audio levels.

### 6.1 Volume Calibration

The AIY Voice HAT uses digital software volume attenuation:
* **Recommended Indoor / Bench Testing:** `VOLUME=0.4` to `0.5`
* **Recommended Outdoor Porch Prop:** `VOLUME=0.8` to `1.0`

Adjust via flag:
```bash
./main.py --volume 0.7
```

---

### 6.2 Microphone Input Sensitivity (`MIC_GAIN`)

`MIC_GAIN` multiplies raw audio buffer amplitudes before Voice Activity Detection evaluates energy levels:
* **Standard speaking distance (1–2 feet):** `MIC_GAIN=1.5` (Default)
* **Distanced visitors (4–6 feet away from the prop):** `MIC_GAIN=2.0` to `2.5`
* **Loud amplified surroundings:** `MIC_GAIN=1.0`

Adjust via flag:
```bash
./main.py --mic-gain 2.0
```

---

### 6.3 Voice Activity Threshold (`VAD_THRESHOLD`)

`VAD_THRESHOLD` sets the minimum Root Mean Square (RMS) energy needed to transition from `IDLE` to `LISTENING`:
* **Quiet indoor room:** `VAD_THRESHOLD=0.0025` (Very sensitive)
* **Standard porch installation:** `VAD_THRESHOLD=0.0035` (Default balance)
* **High-noise environments (wind, street traffic, ambient music):** `VAD_THRESHOLD=0.0045` to `0.0060`

Adjust via flag:
```bash
./main.py --threshold 0.0045
```

---

## 7. Personality Customization & Intent Management

### 7.1 Anatomy of a Personality Profile

Personalities live in `data/personalities/<name>.json`. A profile defines character identity, default voice, intent categories, and canned fallbacks (abridged here):

```json
{
  "personality": "grimjaw",
  "display_name": "Grimjaw the Crypt Skeleton",
  "description": "Sarcastic ancient crypt skeleton sentinel guarding Halloween candy bowl on the porch.",
  "voice": "en_GB-alan-medium",
  "startup_greeting": "I am Grimjaw, sentinel of the crypt. Step forward if ye dare!",
  "intents": [
    {
      "name": "candy_request",
      "patterns": [
        "\\bcan i (have|take) (some|one)\\b",
        "\\bwhere is the candy\\b"
      ],
      "responses": [
        "Go ahead, grab a treat! Just remember: greed attracts porch curses.",
        "Help yourself to ONE treat before my bony fingers snap shut!"
      ]
    }
  ],
  "fallbacks": [
    "Speak up, flesh-bag! I have no ears, just empty holes in my skull!"
  ],
  "low_power_lines": [
    "My power levels are low. I need to frighten more children to recharge."
  ]
}
```

`fallbacks`, `escalation_lines`, and `low_power_lines` are lists of lines the persona speaks; `low_power_lines` is spoken while the power supply is weak (see section 5.7).

---

### 7.2 Layered Personality Overrides (`<name>.override.json`)

#### Objective: Customize dialogue lines, greetings, or intents for a built-in personality without modifying the upstream profile.

To customize responses without maintaining a copy of the full 2,300-line personality profile (such as `data/personalities/grimjaw.json`), create a sparse override file named `data/personalities/<name>.override.json`.

When AlsaGeist loads a personality, it automatically discovers and layers `<name>.override.json` on top of the base profile:
* **Custom Intent Responses:** Overrides specified intents by `name`, replacing the default responses.
* **New Intents:** Appends any newly defined intents to the existing intent rules.
* **Top-Level Attributes:** Overrides scalar attributes (`startup_greeting`, `voice`, `description`) and merges dictionaries (`system_announcements`, `time_responses`).
* **Priority:** An intent marked `"prepend": true` is matched before the base intents. `add_intent.py` marks the intents it saves this way.
* **Preserves Upstream Updates:** Updating the software or pulling newer Docker images updates all base profile intents, scary stories, and fallbacks while preserving your local overrides. `add_intent.py` saves to this file (section 7.4).

#### Example: Overriding Grimjaw's Favorite Restaurant & Adding a Porch Greeting

Create `data/personalities/grimjaw.override.json`:

```json
{
  "startup_greeting": "Welcome, foolish mortals, to the crypt! Step forward for your treat!",
  "intents": [
    {
      "name": "favorite_restaurant",
      "responses": [
        "Spooky Slice Pizza! Their garlic knots are so pungent they could raise an army of the dead!"
      ]
    },
    {
      "name": "secret_porch_password",
      "patterns": [
        "\\bhocus pocus\\b"
      ],
      "responses": [
        "You spoke the magic words! Take a full-size chocolate bar, mortal!"
      ]
    }
  ]
}
```

After saving `data/personalities/grimjaw.override.json`, pre-warm the audio cache so the new responses play with zero latency:

```bash
# Bare metal
./scripts/prewarm_cache.py --all

# Docker
docker compose exec alsageist python3 scripts/prewarm_cache.py --all
```

---

### 7.3 Checking Existing Intents

#### Objective: Test whether a question is already matched by an existing intent rule.

```bash
./scripts/add_intent.py --check "Can I take two candies?"
```

Expected output:
```text
✅ MATCH FOUND:
   Intent Name: 'candy_quantity'
   Matched Regex: \bcan i (take|have|grab) (two|three|all|the whole bowl|more)\b
   Current Responses:
     "Strictly ONE piece! Touch a second and you're swapping places with me on this freezing porch. See how you like sitting out here all night!"
     "Only ONE piece per trick-or-treater! I may have no eyes, but I count every single wrapper."
     "One treat only! Greed attracts the wrath of the crypt."
```

Add `-p <name>` to check another personality, for example `-p jinglebones`.

---

### 7.4 Adding New Custom Dialogue (`add_intent.py`)

#### Objective: Add a new spoken question, intent regex, and character response.

1. Add a single intent with pre-warmed audio cache:

```bash
./scripts/add_intent.py \
  -q "Do you like pumpkins?" \
  -r "Pumpkins are fine, but they rot faster than my humor!" \
  --no-llm --prewarm
```

Expected output:
```text
------------------------------------------------------------
✅ Intent Constructed: 'like_pumpkins'
------------------------------------------------------------
Match Patterns:
  • \bdo\ you\ like\ pumpkins\b
  • \blike\b.*\bpumpkins\b
  • \b(favorite|best|like)\b.*\bpumpkins\b
  • \bwhat('s| is) (your|his) favorite pumpkins\b

Current Responses:
  "Pumpkins are fine, but they rot faster than my humor!"

Saved to: '/home/pi/alsageist/data/personalities/grimjaw.override.json'
Total intents in profile 'grimjaw': 178
Pre-warming audio cache complete.
------------------------------------------------------------
```

`--no-llm` skips LLM-assisted pattern generation. If the question already matches an intent, the tool reports the collision and lists `--append`, `--overwrite` and `--force`. Add `--dry-run` to preview an intent without saving it, and `-p <name>` to choose the personality (the default is `$PERSONALITY` or `grimjaw`).

> [!NOTE]
> New intents are saved in `data/personalities/<name>.override.json` (section 7.2), not in the base profile. Updates and new Docker images replace the base profile and leave the override file in place. In Docker the file is in the mounted `data` volume. A new intent is matched before the built-in ones. When a question already matches an intent, `--append` adds the response to the override file, and `--overwrite` replaces that intent there. `-p <path>` with a path to a profile file edits that file directly. A name that is not installed creates `data/personalities/<name>.json`.

2. Run the interactive intent builder wizard:

```bash
./scripts/add_intent.py --interactive
```

---

### 7.5 Pre-Warming Dialogue Audio Cache (`prewarm_cache.py`)

#### Objective: Pre-render neural voice audio arrays for zero-latency response on Raspberry Pi.

On Raspberry Pi 3 hardware, synthesizing a new phrase on the CPU takes 4–6 seconds. Pre-warming pre-renders audio to disk cache (`models/cache/*.npy`) so playback starts within about 100 milliseconds.

For a personality with songs, the script also renders every song into `models/cache/songs/`.

1. Pre-warm dialogue on bare metal:

```bash
# The first 25 phrases only
./scripts/prewarm_cache.py

# All responses across all intents (about 350 phrases for Jinglebones, about 400 for Grimjaw)
./scripts/prewarm_cache.py --all
```

The script renders the personality in `$PERSONALITY` (default `grimjaw`); `-p <name>` chooses another. It takes 30 to 50 minutes for all of a personality's phrases on a Raspberry Pi 3.

2. Pre-warm dialogue inside Docker container:

```bash
docker compose exec alsageist python3 scripts/prewarm_cache.py --all
```

3. Check the number of cached response arrays:

```bash
ls -1 models/cache/*.npy | wc -l
```

Expected output: a number of about 350 to 400 for one personality, more when several personalities are rendered.

---

### 7.6 Built-In Personalities

| Personality | Display name | Setting | Voice | Download |
| :--- | :--- | :--- | :--- | :--- |
| `grimjaw` | Grimjaw the Crypt Skeleton | Halloween porch guardian; sarcastic | `en_GB-alan-medium` (single speaker) | `python3 scripts/download_model.py --voice alan` |
| `jinglebones` | Jinglebones the Christmas Skeleton | Christmas hearth greeter; jolly and welcoming | `en_GB-vctk-medium`, speaker 104 | `python3 scripts/download_model.py --voice vctk` |

#### Objective: Run Jinglebones.

> [!NOTE]
> On a new Docker installation, run `./scripts/setup_docker.sh --personality jinglebones` (see the [Docker guide](getting_started_rpi_docker.md#4-automated-setup)). The steps below apply to bare metal and to switching later.

**Starting Host & Directory:** Raspberry Pi, `~/alsageist` (the directory that holds `docker-compose.yml` for Docker)

1. Set the personality in `.env`:

```ini
PERSONALITY=jinglebones
```

2. Install the voice.

   - **Docker:** the container downloads the voice at start when `PERSONALITY=jinglebones` (about 77 MB, SHA-256 verified).
   - **Bare metal:** run the download once.

```bash
python3 scripts/download_model.py --voice vctk
```

Expected output:
```text
Downloading https://huggingface.co/rhasspy/piper-voices/resolve/c10ece1aade47bb51c153c893d14e5bf8e5b7117/en/en_GB/vctk/medium/en_GB-vctk-medium.onnx -> /home/pi/alsageist/models/piper/en_GB-vctk-medium.onnx
Successfully saved /home/pi/alsageist/models/piper/en_GB-vctk-medium.onnx (SHA-256 verified)
Downloading https://huggingface.co/rhasspy/piper-voices/resolve/c10ece1aade47bb51c153c893d14e5bf8e5b7117/en/en_GB/vctk/medium/en_GB-vctk-medium.onnx.json -> /home/pi/alsageist/models/piper/en_GB-vctk-medium.onnx.json
Successfully saved /home/pi/alsageist/models/piper/en_GB-vctk-medium.onnx.json (SHA-256 verified)
```

3. Pre-warm the dialogue audio (section 7.5) for the new persona:

```bash
PERSONALITY=jinglebones ./scripts/prewarm_cache.py --all
```

> [!NOTE]
> Hot-swapping to `jinglebones` (section 3.6) requires the voice files to be installed already. The container downloads them only when it starts with `PERSONALITY=jinglebones`.

#### Objective: Add Jinglebones to an installation that already runs Grimjaw.

| Item | Result of the upgrade |
| :--- | :--- |
| New image or pulled code | Adds the Jinglebones profile, speaker support, and the `--voice vctk` download. Grimjaw stays active: `PERSONALITY` in `.env` is unchanged. |
| Jinglebones voice (`en_GB-vctk-medium`, about 77 MB) | Not part of the image. Installed once into `models/piper/` on the host. |
| Switching to Jinglebones (by voice or with `alsageist_ctl.py personality jinglebones`) | Takes effect at once and is remembered across restarts and reboots (section 3.6). |
| `PERSONALITY` in `.env` | The starting personality until a switch is saved. A saved switch takes priority. |
| Grimjaw's profile, overrides, voice, audio cache, and logs | Unchanged. Cached audio is stored per voice and speaker, so the two personalities never share entries. |

**Docker**

**Starting Host & Directory:** Raspberry Pi, `~/alsageist` (the directory that holds `docker-compose.yml`)

1. Pull the repository files and new image, then recreate the container (it continues as Grimjaw):

```bash
cd ~/alsageist
git pull origin main
docker compose pull
docker compose up -d --remove-orphans
```

2. Install the Jinglebones voice once:

```bash
docker exec alsageist python3 scripts/download_model.py --voice vctk
```

Expected output:
```text
Successfully saved /app/models/piper/en_GB-vctk-medium.onnx (SHA-256 verified)
Successfully saved /app/models/piper/en_GB-vctk-medium.onnx.json (SHA-256 verified)
```

3. Switch to Jinglebones, by voice (*"alsageist, switch to Jinglebones"*, then *"yes"*) or with the command:

```bash
docker exec alsageist python3 scripts/alsageist_ctl.py personality jinglebones
```

Expected output:
```text
✅ Personality switched to 'Jinglebones the Christmas Skeleton'.
```

The choice is remembered across restarts and reboots.

4. Pre-render the dialogue audio (section 7.5):

```bash
docker exec alsageist python3 scripts/prewarm_cache.py --personality jinglebones --all
```

5. Verify the active personality:

```bash
docker exec alsageist python3 scripts/alsageist_ctl.py status
```

Expected output (line shown):
```text
  Active Persona:    Jinglebones the Christmas Skeleton (jinglebones)
```

> [!NOTE]
> To return to Grimjaw, run the step 3 command with `grimjaw`, or say *"alsageist, switch to Grimjaw"*.

**Bare metal**

**Starting Host & Directory:** Raspberry Pi, `~/alsageist`

1. Follow the update procedure in the bare-metal guide (pull, update dependencies). Do not restart yet.
2. Install the Jinglebones voice once:

```bash
python3 scripts/download_model.py --voice vctk
```

3. Restart the service so it runs the updated code, then switch, by voice (*"alsageist, switch to Jinglebones"*, then *"yes"*) or with the command:

```bash
sudo systemctl restart alsageist.service
./scripts/alsageist_ctl.py personality jinglebones
```

The choice is remembered across restarts and reboots.

4. Pre-render the dialogue audio:

```bash
./venv/bin/python3 scripts/prewarm_cache.py --personality jinglebones --all
```

**Troubleshooting**

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `Failed to switch personality: Piper model not found at .../en_GB-vctk-medium.onnx` | The voice is not installed. Grimjaw keeps running. | Run the voice download (step 2). |
| `Personality profile not found: 'jinglebones'` | The container still runs the old image, or the checkout is not updated. | `docker compose pull` and recreate, or `git pull origin main`. |
| A `PERSONALITY` change in `.env` has no effect | A personality switched at run time is remembered and takes priority. | Switch with the command or by voice, or run `rm data/active_personality.json` and restart. |
| The container restarts repeatedly after setting `PERSONALITY=jinglebones` | The voice is missing and the container cannot reach the internet to download it. | Set `PERSONALITY=grimjaw`, recreate the container, then install the voice (step 2) before switching. |
| `invalid choice: 'vctk'` from `download_model.py` | The script is from before the upgrade. | Update the image (Docker) or run `git pull origin main` (bare metal). |

#### Objective: Choose a speaker in a multi-speaker voice.

A voice model with several speakers (such as `en_GB-vctk-medium`) takes a speaker number in the profile's `voice_settings`:

```json
"voice": "en_GB-vctk-medium",
"voice_settings": {"tempo": 1.15, "noise": 0.85, "speaker": 104}
```

| Field | Meaning |
| :--- | :--- |
| `speaker` | Speaker number within the voice model. Omit it for a single-speaker voice. |
| `prompt_rules` | Optional text that replaces the shared spoken-dialogue rules in the LLM system prompt. |
| `songs` | Song ids the personality may play on request (`["*"]` means every installed song; section 4.4). Omit it for a personality without songs. |

The speaker numbers are listed under `speaker_id_map` in `~/alsageist/models/piper/en_GB-vctk-medium.onnx.json` on the Raspberry Pi.

**Starting Host & Directory:** Raspberry Pi, `~/alsageist`

To change the speaker for Jinglebones, create `data/personalities/jinglebones.override.json` (section 7.2). The base profile is part of the image or the checkout and is not edited.

```json
{
  "voice_settings": {"speaker": 12}
}
```

Restart the container or the service to apply the change. Docker: `docker compose restart`. Bare metal: `sudo systemctl restart alsageist.service`.

---

## 8. Standalone Utilities

### 8.1 Direct Speech Testing (`scripts/say.py`)

#### Objective: Test local Piper neural voice output directly through the speaker.

| Goal | Command |
| :--- | :--- |
| Speak a line through the running service (fastest; reuses its loaded voice) | `python3 scripts/alsageist_ctl.py say "Testing."` |
| Speak via CLI (automatically delegates to running daemon if active, or plays directly if not) | `python3 scripts/say.py "Testing."` |
| Force direct hardware playback without delegating to running daemon | `python3 scripts/say.py "Testing." --direct` |
| Preview a voice, personality, tempo, or volume without touching the service | `python3 scripts/say.py "Testing." --tempo 1.3 --direct` |

```bash
python3 scripts/say.py "Halt! Who dares disturb the crypt?"
```

Specify custom volume:
```bash
python3 scripts/say.py "Testing volume." --volume 0.5
```

Show how long each phase took:
```bash
python3 scripts/say.py "Testing speed." --debug
```

Expected output when the phrase is already in the audio cache (Raspberry Pi 3):
```text
Grimjaw the Crypt Skeleton speaking (volume=0.4): "Testing speed."
Timing (--debug):
  python imports       1.61 s   51.0%  numpy, sounddevice, project modules
  load personality     0.66 s   20.8%
  resolve voice        0.00 s    0.0%
  init audio           0.00 s    0.0%
  load voice model     0.00 s    0.0%  skipped (phrase was cached)
  synthesize           0.01 s    0.2%  disk cache hit
  playback             0.88 s   27.9%  0.72 s of audio
  total                3.15 s
```

Expected output when the phrase is new (Raspberry Pi 3):
```text
  load voice model    35.31 s   59.3%  en_GB-alan-medium.onnx
  synthesize          12.93 s   21.7%  synthesized (cache miss)
```

| Phase | What it covers |
| :--- | :--- |
| `python imports` | Loading numpy, sounddevice, and the project modules |
| `load voice model` | Creating the ONNX Runtime session for the Piper voice. `say.py` loads it only when the phrase is not cached; the running service loads it once at startup |
| `synthesize` | Text to audio, or `disk cache hit` when the phrase is already in `models/cache` |
| `playback` | Time to play the clip, including its length |

> [!NOTE]
> Loading the voice took about 35 seconds on a Raspberry Pi 3 whose CPU was throttled to 600 MHz (see section 5.7). Phrases pre-warmed with `scripts/prewarm_cache.py` skip it.

---

### 8.2 Dynamic Personality Prompt Catalog (`scripts/summarize_personality.py`)

#### Objective: Inspect, search, or export the catalog of supported questions and answers for any character personality.

1. Display all supported dialogue intents and sample questions for Grimjaw:

```bash
python3 scripts/summarize_personality.py --personality grimjaw
```

2. Filter to candy bowl rules or costume questions:

```bash
python3 scripts/summarize_personality.py --personality grimjaw --category candy
```

3. Export a complete character markdown reference doc:

```bash
python3 scripts/summarize_personality.py --personality grimjaw -o docs/grimjaw_catalog.md
```

---

## 9. Related Guides

* **[Project & Hardware Overview](overview.md):** Complete hardware specifications, AIY Voice Kit pinouts, acoustic decoupling, and OS flashing.
* **[Getting Started with Docker on Raspberry Pi](getting_started_rpi_docker.md):** Automated containerized deployment, external volume layout, and container lifecycle.
* **[Getting Started on Bare Metal](getting_started_rpi_bare_metal.md):** Native Python virtual environment setup, ALSA full-duplex configuration, and systemd service installation.
* **[Design Specification](design_spec.md):** Technical design specification covering electrical interfaces, acoustic performance budgets, and operational architecture.
