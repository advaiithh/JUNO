# JUNO - Private Agentic AI Desktop Assistant

JUNO is a voice-controlled AI **agent** that runs entirely on your own computer. It lives on your
desktop as an animated orb: log in with your face (plus a blink to prove you're live), then say
**"Hey JUNO"** or press **Ctrl+Alt+J** from any app. JUNO decides what to do - it chooses among 29
tools to control the volume, read your screen, set reminders, search the web, find files, check the
weather and more - shows every step it takes, **asks before doing anything risky**, and answers
with a natural voice. Nothing leaves your PC except optional lookups (weather, Wikipedia, openFDA).

**Speed:** from the end of your sentence to JUNO's first spoken word takes about **1 second**
(median 1.06 s on a laptop with a 4 GB GPU; it was 8.6 s before the optimisations described below).

| Part | Technology |
|---|---|
| Agent | Ollama tool calling (`llama3.2:3b`, GPU), 29 tools, relevance guards, confirmation before risky actions, streamed events |
| Reflex layer | Strict rules turn common commands into tool calls with **no LLM call** (answers in ~0.2 s) |
| Speech-to-text | faster-whisper: `base.en` first (0.6 s), `small` if unsure, Malayalam model, auto language detection |
| Wake word | "Hey JUNO" via `tiny.en` (0.3 s) - other speech is dropped, never stored |
| Text-to-speech | Piper, spoken sentence by sentence while the answer is still being written |
| Face login | dlib ResNet embeddings + blink liveness check, streamed (< 5 s) |
| Desktop app | pywebview (frameless always-on-top window) + pystray tray icon + global hotkey |
| UI | Animated canvas orb, live agent timeline, confirm cards, latency HUD (`ui/desktop.html`) |
| Server | FastAPI, NDJSON event streams, session-token security |

## How a request flows

```
                        +--> reflex skills (skills.py) -----------------------+  0 LLM calls
  voice / text -------->|    "volume to 30", "pause", "battery", "timer 5 min"  |
  (Hey JUNO, tap,       |                                                       v
   Ctrl+Alt+J)          +--> LLM agent (agent.py): sees only the tools whose  run tool
                        |    guard matches the request; streams its answer       |
                        |         |                         risky? --> asks "Allow?" first
                        |         +--> tool call --> guard --> run tool            |
                        |                                                          v
                        +----------------------------------> reply from the tool's own template
                                                              (replies.py) - no 2nd LLM call
  every finished sentence is spoken at once (Piper) while the rest is still being written
```

What made it fast (measured, not guessed):

| Finding | Fix | Effect |
|---|---|---|
| Every tool request cost two LLM calls | Reflex rules for common commands + replies written from templates | tool requests 5-38 s -> ~0.2 s |
| `localhost` -> IPv6 attempt, 2 s fallback on Windows | Ollama at `127.0.0.1`, one reused connection | -2.1 s |
| Ollama reloaded the model when options changed | identical options everywhere, `keep_alive` 60 min | -2-3 s per switch |
| The laptop GPU powers down after ~15 s idle; the next request pays 2-3 s | Keep-warm heartbeat every 7 s while JUNO is in use | idle penalty gone |
| `base.en` equals `small.en` on accuracy for commands (5.3% vs 5.3% word errors) at 3x the speed | Fast model first, `small` only when unsure | STT 3 s -> 0.9 s |
| Replies waited for the whole answer | Stream tokens; speak each finished sentence (first chunk may end at a comma) | long answers start in ~0.7 s |

## Project structure

```
juno_desktop.py      Desktop app: window, tray icon, Ctrl+Alt+J hotkey (JUNO_Desktop.bat)
server.py            FastAPI server: login, speech pipeline, streaming endpoints, routing
agent.py             Streaming agent: guards, tool loop, confirmation, template replies
skills.py            Reflex layer: strict command patterns -> tool calls (no LLM)
replies.py           Spoken reply, icon and confirmation question for every tool
tools.py             Everyday, memory, camera and medicine tools
pc_tools.py          PC tools: volume, brightness, media, web, reminders, screen, files,
                     screenshots, notes, lock, close app, weather, Wikipedia, briefing
wake.py              "Hey JUNO" wake phrase detection
face_auth.py         Face login (identity + blink liveness), shared face store
register_face.py     Register / list / delete people who may log in
voice_manager.py     Download Piper voices (python voice_manager.py --lang ml hi)
languages.py         The 21 supported languages and their voices
ui/auth.html         Face login page
ui/desktop.html      The assistant UI (desktop window and browser)
ui/index.html        Simple voice page (legacy)
START_JUNO.bat       One-click start in the browser (start_juno.sh on Linux/macOS)
piper/               Piper TTS engine + voices
face_tracking.py     Optional room-occupancy tracker (uses deepsort_utils/)
download_person_model.py, notebook_utils.py   Download the tracker's OpenVINO model
hardware/            Arduino sketch (servo)
```

## Setup (Windows)

1. **Python environment**
   ```powershell
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   pip install face-recognition --no-deps
   ```
   `requirements.txt` installs a prebuilt dlib (`dlib-bin`); `--no-deps` stops pip
   from trying to compile dlib from source. On Linux/macOS install `cmake` first
   and run `pip install face-recognition` normally.

2. **Ollama** - install from https://ollama.com, then:
   ```powershell
   ollama pull llama3.2:3b
   ```

3. **Piper TTS** - download `piper_windows_amd64.zip` from
   https://github.com/rhasspy/piper/releases and extract it so that
   `piper/piper.exe` and its `.dll` files sit in the `piper/` folder (only needed
   as a fallback - `piper-tts` from requirements.txt is used when installed). Then pick an
   English voice, and add voices for other languages:
   ```powershell
   python voice_manager.py
   python voice_manager.py --lang ml hi kn
   python voice_manager.py --list
   ```
   For Malayalam speech *input*, also download the fine-tuned model (785 MB), which JUNO
   uses automatically for Malayalam:
   ```powershell
   python -c "from huggingface_hub import snapshot_download; snapshot_download('smcproject/vegam-whisper-medium-ml-int8')"
   ```

4. **Register your face** (good light, look at the camera):
   ```powershell
   python register_face.py
   ```
   Run it again to add family members. `python register_face.py --list` /
   `--delete NAME` manage the list. Faces are stored in `registered_faces.json`
   (personal data - it is git-ignored).

## Run as a desktop app (recommended)

Double-click **JUNO_Desktop.bat** (no console window), or `venv\Scripts\python juno_desktop.py`.

- A window appears in the bottom-right corner, always on top. Log in with your face once.
- **Talk:** tap the orb or press **Ctrl+Alt+J** from any app, speak, and JUNO stops listening when you pause.
- **Hands-free:** turn on *Hands-free* (⚙ settings) and just say **"Hey JUNO, what time is it?"**.
  Say only "Hey JUNO" and it answers "Yes?" and listens; after any answer you have 7 seconds to
  follow up *without* repeating the wake word (the ring around the orb counts down).
- **Interrupt:** press **Esc**, tap the orb, or (beta, in settings) start talking while JUNO speaks.
- **Confirm:** risky actions (lock the PC, close an app) show an *Allow / Deny* card - or say "yes" / "no".
- The activity panel shows which route answered (⚡ Reflex, 🧠 Agent, 💬 Chat, 🛡 Confirm), every tool
  call with its arguments and timing, and the number of LLM calls. The ⚡ pill shows the time to first word.
- **—** hides JUNO to the tray; the tray menu has Show / Talk / Always on top / Quit.
- Logs: `logs/juno_desktop.log`. Change the hotkey with `JUNO_HOTKEY`, e.g. `ctrl+shift+space`.

### What you can ask

| Say | Tool | Route |
|---|---|---|
| "Turn the volume down to 30" · "Mute" · "Louder" | `set_volume` | reflex |
| "Make the screen brighter" · "Brightness 60" | `set_brightness` | reflex |
| "Pause the music" · "Next song" | `media_control` | reflex |
| "Open YouTube" · "Search YouTube for lofi music" · "Google best pizza" | `open_website`, `web_search` | reflex |
| "Remind me in 10 minutes to stretch" · "Set a 5 minute timer" | `set_reminder` (spoken when due) | reflex |
| "What is 25 times 4?" · "15 percent of 240" | `calculator` | reflex |
| "What time is it?" · "Open notepad and calculator" | `get_datetime`, `open_app` | reflex |
| "How much battery do I have?" | `system_status` | reflex |
| "Take a screenshot" · "Make a note that the viva is Monday" | `take_screenshot`, `create_note` | reflex |
| "Find my resume and then open the first one" | `find_files`, `open_file` | reflex |
| "Good morning" / "Give me my briefing" | `daily_briefing` (time, battery, reminders, weather) | reflex |
| "What's the weather?" · "Weather in Tokyo" | `get_weather` (remembers your city) | reflex |
| "What's on my screen?" · "Explain this error" | `read_screen` (local vision model `gemma3:4b`) | reflex |
| "Lock the computer" · "Close notepad" | `lock_computer`, `close_app` - **asks first** | reflex + confirm |
| "Tell me about Alan Turing" | `wiki_summary` (Wikipedia) | agent |
| "Summarise what I copied" | `read_clipboard` | agent |
| "Can I take ibuprofen with warfarin?" · "I have chest pain" | `check_drug_interactions`, `check_red_flags` (demo rules, not medical advice) | agent |
| "Remember that I live in Kochi" · "Who's in front of the camera?" | `remember_fact`, `who_is_here`, `look_at_camera` | agent |
| anything else ("Who wrote Hamlet?") | answered by the LLM, streamed | chat |

`read_screen` and `look_at_camera` need `ollama pull gemma3:4b`; on a 4 GB GPU the first use
takes ~10-15 s while the vision model loads.

## Run in the browser

Double-click **START_JUNO.bat**, or:

```powershell
venv\Scripts\python server.py
```

Open http://127.0.0.1:8000 - look at the camera and **blink once** to log in (about a second after the
blink; every attempt is decided within 5 seconds). You get the same assistant UI as the desktop window.

## Languages

The language menu starts on **Auto-detect**, which chooses between English and every
language you have a voice for. You can also pick one of the 21 languages directly
(English, Malayalam, Hindi, Tamil, Telugu, Kannada, Bengali, Marathi, Gujarati, Urdu,
Arabic, Spanish, French, German, Italian, Portuguese, Russian, Chinese, Japanese,
Korean, Turkish). JUNO answers in the language you spoke; without a voice for that
language the answer is shown as text only.

| Setting (environment variable) | Default | Purpose |
|---|---|---|
| `JUNO_WHISPER_MODEL` | `small` | Main speech model (`base` faster, `medium` more accurate) |
| `JUNO_WHISPER_MODEL_ML` | `smcproject/vegam-whisper-medium-ml-int8` | Malayalam speech model |
| `JUNO_LANGUAGE_DETECT_MODEL` | `base` | Model that picks the language in Auto mode |
| `JUNO_OLLAMA_MODEL` | `llama3.2:3b` | Chat model. `gemma3:4b` answers better in Malayalam but needs more GPU memory (slower on 4 GB GPUs); `llama3.2:1b` uses the least memory |
| `JUNO_PORT` | `8000` | Server port |
| `JUNO_FAST_STT_MODEL` | `base.en` | Fast English speech model tried first (`""` = always use the main model) |
| `JUNO_FAST_STT_MIN_LOGPROB` | `-0.8` | Confidence below which the main model re-transcribes |
| `JUNO_KEEP_WARM_SECONDS` | `7` | Heartbeat that keeps the GPU awake between questions (`0` = off) |
| `JUNO_KEEP_WARM_WINDOW` | `900` | Stop the heartbeat after this many idle seconds |
| `JUNO_AGENT` | `1` | `0` = plain chat without tools |
| `JUNO_HOTKEY` | `ctrl+alt+j` | Global hotkey of the desktop app |
| `JUNO_VISION_MODEL` | `gemma3:4b` | Model for screen and camera questions |

You can test face login from the terminal with `python face_auth.py`.

## How JUNO decides

1. **Reflex skills** (`skills.py`): whole-sentence patterns for common commands. A match runs the tool
   immediately - no language model is involved, so these answer in a fraction of a second. A pattern
   must match the *entire* sentence, so "How are you today?", "Explain calculus" or "Who wrote Hamlet?"
   are never mistaken for commands.
2. **Agent** (`agent.py`): everything else goes to the LLM, which is shown only the tools whose guard
   matches the request (small models over-use tools). If a request cannot be answered without real data
   (battery, volume...) and the model skips the tool, it is re-asked once.
3. **Chat**: general questions are answered by the LLM and spoken as they are written.

Risky tools (`lock_computer`, `close_app`) never run on their own: the agent asks first and acts only
after an explicit yes. An action waits 90 seconds, and any other request cancels it.

Tests I used while building it (kept out of the repo): 105 reflex phrases (67 must match, 38 must not),
22 spoken wake-word cases in two voices, guard checks for look-alike words ("**photo**synthesis",
"**ram**" in "program"), and an end-to-end timing run on 8 spoken requests.

## Security

- Every API endpoint (chat, speech, audio, memory) requires a valid login token;
  the browser cannot skip the login page.
- Login needs a registered face **and** a blink, so a printed photo or a still
  picture on a phone is rejected. (A video of you blinking could still fool it.)
- Sessions expire after 30 minutes of inactivity (12 hours at most).
- The server listens on `127.0.0.1` only, rejects other host names and sends no
  CORS headers, so other websites cannot read JUNO's responses.
- Generated speech is served only from `audio_out/` under random names and
  deleted after 10 minutes.
- To run without face login (e.g. no webcam), start with `JUNO_REQUIRE_AUTH=0`:
  ```powershell
  $env:JUNO_REQUIRE_AUTH = "0"; venv\Scripts\python server.py
  ```

## Optional: room-occupancy tracker

```powershell
pip install openvino scipy tqdm
python download_person_model.py
python face_tracking.py
```

Detects people, recognises registered faces and logs entries / exits to `logs/`.

## Troubleshooting

| Problem | Fix |
|---|---|
| "Cannot connect to Ollama" | Start Ollama (`ollama serve`) and pull the model |
| Mic permission denied | Click the lock icon in the address bar, allow the microphone, refresh |
| Login keeps asking to blink | Face the camera in even light and blink once, normally, during the 3-second capture |
| "Face not recognised" | Re-register in the same lighting you use JUNO in |
| No voice output | Check `piper/piper.exe`, its `.dll` files and a voice in `piper/voices/` |
| Camera not opening | Close other apps using the camera (Teams, Zoom, Camera app) |

## Authors

- [@jinto-joseph](https://github.com/jinto-joseph)
- [@advaiithh](https://github.com/advaiithh)
