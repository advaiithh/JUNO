# JUNO - Private AI Desktop Agent with Face Login

JUNO is a voice-controlled AI **agent** that runs entirely on your own computer. It lives on
your desktop as a floating orb: log in with your face (plus a blink to prove you're live),
press **Ctrl+Alt+J** from any app and talk. JUNO decides which of its 22 tools to use - it can
change the volume, read your screen, set reminders, search YouTube, find files and more - and
answers with a natural voice. No cloud services are needed.

| Part | Technology |
|---|---|
| Speech-to-text | faster-whisper `small` (+ a Malayalam fine-tuned model), auto language detection |
| Brain | Ollama (`llama3.2:3b` by default, runs on the GPU) |
| Text-to-speech | Piper (`piper-tts`), one voice per language |
| Face login | dlib ResNet face embeddings (`face_recognition`) + blink liveness check, streamed (< 5 s) |
| Agent | Ollama tool calling, 22 tools with relevance guards, every step shown in the UI |
| Desktop app | pywebview (frameless always-on-top orb) + pystray tray icon + global hotkey |
| Server / UI | FastAPI + web UI (the same pages run in the desktop app and the browser) |
| Optional | Room-occupancy tracker (OpenVINO person detection + DeepSORT) |

## Project structure

```
juno_desktop.py      Desktop app: orb window, tray icon, Ctrl+Alt+J hotkey (JUNO_Desktop.bat)
server.py            FastAPI server: login, speech-to-text, agent, text-to-speech, commands
agent.py             Agent loop: LLM -> tool calls -> guard -> run tool -> result back to the LLM
tools.py             Everyday, memory, camera and medicine tools
pc_tools.py          PC-control tools: volume, brightness, media, web, reminders, screen, files...
face_auth.py         Face login (identity + blink liveness), shared face store
register_face.py     Register / list / delete people who may log in
voice_manager.py     Download Piper voices (python voice_manager.py --lang ml hi)
languages.py         The 21 supported languages and their voices
ui/auth.html         Face login page
ui/desktop.html      The floating orb (desktop app)
ui/index.html        Full voice assistant page (browser)
START_JUNO.bat       One-click start on Windows (start_juno.sh on Linux/macOS)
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

- A small orb window appears in the bottom-right corner, always on top. Log in with your face once.
- **Ctrl+Alt+J** from any app (or tap the orb) - speak - JUNO stops listening when you pause.
- You can also type in the box. Tool chips under each answer show what JUNO did.
- **—** hides JUNO to the tray; the tray icon has Show / Talk / Always on top / Quit.
- Logs: `logs/juno_desktop.log`. Change the hotkey with `JUNO_HOTKEY`, e.g. `ctrl+shift+space`.

### What you can ask

| Say | Tool |
|---|---|
| "Turn the volume down to 30" · "Mute" | `set_volume` |
| "Make the screen brighter" | `set_brightness` |
| "Pause the music" · "Next song" | `media_control` |
| "Open YouTube" · "Search YouTube for lofi music" | `open_website`, `web_search` |
| "Remind me in 10 minutes to stretch" · "Set a 5 minute timer" | `set_reminder` (spoken when due) |
| "What's on my screen?" · "Explain this error" | `read_screen` (local vision model `gemma3:4b`) |
| "Summarise what I copied" | `read_clipboard` |
| "How much battery do I have?" | `system_status` |
| "Find my resume" → "Open the first one" | `find_files`, `open_file` |
| "Remember my favourite colour is blue" | `remember_fact` / `recall_facts` |
| "Who's in front of the camera?" · "What am I holding?" | `who_is_here`, `look_at_camera` |
| "What is 1234 times 5678?" · "What time is it?" | `calculator`, `get_datetime` |

`read_screen` and `look_at_camera` need `ollama pull gemma3:4b`; on a 4 GB GPU the first use
takes ~10-15 s while the vision model loads.

## Run in the browser

Double-click **START_JUNO.bat**, or:

```powershell
venv\Scripts\python server.py
```

Open http://localhost:8000 - look at the camera and **blink once** to log in (it
unlocks about a second after the blink; each attempt is decided within 5 seconds).
Then tap the microphone and speak - recording **stops by itself** when you pause
(about 1 second of silence). The **Lock** button logs you out.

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

You can test face login from the terminal with `python face_auth.py`.

## Voice commands

Handled instantly (no LLM); anything else goes to the AI:

| Say | Action |
|---|---|
| "What time is it?" / "What's the date?" | Tells the time / date |
| "Open notepad and calculator" | Opens apps (notepad, calculator, file explorer, browser/chrome, terminal/cmd) |
| "What song is this?" | Suggests how to identify the song |
| "Clear memory" / "Forget everything" | Clears the conversation history |

Commands only trigger on whole phrases, so "How are you today?" or "Explain
calculus" go to the AI instead of reading the date or opening Calculator.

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
