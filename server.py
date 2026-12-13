# -*- coding: utf-8 -*-
from fastapi import FastAPI, File, UploadFile, Depends, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from typing import List, Optional
import requests
import os
import re
import sys
import json
import time
import secrets
import threading
import subprocess
import tempfile
import platform
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np

# Ensure UTF-8 encoding for Windows console
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

BASE_DIR = Path(__file__).resolve().parent

# Import face authentication module
try:
    from face_auth import verify_sequence, load_people
    FACE_AUTH_AVAILABLE = True
    print("[OK] Face authentication module loaded")
except Exception as e:
    FACE_AUTH_AVAILABLE = False
    print(f"[WARNING] Face authentication not available: {e}")

# Login is required unless explicitly turned off with JUNO_REQUIRE_AUTH=0
REQUIRE_AUTH = os.getenv("JUNO_REQUIRE_AUTH", "1") != "0"
SESSION_IDLE_SECONDS = 30 * 60      # log out after 30 minutes without activity
SESSION_MAX_SECONDS = 12 * 60 * 60  # and always after 12 hours
MAX_AUTH_ATTEMPTS_PER_MIN = 20
MAX_AUTH_FRAMES = 40
MAX_FRAME_BYTES = 2 * 1024 * 1024

try:
    from faster_whisper import WhisperModel
    STT_AVAILABLE = True
    # Use BASE model for better accuracy with good speed (2-3s for typical audio)
    stt_model = WhisperModel("base", device="cpu", compute_type="int8", num_workers=4)
    print("[OK] Whisper model loaded: BASE (balanced accuracy & speed)")
except ImportError:
    STT_AVAILABLE = False
    print("[WARNING] faster_whisper not installed. STT features disabled.")
except Exception as e:
    STT_AVAILABLE = False
    print(f"[WARNING] Could not load Whisper model: {e}")

app = FastAPI()

# No CORS middleware: the UI is served from this same server, so other websites
# must NOT be able to read JUNO's responses. Only accept requests addressed to
# localhost (blocks DNS-rebinding attacks from malicious web pages).
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

# Mount static files for web UI
ui_path = BASE_DIR / "ui"
if ui_path.exists():
    app.mount("/ui", StaticFiles(directory=str(ui_path), html=True), name="ui")
    print(f"[OK] Web UI available at: http://localhost:8000/ui/index.html")

# ── Sessions ─────────────────────────────────────────────────────────────────
sessions = {}             # token -> {"person", "created", "last_seen", "confidence"}
_sessions_lock = threading.Lock()
_auth_attempts = []       # timestamps of recent login attempts (rate limit)


def _new_session(person, confidence):
    token = secrets.token_urlsafe(32)
    now = time.time()
    with _sessions_lock:
        sessions[token] = {"person": person, "created": now, "last_seen": now, "confidence": confidence}
    return token


def _get_session(token):
    """Return the live session for a token (refreshing its idle timer), or None."""
    now = time.time()
    with _sessions_lock:
        for t in [t for t, s in sessions.items()
                  if now - s["last_seen"] > SESSION_IDLE_SECONDS or now - s["created"] > SESSION_MAX_SECONDS]:
            del sessions[t]
        session = sessions.get(token) if token else None
        if session:
            session["last_seen"] = now
        return session


def _bearer(authorization):
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


def require_session(authorization: Optional[str] = Header(default=None)):
    """Dependency for every protected endpoint: a valid face-login session is required."""
    if not REQUIRE_AUTH:
        return None
    if not FACE_AUTH_AVAILABLE:
        raise HTTPException(status_code=503, detail=(
            "Face login is required but unavailable (is face_recognition installed?). "
            "Fix it, or start JUNO with JUNO_REQUIRE_AUTH=0 to run without login."))
    session = _get_session(_bearer(authorization))
    if not session:
        raise HTTPException(status_code=401, detail="Not logged in or session expired")
    return session


OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:1b"  # Fast 1B model (~2-3s) — change to llama3.1:8b for higher quality
PIPER_EXE = str(BASE_DIR / "piper" / ("piper.exe" if sys.platform == "win32" else "piper"))

# Generated speech is written here with random names and served only from here
AUDIO_DIR = BASE_DIR / "audio_out"
AUDIO_DIR.mkdir(exist_ok=True)
AUDIO_NAME_RE = re.compile(r"^[0-9a-f]{32}\.wav$")
AUDIO_MAX_AGE_SECONDS = 10 * 60

# Load active voice from config
VOICE_CONFIG_FILE = BASE_DIR / "piper_voice_config.json"
DEFAULT_VOICE = str(BASE_DIR / "piper" / "voices" / "en_US-lessac-medium.onnx")

def get_active_voice():
    """Get the active voice model from config"""
    if os.path.exists(VOICE_CONFIG_FILE):
        try:
            with open(VOICE_CONFIG_FILE, 'r') as f:
                config = json.load(f)
                voice_file = config.get("active_voice")
                if voice_file:
                    return str(BASE_DIR / "piper" / "voices" / Path(voice_file).name)
        except Exception:
            pass
    return DEFAULT_VOICE

PIPER_VOICE = get_active_voice()

TTS_AVAILABLE = os.path.exists(PIPER_EXE) and os.path.exists(PIPER_VOICE)

if TTS_AVAILABLE:
    print(f"[OK] TTS Voice loaded: {Path(PIPER_VOICE).name}")
else:
    print(f"[WARNING] TTS not available - Voice file missing: {PIPER_VOICE}")

# Conversation memory persistence
MEMORY_FILE = BASE_DIR / "conversation_memory.json"
conversation_history = []
MAX_HISTORY = 6  # Keep short for speed (fewer tokens = faster LLM)

def load_conversation_memory():
    """Load conversation history from file"""
    global conversation_history
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, 'r', encoding='utf-8') as f:
                conversation_history = json.load(f)
            print(f"[OK] Loaded {len(conversation_history)} messages from memory")
        except Exception as e:
            print(f"[WARNING] Could not load memory: {e}")
            conversation_history = []
    else:
        conversation_history = []

def save_conversation_memory():
    """Save conversation history to file"""
    try:
        with open(MEMORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(conversation_history, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"[WARNING] Could not save memory: {e}")

# Load existing memory on startup
load_conversation_memory()

# ── Multi-command processor ──────────────────────────────────────────────────
def extract_all_commands(text):
    """Scan text for ALL commands. Returns list of (type, value) tuples.
    Empty list means no commands found → fall through to LLM."""
    # Whole-word / whole-phrase matching only, so "today", "using", "update",
    # "calculus" or "sometimes" in a normal question no longer trigger commands.
    text_lower = re.sub(r"\s+", " ", text.lower().replace("’", "'")).strip()
    commands = []

    if _TIME_RE.search(text_lower):
        commands.append(("reply", f"The current time is {datetime.now().strftime('%I:%M %p')}"))

    if _DATE_RE.search(text_lower):
        commands.append(("reply", f"Today is {datetime.now().strftime('%B %d, %Y')}"))

    if _CLEAR_RE.search(text_lower):
        commands.append(("special", "CLEAR_MEMORY"))

    # Song identification (English + Malayalam phrases)
    if _MUSIC_RE.search(text_lower) or any(k in text for k in _MUSIC_PHRASES_ML):
        commands.append(("special", "MUSIC_DETECTION_REQUESTED"))

    if _WAKE_RE.search(text_lower):
        commands.append(("reply", "I'm listening! How can I help you?"))

    # Apps open only with an action verb: "open notepad", "launch chrome and calculator"
    for verb in _APP_VERB_RE.finditer(text_lower):
        clause = re.split(r"[.?!;]", text_lower[verb.end():], maxsplit=1)[0]
        for app, pattern in _APP_PATTERNS.items():
            if pattern.search(clause) and ("app", app) not in commands:
                commands.append(("app", app))

    return commands  # empty → no commands detected


_TIME_RE = re.compile(r"\b(what(?:'s| is)? the time|what time is it|time is it|current time|"
                      r"tell me the time|time now|time right now)\b")
_DATE_RE = re.compile(r"\b(what(?:'s| is)? (?:the |today's )?date|today's date|date today|current date|"
                      r"what day is (?:it|today)|which day is (?:it|today)|what day of the week)\b")
_CLEAR_RE = re.compile(r"\b(clear (?:your |the |my )?(?:memory|conversation history)|forget everything)\b")
_MUSIC_RE = re.compile(r"\b(what|which)\b[^.?!]{0,25}\b(song|track)\b|"
                       r"\b(identify|recogni[sz]e|find|search|name)\b[^.?!]{0,25}\b(song|music|track)\b|"
                       r"\bwhat music is (?:this|playing)\b|\bshazam\b|\bsong name\b")
_MUSIC_PHRASES_ML = ["എന്ത് പാട്ട്", "ഏത് പാട്ട്", "ഈ പാട്ട്", "പാട്ട് പേര്", "ഗാനം പേര്",
                     "പാട്ട് കണ്ടെത്തുക", "ഗാനം കണ്ടെത്തുക"]
_WAKE_RE = re.compile(r"\btalk to me\b")
_APP_VERB_RE = re.compile(r"\b(open|launch|start|run)\b")
_APP_PATTERNS = {
    "notepad":       re.compile(r"\bnotepad\b"),
    "calculator":    re.compile(r"\b(calculator|calc)\b"),
    "file explorer": re.compile(r"\b(file explorer|explorer|my files)\b"),
    "browser":       re.compile(r"\b(browser|chrome|firefox)\b"),
    "terminal":      re.compile(r"\b(terminal|command prompt|cmd)\b"),
}


def handle_all_commands(commands, user_text=""):
    """Execute every detected command and return a single combined response."""
    global conversation_history
    parts = []
    for cmd_type, cmd_value in commands:
        if cmd_type == "reply":
            parts.append(cmd_value)
        elif cmd_type == "special":
            if cmd_value == "CLEAR_MEMORY":
                conversation_history = []
                save_conversation_memory()
                parts.append("Memory cleared!")
            elif cmd_value == "MUSIC_DETECTION_REQUESTED":
                music_reply = call_llm(
                    f"user: {user_text}\nassistant:",
                    tokens=80,
                    system_prompt=(
                        "The user is asking about music or a song. "
                        "Suggest Shazam or Google Sound Search if they want to identify a song. "
                        "Be brief (1-2 sentences)."
                    )
                )
                parts.append(music_reply)
        elif cmd_type == "app":
            parts.append(launch_application(cmd_value, user_text))
    return "  ".join(parts)

def launch_application(app_name, user_text=""):
    """Launch applications based on command"""
    system = platform.system().lower()
    
    app_commands = {
        "notepad": {
            "windows": "notepad.exe",
            "linux": "gedit",
            "darwin": "open -a TextEdit"
        },
        "calculator": {
            "windows": "calc.exe",
            "linux": "gnome-calculator",
            "darwin": "open -a Calculator"
        },
        "file explorer": {
            "windows": "explorer.exe",
            "linux": "nautilus",
            "darwin": "open ."
        },
        "browser": {
            "windows": "start chrome",
            "linux": "xdg-open https://www.google.com",
            "darwin": "open -a Safari"
        },
        "terminal": {
            "windows": "cmd.exe",
            "linux": "gnome-terminal",
            "darwin": "open -a Terminal"
        }
    }
    
    if app_name not in app_commands:
        return f"I don't know how to open {app_name}. Available apps: notepad, calculator, file explorer, browser, terminal."
    
    try:
        command = app_commands[app_name].get(system)
        if not command:
            # Fallback for unsupported OS
            return f"Opening {app_name} is not supported on this operating system."
        
        if system == "windows":
            subprocess.Popen(command, shell=True)
        elif system == "linux":
            # For Linux, try multiple methods
            try:
                # Try direct command first
                subprocess.Popen(command.split(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except:
                # Fallback to xdg-open for some apps
                if app_name == "browser":
                    subprocess.Popen(["xdg-open", "https://www.google.com"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                else:
                    subprocess.Popen(command.split(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            # macOS
            subprocess.Popen(command.split(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        print(f"[INFO] Launched application: {app_name}")
        return f"Opening {app_name} for you!"
    except Exception as e:
        print(f"[ERROR] Failed to launch {app_name}: {e}")
        return f"I tried to open {app_name}, but encountered an error. Please try opening it manually."

def call_llm(prompt, tokens=100, system_prompt=None):
    """Call LLM with optimized settings for speed
    Supports multilingual conversations including Malayalam
    """
    try:
        # Enhanced system prompt for multilingual support
        if system_prompt is None:
            system_prompt = (
                "You are JUNO, a voice assistant. Be concise (1-2 sentences max). "
                "Respond in the same language the user uses."
            )
        
        full_prompt = f"{system_prompt}\n\n{prompt}"
        
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": full_prompt,
                "stream": False,
                "keep_alive": "10m",   # Keep model in RAM for 10 minutes
                "options": {
                    "num_predict": tokens,
                    "temperature": 0.5,
                    "top_k": 20,
                    "top_p": 0.85,
                    "num_ctx": 512,   # Small context = fast
                    "num_thread": 8   # Use all CPU threads
                }
            },
            timeout=60
        )
        if response.status_code == 200:
            return response.json()["response"]
        else:
            return f"LLM Error: {response.status_code}. Make sure Ollama is running."
    except requests.exceptions.Timeout:
        return "[WARNING]️ LLM timeout. First request may be slow while loading model. Try again."
    except requests.exceptions.ConnectionError:
        return "[WARNING]️ Cannot connect to Ollama. Please start it with: 'ollama serve'"
    except Exception as e:
        return f"[WARNING]️ LLM Error: {str(e)}"

def decode_audio_16k(path, sample_rate=16000):
    """Decode any audio file (wav/webm/ogg...) to 16 kHz mono float32 for Whisper.
    Done here because faster-whisper 1.2.1's own decoder passes an argument
    (metadata_errors) that PyAV 15+ no longer accepts, which broke every request."""
    import av
    resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
    chunks = []
    with av.open(str(path), mode="r") as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            return np.zeros(0, dtype=np.float32)
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray())
        for out in resampler.resample(None):   # flush buffered samples
            chunks.append(out.to_ndarray())
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks, axis=1).reshape(-1).astype(np.float32) / 32768.0


def transcribe_audio(audio_path, language=None):
    """
    Convert audio file to text using faster_whisper with optimizations
    Supports multiple languages including Malayalam
    """
    if not STT_AVAILABLE:
        return None, "STT not available. Install faster_whisper."
    
    try:
        # Language codes: None = auto-detect, "ml" = Malayalam, "en" = English
        # Whisper supports: en, ml, hi, ta, te, kn, and many more
        transcribe_params = {
            "beam_size": 1,  # Greedy - fastest transcription
            "vad_filter": True,  # Filter out non-speech
            "vad_parameters": dict(
                min_silence_duration_ms=300,  # Faster VAD
                threshold=0.5  # More sensitive voice detection
            ),
            "condition_on_previous_text": True,  # Use context for better accuracy
            "temperature": 0.0  # Deterministic output (most accurate)
        }
        
        # Add language if specified, otherwise auto-detect
        if language:
            transcribe_params["language"] = language
            print(f"[INFO] Transcribing with language: {language}")
        else:
            print("[INFO] Auto-detecting language (supports English, Malayalam, and more)")
        
        audio = decode_audio_16k(audio_path)
        if audio.size == 0:
            return None, "No audio found in recording"
        segments, info = stt_model.transcribe(audio, **transcribe_params)
        
        # Log detected language
        detected_lang = info.language if hasattr(info, 'language') else 'unknown'
        print(f"[INFO] Detected language: {detected_lang}")
        
        text = ""
        for segment in segments:
            text += segment.text + " "
        
        result = text.strip()
        print(f"[OK] Transcribed: '{result[:50]}...' (length: {len(result)}, lang: {detected_lang})")
        return result, None
    except Exception as e:
        print(f"[ERROR] Transcription error: {str(e)}")
        return None, f"Transcription error: {str(e)}"


def _cleanup_old_audio():
    cutoff = time.time() - AUDIO_MAX_AGE_SECONDS
    for f in AUDIO_DIR.glob("*.wav"):
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
        except OSError:
            pass


def synthesize_speech(text):
    """
    Convert text to speech using Piper TTS.
    Returns (file_name, error); the file lives in AUDIO_DIR under a random name.
    """
    if not TTS_AVAILABLE:
        return None, "TTS not available. Install Piper."

    try:
        _cleanup_old_audio()
        output_name = f"{secrets.token_hex(16)}.wav"
        abs_output_file = AUDIO_DIR / output_name

        result = subprocess.run([
            PIPER_EXE,
            "--model", PIPER_VOICE,
            "--output_file", str(abs_output_file)
        ], input=text.encode('utf-8'), capture_output=True, timeout=30)

        if result.returncode == 0 and abs_output_file.exists():
            return output_name, None
        else:
            error_msg = result.stderr.decode() if result.stderr else "Unknown error"
            return None, f"TTS error: {error_msg}"
    except subprocess.TimeoutExpired:
        return None, "TTS synthesis timed out"
    except Exception as e:
        return None, f"TTS error: {str(e)}"

# ==================== AUTHENTICATION ENDPOINTS ====================

@app.post("/auth/verify")
def verify_login(frames: List[UploadFile] = File(...)):
    """
    Face login. The browser sends a ~3 second burst of camera frames; the person
    must be registered AND blink during the burst (liveness check).
    Returns a session token to send as 'Authorization: Bearer <token>'.
    """
    if not FACE_AUTH_AVAILABLE:
        return JSONResponse(status_code=503, content={
            "authenticated": False, "message": "Face authentication not available on the server"})

    now = time.time()
    with _sessions_lock:
        _auth_attempts[:] = [t for t in _auth_attempts if now - t < 60]
        if len(_auth_attempts) >= MAX_AUTH_ATTEMPTS_PER_MIN:
            return JSONResponse(status_code=429, content={
                "authenticated": False, "message": "Too many attempts. Wait a minute and try again."})
        _auth_attempts.append(now)

    if len(frames) > MAX_AUTH_FRAMES:
        return JSONResponse(status_code=400, content={
            "authenticated": False, "message": f"Send at most {MAX_AUTH_FRAMES} frames"})

    images = []
    for upload in frames:
        data = upload.file.read(MAX_FRAME_BYTES + 1)
        if len(data) > MAX_FRAME_BYTES:
            return JSONResponse(status_code=400, content={"authenticated": False, "message": "Frame too large"})
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            images.append(img)
    if not images:
        return {"authenticated": False, "confidence": 0, "message": "No valid images received"}

    try:
        result = verify_sequence(images)
    except Exception as e:
        print(f"[ERROR] Face verification failed: {e}")
        return JSONResponse(status_code=500, content={"authenticated": False, "message": "Verification error"})

    token = _new_session(result.person, result.confidence) if result.authenticated else None
    print(f"[AUTH] {'OK ' + str(result.person) if result.authenticated else 'rejected'}: {result.message}")
    return {
        "authenticated": result.authenticated,
        "person": result.person,
        "confidence": result.confidence,
        "liveness": result.liveness,
        "message": result.message,
        "session_token": token,
        "expires_in": SESSION_IDLE_SECONDS if token else None,
    }


@app.get("/auth/session")
def check_session(authorization: Optional[str] = Header(default=None)):
    """Is the bearer token still a valid session?"""
    session = _get_session(_bearer(authorization))
    if not session:
        return {"valid": False}
    return {
        "valid": True,
        "person": session["person"],
        "authenticated_at": datetime.fromtimestamp(session["created"]).isoformat(timespec="seconds"),
        "confidence": session["confidence"],
    }


@app.post("/auth/logout")
def logout(authorization: Optional[str] = Header(default=None)):
    """Invalidate the bearer token."""
    token = _bearer(authorization)
    with _sessions_lock:
        removed = sessions.pop(token, None) if token else None
    return {"success": bool(removed)}


# ==================== CHAT ENDPOINTS ====================

@app.post("/chat")
async def chat(request: dict, session=Depends(require_session)):
    """Optimized chat with command detection"""
    global conversation_history
    
    prompt = request.get("message", "")
    if not prompt:
        return {"error": "No message provided", "response": None, "audio_path": None}

    # Step 1: Try to match ALL system commands (FAST, no LLM needed)
    commands = extract_all_commands(prompt)

    if commands:
        print(f"[INFO] {len(commands)} command(s) detected in: {prompt}")
        reply = handle_all_commands(commands, prompt)
    else:
        # Step 2: No commands found — use LLM
        conversation_history.append({"role": "user", "content": prompt})

        if len(conversation_history) > MAX_HISTORY:
            conversation_history = conversation_history[-MAX_HISTORY:]

        full_prompt = ""
        for msg in conversation_history:
            full_prompt += f"{msg['role']}: {msg['content']}\n"
        full_prompt += "assistant:"

        reply = call_llm(full_prompt, tokens=50)

        conversation_history.append({"role": "assistant", "content": reply})
        save_conversation_memory()

    # Generate audio if TTS is available
    audio_file = None
    if TTS_AVAILABLE:
        audio_file, _ = synthesize_speech(reply)

    return {"response": reply, "audio_path": audio_file, "command_executed": bool(commands)}


@app.post("/stt")
async def transcribe(file: UploadFile = File(...), session=Depends(require_session)):
    """
    Transcribe audio file to text
    """
    if not STT_AVAILABLE:
        return {"error": "STT not available. Install faster_whisper.", "text": None}
    
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_path = tmp_file.name
        
        # Transcribe with auto language detection
        text, error = transcribe_audio(tmp_path, language=None)
        
        # Clean up
        os.unlink(tmp_path)
        
        if error:
            return {"error": error, "text": None}
        
        return {"text": text, "error": None}
    except Exception as e:
        return {"error": str(e), "text": None}

@app.post("/tts")
def text_to_speech(text: str, session=Depends(require_session)):
    """
    Convert text to speech
    """
    if not TTS_AVAILABLE:
        return {"error": "TTS not available. Install Piper.", "audio_file": None}
    
    try:
        output_file, error = synthesize_speech(text)
        
        if error:
            return {"error": error, "audio_file": None}
        
        return {"audio_file": output_file, "error": None}
    except Exception as e:
        return {"error": str(e), "audio_file": None}

@app.post("/voice_chat")
async def voice_chat(file: UploadFile = File(...), session=Depends(require_session)):
    """
    Complete voice interaction: STT -> LLM -> TTS
    """
    global conversation_history
    
    if not STT_AVAILABLE:
        print("[ERROR] STT not available")
        return JSONResponse(
            status_code=503,
            content={"error": "STT not available", "transcript": None, "response": None, "audio_path": None}
        )
    
    try:
        print("[INFO] Received audio file, starting transcription...")
        # Step 1: Transcribe audio (handle both WAV and WebM)
        file_ext = ".webm" if file.content_type == "audio/webm" else ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_path = tmp_file.name
        
        print(f"[INFO] Saved audio to {tmp_path}, transcribing...")
        # Auto-detect language (supports English, Malayalam, and many others)
        user_text, stt_error = transcribe_audio(tmp_path, language=None)
        
        # Clean up temp file
        try:
            os.unlink(tmp_path)
        except:
            pass
        
        if stt_error or not user_text:
            print(f"[ERROR] Transcription failed: {stt_error or 'No speech detected'}")
            return JSONResponse(
                status_code=400,
                content={"error": stt_error or "No speech detected", "transcript": None, "response": None, "audio_path": None}
            )
        
        print(f"[INFO] Transcript: {user_text}")
        
        # Step 2: Check for ALL commands (FAST pattern matching, no LLM)
        commands = extract_all_commands(user_text)

        if commands:
            print(f"[INFO] {len(commands)} command(s) detected in: {user_text}")
            reply = handle_all_commands(commands, user_text)
        else:
            # Normal conversation with LLM
            print("[INFO] Processing with LLM...")
            conversation_history.append({"role": "user", "content": user_text})

            if len(conversation_history) > MAX_HISTORY:
                conversation_history = conversation_history[-MAX_HISTORY:]

            full_prompt = ""
            for msg in conversation_history:
                full_prompt += f"{msg['role']}: {msg['content']}\n"
            full_prompt += "assistant:"

            reply = call_llm(full_prompt, tokens=50)
            print(f"[INFO] LLM response: {reply[:100]}...")
            conversation_history.append({"role": "assistant", "content": reply})
            save_conversation_memory()
        
        # Step 3: Convert response to speech
        audio_file = None
        tts_error = None
        
        if TTS_AVAILABLE:
            print("[INFO] Generating speech...")
            audio_file, tts_error = synthesize_speech(reply)
            if tts_error:
                print(f"[WARNING] TTS error: {tts_error}")
            else:
                print(f"[INFO] Audio generated: {audio_file}")
        
        result = {
            "transcript": user_text,
            "response": reply,
            "audio_path": audio_file,
            "tts_error": tts_error
        }
        print(f"[INFO] Returning response: transcript={bool(user_text)}, response={bool(reply)}, audio={bool(audio_file)}")
        return result
        
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"[ERROR] Exception in voice_chat: {e}")
        print(f"[ERROR] Traceback: {error_trace}")
        return JSONResponse(
            status_code=500,
            content={"error": str(e), "transcript": None, "response": None, "audio_path": None}
        )

@app.get("/")
def root():
    """Redirect to authentication page"""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/ui/auth.html")

@app.get("/audio/{filename}")
def get_audio(filename: str, session=Depends(require_session)):
    """Serve a generated speech file. Only random-named .wav files from AUDIO_DIR."""
    if not AUDIO_NAME_RE.fullmatch(filename):
        raise HTTPException(status_code=404, detail="Not found")
    file_path = AUDIO_DIR / filename
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(str(file_path), media_type="audio/wav")

@app.get("/memory")
def get_memory(session=Depends(require_session)):
    """Get conversation history"""
    return {
        "history": conversation_history,
        "count": len(conversation_history)
    }

@app.post("/memory/clear")
def clear_memory(session=Depends(require_session)):
    """Clear conversation history"""
    global conversation_history
    conversation_history = []
    save_conversation_memory()
    return {"message": "Memory cleared", "count": 0}


@app.get("/status")
def status():
    """
    Check system status and available features
    """
    return {
        "status": "running",
        "stt_available": STT_AVAILABLE,
        "tts_available": TTS_AVAILABLE,
        "tts_voice": Path(PIPER_VOICE).name if TTS_AVAILABLE else None,
        "face_auth_available": FACE_AUTH_AVAILABLE,
        "auth_required": REQUIRE_AUTH,
    }

if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*60)
    print(" JUNO - AI Voice Assistant Server with Face Authentication")
    print("="*60)
    print(f" Face Auth: {'[OK] Available' if FACE_AUTH_AVAILABLE else '[WARNING] Not available'}")
    print(f" STT: {'[OK] Available' if STT_AVAILABLE else '[ERROR] Not available'}")
    print(f" TTS: {'[OK] Available' if TTS_AVAILABLE else '[ERROR] Not available'}")
    print(f" LLM: {OLLAMA_URL}")
    print("="*60)
    print(" Server URLs:")
    print("   • API:    http://localhost:8000")
    print("   • Web UI: http://localhost:8000/ui/index.html")
    print("="*60)
    if REQUIRE_AUTH:
        print("\n ℹ️  Face login is REQUIRED (blink to prove you're live)")
        try:
            registered = list(load_people()) if FACE_AUTH_AVAILABLE else []
        except Exception as e:
            registered = []
            print(f"   [WARNING] {e}")
        print(f"   Registered people: {', '.join(registered) if registered else 'none yet'}")
        if not registered:
            print("   Register a face first:  python register_face.py")
    else:
        print("\n [WARNING] JUNO_REQUIRE_AUTH=0 - running WITHOUT login")
    print("\n" + "="*60 + "\n")

    # Preload LLM model into RAM so first request is fast
    def _preload_llm():
        try:
            print(f"[INFO] Preloading {OLLAMA_MODEL} into memory...")
            r = requests.post(OLLAMA_URL, json={
                "model": OLLAMA_MODEL, "prompt": "hi", "stream": False,
                "options": {"num_predict": 1}
            }, timeout=60)
            if r.status_code == 200:
                print(f"[OK] {OLLAMA_MODEL} loaded and ready (fast responses expected)")
            else:
                print(f"[WARNING] Preload returned status {r.status_code}")
        except Exception as e:
            print(f"[WARNING] LLM preload failed: {e}")

    import threading
    threading.Thread(target=_preload_llm, daemon=True).start()

    uvicorn.run(app, host="127.0.0.1", port=8000)
