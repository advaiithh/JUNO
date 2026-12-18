"""
PC-control tools for JUNO's agent (Windows).

  volume / brightness / media keys    pycaw, screen_brightness_control, virtual media keys
  websites and searches               opens the default browser (fixed URL patterns only)
  reminders and timers                Reminders class; the desktop app polls /reminders/due
  screen awareness                    screenshot -> local vision model (gemma3:4b via Ollama)
  clipboard, system status, files     pyperclip, psutil, a bounded search of your own folders

Every tool returns a small JSON-able dict, and fails with {"error": ...} instead of raising, so
one broken device never breaks the agent.
"""
from __future__ import annotations

import base64
import ctypes
import io
import json
import os
import re
import threading
import time
import uuid
import webbrowser
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote_plus

import requests

from agent import Tool


# ── volume ────────────────────────────────────────────────────────────────────
def set_volume(action: str = "set", level: int | None = None):
    """action: set | up | down | mute | unmute ; level 0-100 for 'set'."""
    import comtypes
    from pycaw.pycaw import AudioUtilities
    comtypes.CoInitialize()                  # COM must be initialised in every worker thread
    try:
        vol = AudioUtilities.GetSpeakers().EndpointVolume
        current = round(vol.GetMasterVolumeLevelScalar() * 100)
        action = (action or "set").lower()
        if action == "mute":
            vol.SetMute(1, None)
            return {"muted": True, "volume": current}
        if action == "unmute":
            vol.SetMute(0, None)
            return {"muted": False, "volume": current}
        if action == "up":
            target = current + (int(level) if level else 10)
        elif action == "down":
            target = current - (int(level) if level else 10)
        else:
            if level is None:
                return {"volume": current, "muted": bool(vol.GetMute())}
            target = int(level)
        target = max(0, min(100, target))
        vol.SetMute(0, None)
        vol.SetMasterVolumeLevelScalar(target / 100, None)
        return {"volume": target, "previous": current}
    finally:
        comtypes.CoUninitialize()


# ── brightness ────────────────────────────────────────────────────────────────
def set_brightness(action: str = "set", level: int | None = None):
    import screen_brightness_control as sbc
    current = sbc.get_brightness(display=0)[0]
    action = (action or "set").lower()
    if action == "up":
        target = current + (int(level) if level else 20)
    elif action == "down":
        target = current - (int(level) if level else 20)
    elif level is None:
        return {"brightness": current}
    else:
        target = int(level)
    target = max(5, min(100, target))        # never fully black
    sbc.set_brightness(target, display=0)
    return {"brightness": target, "previous": current}


# ── media keys ────────────────────────────────────────────────────────────────
_MEDIA_KEYS = {"play_pause": 0xB3, "next": 0xB0, "previous": 0xB1, "stop": 0xB2}


def media_control(action: str):
    """Presses a media key, like the keyboard's play/pause button (works for Spotify, YouTube...)."""
    a = (action or "").lower().strip().replace(" ", "_")
    a = {"play": "play_pause", "pause": "play_pause", "resume": "play_pause", "playpause": "play_pause",
         "skip": "next", "back": "previous", "prev": "previous"}.get(a, a)
    key = _MEDIA_KEYS.get(a)
    if key is None:
        return {"error": f"unknown action {action}; use play_pause, next, previous or stop"}
    user32 = ctypes.windll.user32
    user32.keybd_event(key, 0, 0, 0)
    user32.keybd_event(key, 0, 2, 0)          # KEYEVENTF_KEYUP
    return {"pressed": action}


# ── web ───────────────────────────────────────────────────────────────────────
SITES = {
    "youtube": "https://www.youtube.com", "google": "https://www.google.com", "gmail": "https://mail.google.com",
    "github": "https://github.com", "wikipedia": "https://www.wikipedia.org", "whatsapp": "https://web.whatsapp.com",
    "spotify": "https://open.spotify.com", "linkedin": "https://www.linkedin.com", "instagram": "https://www.instagram.com",
    "netflix": "https://www.netflix.com", "amazon": "https://www.amazon.in", "maps": "https://maps.google.com",
    "chatgpt": "https://chat.openai.com", "claude": "https://claude.ai", "stack overflow": "https://stackoverflow.com",
    "news": "https://news.google.com", "weather": "https://www.google.com/search?q=weather",
}
SEARCH = {
    "google": "https://www.google.com/search?q={}", "youtube": "https://www.youtube.com/results?search_query={}",
    "wikipedia": "https://en.wikipedia.org/w/index.php?search={}", "maps": "https://www.google.com/maps/search/{}",
    "images": "https://www.google.com/search?tbm=isch&q={}", "amazon": "https://www.amazon.in/s?k={}",
}


def open_website(site: str):
    """Known site names, or a plain domain like 'python.org'. Never arbitrary URLs with paths."""
    name = (site or "").strip().lower().removeprefix("https://").removeprefix("http://").removeprefix("www.").rstrip("/")
    url = SITES.get(name) or next((u for k, u in SITES.items() if k in name), None)
    if not url and re.fullmatch(r"[a-z0-9-]+(\.[a-z0-9-]+)*\.[a-z]{2,}", name):
        url = f"https://{name}"
    if not url:
        return {"error": f"I don't know the website '{site}'. Try a search instead."}
    webbrowser.open(url)
    return {"opened": url}


def web_search(query: str, where: str = "google"):
    pattern = SEARCH.get((where or "google").lower(), SEARCH["google"])
    url = pattern.format(quote_plus(query))
    webbrowser.open(url)
    return {"searched": query, "on": where, "url": url}


# ── reminders and timers ──────────────────────────────────────────────────────
class Reminders:
    """Reminders that survive restarts (reminders.json). The desktop app asks /reminders/due."""

    def __init__(self, path: Path):
        self.path, self.lock = path, threading.Lock()

    def _load(self):
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []

    def _save(self, items):
        self.path.write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding="utf-8")

    def add(self, message: str, minutes: float = 0, seconds: float = 0):
        total = float(minutes or 0) * 60 + float(seconds or 0)
        if total <= 0:
            return {"error": "give a time in minutes or seconds"}
        due = datetime.now() + timedelta(seconds=total)
        item = {"id": uuid.uuid4().hex[:8], "message": (message or "Time's up!").strip(),
                "due": due.isoformat(timespec="seconds")}
        with self.lock:
            items = self._load()
            items.append(item)
            self._save(items)
        return {"reminder": item["message"], "at": due.strftime("%I:%M:%S %p"), "in_seconds": int(total)}

    def upcoming(self):
        return {"reminders": [{"message": r["message"], "at": r["due"][11:16]} for r in self._load()] or "none"}

    def pop_due(self):
        now = datetime.now().isoformat(timespec="seconds")
        with self.lock:
            items = self._load()
            due = [r for r in items if r["due"] <= now]
            if due:
                self._save([r for r in items if r["due"] > now])
        return due


# ── screen awareness ──────────────────────────────────────────────────────────
def make_read_screen(host: str, vision_model: str):
    def read_screen(question: str = "What is on my screen?"):
        from PIL import ImageGrab
        shot = ImageGrab.grab()
        shot.thumbnail((1280, 1280))
        buf = io.BytesIO()
        shot.convert("RGB").save(buf, format="JPEG", quality=80)
        r = requests.post(f"{host}/api/chat", timeout=180, json={
            "model": vision_model, "stream": False, "keep_alive": "1m",
            "options": {"num_predict": 160, "temperature": 0.2},
            "messages": [{"role": "user", "content": "This is a screenshot of the user's computer screen. "
                          + question + " Answer in two or three short sentences.",
                          "images": [base64.b64encode(buf.getvalue()).decode()]}]})
        r.raise_for_status()
        return {"vision_model": vision_model, "answer": r.json()["message"]["content"].strip()}
    return read_screen


# ── clipboard, system, files ──────────────────────────────────────────────────
def read_clipboard():
    import pyperclip
    text = (pyperclip.paste() or "").strip()
    if not text:
        return {"clipboard": "", "note": "The clipboard is empty or holds no text."}
    return {"clipboard": text[:3000], "truncated": len(text) > 3000}


def system_status():
    import psutil
    batt = psutil.sensors_battery()
    disk = psutil.disk_usage(os.environ.get("SystemDrive", "C:") + "\\")
    return {"battery_percent": batt.percent if batt else None,
            "charging": batt.power_plugged if batt else None,
            "cpu_percent": psutil.cpu_percent(interval=0.12),
            "memory_used_percent": psutil.virtual_memory().percent,
            "disk_free_gb": round(disk.free / 1e9, 1),
            "uptime_hours": round((time.time() - psutil.boot_time()) / 3600, 1)}


class FileFinder:
    """Searches only the user's own folders, with limits, and remembers the last results so
    'open the second one' can refer to them."""
    ROOTS = ["Desktop", "Documents", "Downloads", "Pictures", "Music", "Videos", "OneDrive"]

    def __init__(self):
        self.last: list[str] = []

    def find(self, name: str):
        needle = (name or "").lower().strip()
        if len(needle) < 2:
            return {"error": "say part of the file name"}
        home, hits, scanned = Path.home(), [], 0
        for root in self.ROOTS:
            base = home / root
            if not base.exists():
                continue
            for dirpath, dirnames, filenames in os.walk(base):
                scanned += 1
                depth = len(Path(dirpath).relative_to(base).parts)
                dirnames[:] = [d for d in dirnames if not d.startswith((".", "$")) and d not in ("node_modules", "venv", "__pycache__")]
                if depth >= 5:
                    dirnames[:] = []
                for f in filenames:
                    if needle in f.lower():
                        p = Path(dirpath) / f
                        hits.append((p.stat().st_mtime, str(p)))
                if scanned > 4000:
                    break
        hits.sort(reverse=True)                              # newest first
        self.last = [p for _, p in hits[:5]]
        return {"found": [{"number": i + 1, "name": Path(p).name, "folder": str(Path(p).parent)}
                          for i, p in enumerate(self.last)] or "no matching files"}

    def open(self, number: int):
        if not self.last:
            return {"error": "search for a file first"}
        n = int(number)
        if not 1 <= n <= len(self.last):
            return {"error": f"choose a number from 1 to {len(self.last)}"}
        os.startfile(self.last[n - 1])                       # opens with the default app
        return {"opened": Path(self.last[n - 1]).name}


# ── screenshots, lock, close apps, notes ──────────────────────────────────────
def take_screenshot():
    from PIL import ImageGrab
    folder = Path.home() / "Pictures" / "JUNO Screenshots"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"juno-{datetime.now():%Y%m%d-%H%M%S}.png"
    ImageGrab.grab().save(path)
    return {"saved": path.name, "folder": str(folder)}


def lock_computer():
    if not ctypes.windll.user32.LockWorkStation():
        return {"error": "Windows refused to lock the screen"}
    return {"locked": True}


_CLOSABLE = {                                  # app name -> process names (explorer.exe is NEVER closed)
    "notepad": ["notepad.exe"], "calculator": ["calculatorapp.exe", "calc.exe", "win32calc.exe"],
    "calc": ["calculatorapp.exe", "calc.exe", "win32calc.exe"], "chrome": ["chrome.exe"],
    "browser": ["chrome.exe", "msedge.exe", "firefox.exe"], "edge": ["msedge.exe"], "firefox": ["firefox.exe"],
    "spotify": ["spotify.exe"], "vlc": ["vlc.exe"], "word": ["winword.exe"], "excel": ["excel.exe"],
    "powerpoint": ["powerpnt.exe"], "paint": ["mspaint.exe"],
}


def close_app(app: str):
    import psutil
    key = (app or "").strip().lower()
    names = _CLOSABLE.get(key)
    if not names:
        return {"error": f"I'm not allowed to close '{app}'. I can close: {', '.join(sorted(set(_CLOSABLE)))}."}
    closed = 0
    for p in psutil.process_iter(["name"]):
        if (p.info["name"] or "").lower() in names:
            try:
                p.terminate()
                closed += 1
            except psutil.Error:
                pass
    return {"closed": key, "processes": closed} if closed else {"error": f"{key} doesn't seem to be running"}


def create_note(text: str):
    folder = Path.home() / "Documents" / "JUNO Notes"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "notes.md"
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"- **{datetime.now():%Y-%m-%d %H:%M}** - {text.strip()}\n")
    return {"saved_to": str(path)}


# ── online lookups (only the city / topic name leaves the PC) ─────────────────
_WEATHER_CODES = {0: "clear sky", 1: "mostly clear", 2: "partly cloudy", 3: "overcast", 45: "foggy", 48: "foggy",
                  51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 61: "light rain", 63: "rain", 65: "heavy rain",
                  71: "light snow", 73: "snow", 75: "heavy snow", 80: "rain showers", 81: "rain showers",
                  82: "heavy rain showers", 95: "a thunderstorm", 96: "a thunderstorm with hail", 99: "a thunderstorm with hail"}


def _home_city(memory) -> str | None:
    if memory is None:
        return None
    for fact in reversed(memory.all_facts()):
        m = re.search(r"(?:live in|lives in|from|city is|based in|staying in|located in)\s+([A-Z][A-Za-z .'-]{2,30}?)(?:[.,]|$| and )", fact)
        if m:
            return m.group(1).strip()
    return None


def make_get_weather(memory):
    def get_weather(city: str | None = None):
        city = (city or "").strip() or _home_city(memory)
        if not city:
            return {"error": "Which city? You can say: remember that I live in Kochi."}
        try:
            geo = requests.get("https://geocoding-api.open-meteo.com/v1/search", timeout=6,
                               params={"name": city, "count": 1}).json().get("results")
            if not geo:
                return {"error": f"I couldn't find a place called {city}"}
            g = geo[0]
            w = requests.get("https://api.open-meteo.com/v1/forecast", timeout=6, params={
                "latitude": g["latitude"], "longitude": g["longitude"], "timezone": "auto", "forecast_days": 1,
                "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max"}).json()
            cur, day = w["current"], w["daily"]
            cond = _WEATHER_CODES.get(cur["weather_code"], "unsettled")
            rain = (day.get("precipitation_probability_max") or [0])[0]
            out = {"city": g["name"], "temperature_c": round(cur["temperature_2m"]),
                   "feels_like_c": round(cur["apparent_temperature"]), "condition": cond,
                   "high_c": round(day["temperature_2m_max"][0]), "low_c": round(day["temperature_2m_min"][0]),
                   "rain_chance_percent": rain}
            out["spoken"] = (f"In {g['name']} it's {out['temperature_c']} degrees and {cond}, feels like "
                             f"{out['feels_like_c']}. Today's high is {out['high_c']} and the low is {out['low_c']}, "
                             f"with a {rain} percent chance of rain.")
            return out
        except requests.RequestException as e:
            return {"error": f"I couldn't reach the weather service ({e.__class__.__name__})"}
    return get_weather


# Wikipedia asks API clients to identify themselves (requests without a User-Agent get an HTML error page).
# The header names only the app - nothing about the user.
_WIKI_HEADERS = {"User-Agent": "JUNO-desktop-assistant/1.0 (local personal assistant)", "Accept": "application/json"}


def wiki_summary(topic: str):
    try:
        r = requests.get("https://en.wikipedia.org/w/rest.php/v1/search/title", timeout=6, headers=_WIKI_HEADERS,
                         params={"q": topic, "limit": 1})
        r.raise_for_status()
        found = r.json().get("pages")
        if not found:
            return {"error": f"I couldn't find anything about {topic} on Wikipedia"}
        title = found[0]["title"]
        r = requests.get("https://en.wikipedia.org/api/rest_v1/page/summary/" + quote_plus(title.replace(" ", "_")),
                         timeout=6, headers=_WIKI_HEADERS)
        r.raise_for_status()
        sentences = re.split(r"(?<=[.!?])\s+", r.json().get("extract", "").strip())
        spoken = " ".join(sentences[:2])
        if not spoken:
            return {"error": f"Wikipedia has no summary for {title}"}
        return {"title": title, "summary": spoken, "spoken": f"According to Wikipedia: {spoken}"}
    except (requests.RequestException, ValueError) as e:
        return {"error": f"I couldn't reach Wikipedia ({e.__class__.__name__})"}


def make_daily_briefing(reminders: Reminders, memory, get_weather):
    def daily_briefing():
        now = datetime.now()
        part = "morning" if now.hour < 12 else "afternoon" if now.hour < 18 else "evening"
        bits = [f"Good {part}. It's {now:%I:%M %p} on {now:%A, %B %d}."]
        st = system_status()
        if st.get("battery_percent") is not None:
            bits.append(f"Your battery is at {st['battery_percent']} percent"
                        + (" and charging." if st.get("charging") else "."))
        upcoming = reminders.upcoming()["reminders"]
        bits.append("You have no reminders." if upcoming == "none" else
                    "Reminders: " + "; ".join(f"{r['message']} at {r['at']}" for r in upcoming[:3]) + ".")
        if _home_city(memory):
            w = get_weather()
            if w.get("spoken"):
                bits.append(w["spoken"])
        return {"spoken": " ".join(bits), "battery": st.get("battery_percent"), "reminders": upcoming}
    return daily_briefing


# ── registry ──────────────────────────────────────────────────────────────────
def build_pc_tools(reminders: Reminders, finder: FileFinder, host: str, vision_model: str, memory=None) -> list[Tool]:
    obj = lambda props, req=(): {"type": "object", "properties": props, "required": list(req)}
    s, n = {"type": "string"}, {"type": "number"}
    weather = make_get_weather(memory)
    return [
        Tool("set_volume", "Change or read the computer's sound volume.",
             obj({"action": {"type": "string", "enum": ["set", "up", "down", "mute", "unmute"]},
                  "level": {"type": "integer", "description": "0-100 for set; step size for up/down"}}, ["action"]),
             set_volume, applies_to=r"\bvolume\b|\blouder\b|\bquieter\b|\bsofter\b|\b(un)?mute\b|(turn|set|make|put|bring).*\b(sound|audio)\b",
             side_effect=True, force_when=r"\bvolume\b|\b(un)?mute\b|\blouder\b|\bquieter\b"),
        Tool("set_brightness", "Change or read the screen brightness.",
             obj({"action": {"type": "string", "enum": ["set", "up", "down"]}, "level": {"type": "integer"}}, ["action"]),
             set_brightness, applies_to=r"\bbrightness\b|\bbrighter\b|\bdimmer\b|\bdim\b|\bdarker\b", side_effect=True,
             force_when=r"\bbrightness\b|\bbrighter\b|\bdimmer\b|dim the screen"),
        Tool("media_control", "Control music or video playback (Spotify, YouTube, any player).",
             obj({"action": {"type": "string", "enum": ["play_pause", "next", "previous", "stop"]}}, ["action"]),
             media_control, applies_to=r"\b(pause|resume|skip|play|stop)\b|next (song|track|video)|previous (song|track|video)",
             side_effect=True),
        Tool("open_website", "Open a website in the browser, e.g. 'youtube', 'gmail', 'github', 'python.org'.",
             obj({"site": s}, ["site"]), open_website,
             applies_to=r"\b(open|go to|visit|launch|show)\b", side_effect=True),
        Tool("web_search", "Search the web in the browser: on google, youtube, wikipedia, maps, images or amazon.",
             obj({"query": s, "where": {"type": "string", "enum": list(SEARCH)}}, ["query"]), web_search,
             applies_to=r"\bsearch\b|\blook up\b|\bgoogle\b|find .* (on|in) (youtube|google|maps|amazon|wikipedia)|play .* on youtube",
             side_effect=True),
        Tool("set_reminder", "Set a reminder or timer that alerts the user after some minutes or seconds.",
             obj({"message": s, "minutes": n, "seconds": n}, ["message"]), reminders.add,
             applies_to=r"remind|timer|alarm|alert me|in \d+ (min|sec)|after \d+ (min|sec)",
             force_when=r"remind me|(set|start) (a |an )?(timer|alarm)"),
        Tool("list_reminders", "List the reminders and timers that are still pending.",
             obj({}), reminders.upcoming, applies_to=r"reminder|timer|alarm"),
        Tool("read_screen", "Look at the user's screen with a vision model to answer a question about what is "
             "visible (an error message, a page, an app).",
             obj({"question": s}, ["question"]), make_read_screen(host, vision_model),
             applies_to=r"\bscreen\b|on my (monitor|display)|this (error|page|window)|what am i looking at|what's open"),
        Tool("read_clipboard", "Read the text the user copied (clipboard) so you can summarise, translate or explain it.",
             obj({}), read_clipboard, applies_to=r"clipboard|copied|i copy|what i copy|pasted",
             force_when=r"clipboard|what i (just )?copied|summari[sz]e (what )?i copied"),
        Tool("system_status", "Get battery level, charging state, CPU and memory use, free disk space and uptime.",
             obj({}), system_status,
             applies_to=r"\bbattery\b|\bcharg(e|ing)\b|\bcpu\b|\bram\b|\bdisk\b|free space|storage (left|space)|how much memory|\buptime\b|"
                        r"(system|computer|pc|laptop) (status|health)|running slow|how('s| is) my (computer|pc|laptop)",
             force_when=r"\bbattery\b|\bcpu\b|disk space|free space|storage left|how much (ram|memory)|\buptime\b|(computer|pc|laptop|system) (status|health)"),
        Tool("find_files", "Find files on the user's computer by part of their name (Desktop, Documents, "
             "Downloads, Pictures, Music, Videos, OneDrive).",
             obj({"name": s}, ["name"]), finder.find,
             applies_to=r"\b(find|locate|where is|where's)\b|\bsearch for\b.*\b(file|folder|document)\b|\b(files?|documents?|pdfs?|resume|photos?|pictures?)\b"),
        Tool("open_file", "Open one of the files from the last find_files result, by its number.",
             obj({"number": {"type": "integer"}}, ["number"]), finder.open,
             applies_to=r"\b(open|show|launch)\b.*(file|first|second|third|one|\d)", side_effect=True),
        Tool("take_screenshot", "Take a screenshot of the whole screen and save it in Pictures.",
             obj({}), take_screenshot, applies_to=r"screenshot|capture (my |the )?screen", side_effect=True,
             force_when=r"screenshot"),
        Tool("lock_computer", "Lock the computer (asks the user to confirm first).",
             obj({}), lock_computer, applies_to=r"\block\b.*\b(computer|pc|laptop|screen|system|it)\b|\block\b$",
             side_effect=True),
        Tool("close_app", "Close a running application (asks the user to confirm first). Allowed: notepad, "
             "calculator, chrome, edge, firefox, browser, spotify, vlc, word, excel, powerpoint, paint.",
             obj({"app": s}, ["app"]), close_app, applies_to=r"\b(close|quit|exit|kill)\b", side_effect=True),
        Tool("create_note", "Save a note the user dictates to their notes file.",
             obj({"text": s}, ["text"]), create_note, applies_to=r"\bnote\b|write (this |that )?down|jot", side_effect=True),
        Tool("daily_briefing", "Give the user's briefing: time, battery, reminders and weather.",
             obj({}), make_daily_briefing(reminders, memory, weather),
             applies_to=r"briefing|brief me|good morning|summary of my day|my day"),
        Tool("get_weather", "Get the current weather and today's forecast for a city (online). If the user gives no "
             "city, leave it out and the remembered home city is used.",
             obj({"city": s}), weather, applies_to=r"weather|\brain\b|temperature|forecast|how (hot|cold)|umbrella"),
        Tool("wiki_summary", "Look a topic up on Wikipedia and give a short factual summary (online).",
             obj({"topic": s}, ["topic"]), wiki_summary,
             applies_to=r"wikipedia|\bwiki\b|look up|research|tell me about|what do you know about"),
    ]
