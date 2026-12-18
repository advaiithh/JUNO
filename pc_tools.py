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
            "cpu_percent": psutil.cpu_percent(interval=0.5),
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


# ── registry ──────────────────────────────────────────────────────────────────
def build_pc_tools(reminders: Reminders, finder: FileFinder, host: str, vision_model: str) -> list[Tool]:
    obj = lambda props, req=(): {"type": "object", "properties": props, "required": list(req)}
    s, n = {"type": "string"}, {"type": "number"}
    return [
        Tool("set_volume", "Change or read the computer's sound volume.",
             obj({"action": {"type": "string", "enum": ["set", "up", "down", "mute", "unmute"]},
                  "level": {"type": "integer", "description": "0-100 for set; step size for up/down"}}, ["action"]),
             set_volume, applies_to=r"volume|louder|quieter|softer|mute|unmute|sound", side_effect=True,
             force_when=r"\bvolume\b|\bmute\b|unmute|louder|quieter"),
        Tool("set_brightness", "Change or read the screen brightness.",
             obj({"action": {"type": "string", "enum": ["set", "up", "down"]}, "level": {"type": "integer"}}, ["action"]),
             set_brightness, applies_to=r"bright|dim\b|dimmer|darker|screen light", side_effect=True,
             force_when=r"brightness|brighter|dimmer|dim the screen"),
        Tool("media_control", "Control music or video playback (Spotify, YouTube, any player).",
             obj({"action": {"type": "string", "enum": ["play_pause", "next", "previous", "stop"]}}, ["action"]),
             media_control, applies_to=r"\b(play|pause|resume|next|previous|skip|stop)\b.*|song|track|music",
             side_effect=True),
        Tool("open_website", "Open a website in the browser, e.g. 'youtube', 'gmail', 'github', 'python.org'.",
             obj({"site": s}, ["site"]), open_website,
             applies_to=r"\b(open|go to|visit|launch|show)\b", side_effect=True),
        Tool("web_search", "Search the web in the browser: on google, youtube, wikipedia, maps, images or amazon.",
             obj({"query": s, "where": {"type": "string", "enum": list(SEARCH)}}, ["query"]), web_search,
             applies_to=r"search|look up|google|find .* (on|in) (youtube|google|maps|amazon|wikipedia)|play .* on youtube",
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
             applies_to=r"screen|on my (monitor|display)|this (error|page|window)|what am i looking at|what's open"),
        Tool("read_clipboard", "Read the text the user copied (clipboard) so you can summarise, translate or explain it.",
             obj({}), read_clipboard, applies_to=r"clipboard|copied|i copy|what i copy|pasted",
             force_when=r"clipboard|what i (just )?copied|summari[sz]e (what )?i copied"),
        Tool("system_status", "Get battery level, charging state, CPU and memory use, free disk space and uptime.",
             obj({}), system_status,
             applies_to=r"battery|charg|cpu|memory|ram|disk|storage|space|system|computer (status|health)|uptime|running slow",
             force_when=r"battery|\bcpu\b|disk space|free space|storage left|how much (ram|memory)|uptime|computer.*(status|health)"),
        Tool("find_files", "Find files on the user's computer by part of their name (Desktop, Documents, "
             "Downloads, Pictures, Music, Videos, OneDrive).",
             obj({"name": s}, ["name"]), finder.find, applies_to=r"find|where is|search for|locate|file|document|pdf|photo"),
        Tool("open_file", "Open one of the files from the last find_files result, by its number.",
             obj({"number": {"type": "integer"}}, ["number"]), finder.open,
             applies_to=r"\b(open|show|launch)\b.*(file|first|second|third|one|\d)", side_effect=True),
    ]
