"""
JUNO Desktop - JUNO as a small always-on-top desktop assistant.

    python juno_desktop.py          (or double-click JUNO_Desktop.bat - no console window)

  * starts the JUNO server in the background (or reuses one that is already running)
  * a frameless, always-on-top window in the bottom-right corner with the animated orb
  * face login first, then the orb (ui/desktop.html)
  * tray icon: Show / Talk / Always on top / Open full page / Quit
  * global hotkey Ctrl+Alt+J: show JUNO and start listening, from any app
  * microphone and camera are allowed automatically - only for JUNO's own local page
  * output goes to logs/juno_desktop.log (there is no console window)
"""
from __future__ import annotations

import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)
sys.path.insert(0, str(BASE_DIR))

PORT = int(os.getenv("JUNO_PORT", "8000"))
ORIGIN = f"http://127.0.0.1:{PORT}"
HOTKEY = os.getenv("JUNO_HOTKEY", "ctrl+alt+j")
WIDTH, HEIGHT = 400, 640

# ── logging: pythonw has no console, so keep output in a file ─────────────────
(BASE_DIR / "logs").mkdir(exist_ok=True)
_log = open(BASE_DIR / "logs" / "juno_desktop.log", "a", encoding="utf-8", buffering=1)
if sys.stdout is None or not sys.stdout.isatty():
    sys.stdout = sys.stderr = _log
print(f"\n===== JUNO Desktop starting {time.strftime('%Y-%m-%d %H:%M:%S')} =====")

import requests                  # noqa: E402
import webview                   # noqa: E402


# ── 1. server ─────────────────────────────────────────────────────────────────
def server_running() -> bool:
    try:
        return requests.get(f"{ORIGIN}/status", timeout=1.5).ok
    except requests.RequestException:
        return False


def start_server():
    """Run the FastAPI app in this process (background thread) and warm the models up."""
    import uvicorn
    import server
    config = uvicorn.Config(server.app, host="127.0.0.1", port=PORT, log_level="warning")
    threading.Thread(target=uvicorn.Server(config).run, daemon=True, name="juno-server").start()
    threading.Thread(target=server.warm_up, daemon=True, name="juno-warmup").start()
    for _ in range(120):
        if server_running():
            print("[DESKTOP] server is up")
            return
        time.sleep(0.5)
    raise RuntimeError("JUNO server did not start - see logs/juno_desktop.log")


# ── 2. allow mic + camera for JUNO's page only ────────────────────────────────
def allow_media_for_juno():
    """pywebview leaves WebView2's permission prompt unanswered (and forgets the answer on
    restart). Answer it: microphone and camera are allowed for JUNO's own origin only."""
    from webview.platforms import edgechromium
    from Microsoft.Web.WebView2.Core import CoreWebView2PermissionKind as Kind, CoreWebView2PermissionState as State
    original = edgechromium.EdgeChrome.on_webview_ready

    def on_ready(self, sender, args):
        original(self, sender, args)

        def on_permission(_s, e):
            ok = str(e.Uri).startswith(ORIGIN + "/") and e.PermissionKind in (Kind.Microphone, Kind.Camera)
            e.State = State.Allow if ok else State.Deny
            print(f"[DESKTOP] permission {e.PermissionKind} for {e.Uri}: {'allowed' if ok else 'denied'}")
        sender.CoreWebView2.PermissionRequested += on_permission
    edgechromium.EdgeChrome.on_webview_ready = on_ready


# ── 3. window, tray, hotkey ───────────────────────────────────────────────────
class DesktopApi:
    """Functions the page can call as window.pywebview.api.<name>()."""

    def __init__(self):
        self._window = None
        self.on_top = True

    def hide(self):
        self._window.hide()

    def show(self):
        self._window.show()
        self._window.restore()

    def toggle_on_top(self):
        self.on_top = not self.on_top
        self._window.on_top = self.on_top
        return self.on_top

    def open_full_page(self):
        webbrowser.open(f"{ORIGIN}/ui/index.html")


def make_tray(api: DesktopApi):
    import pystray
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((4, 4, 60, 60), fill=(118, 75, 162, 255))
    d.ellipse((14, 12, 40, 36), fill=(196, 181, 253, 255))
    d.text((25, 22), "J", fill=(255, 255, 255, 255))

    def talk(icon=None, item=None):
        api.show()
        api._window.evaluate_js("window.junoHotkey && window.junoHotkey()")

    def quit_app(icon, item):
        print("[DESKTOP] quit from tray")
        icon.stop()
        api._window.destroy()
        os._exit(0)

    menu = pystray.Menu(
        pystray.MenuItem("Show JUNO", lambda i, it: api.show(), default=True),
        pystray.MenuItem(f"Talk ({HOTKEY.title()})", talk),
        pystray.MenuItem("Always on top", lambda i, it: api.toggle_on_top(), checked=lambda it: api.on_top),
        pystray.MenuItem("Open full page in browser", lambda i, it: api.open_full_page()),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Quit JUNO", quit_app),
    )
    icon = pystray.Icon("JUNO", img, "JUNO - your desktop agent", menu)
    icon.run_detached()
    return icon, talk


def register_hotkey(talk):
    try:
        import keyboard
        keyboard.add_hotkey(HOTKEY, talk)
        print(f"[DESKTOP] hotkey {HOTKEY} registered")
    except Exception as e:
        print(f"[DESKTOP] hotkey unavailable ({e}); use the tray icon instead")


def main():
    if server_running():
        print(f"[DESKTOP] using the JUNO server already running on port {PORT}")
    else:
        print("[DESKTOP] starting the JUNO server...")
        start_server()
    allow_media_for_juno()

    api = DesktopApi()
    screen = webview.screens[0]
    x, y = screen.width - WIDTH - 16, max(0, screen.height - HEIGHT - 56)   # above the taskbar
    api._window = webview.create_window(
        "JUNO", url=f"{ORIGIN}/ui/auth.html?next=desktop.html", js_api=api,
        width=WIDTH, height=HEIGHT, x=x, y=y, frameless=True, easy_drag=False,
        on_top=True, transparent=True, background_color="#0c0c18", resizable=False)

    def after_start():
        _icon, talk = make_tray(api)
        register_hotkey(talk)
    webview.start(after_start, gui="edgechromium", private_mode=False,
                  storage_path=str(BASE_DIR / "logs" / "webview_data"))
    os._exit(0)                     # the window was closed: stop the tray and server threads too


if __name__ == "__main__":
    main()
