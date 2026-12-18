"""
Spoken replies, icons and confirmation questions for JUNO's tools.

Keeping these in one place (instead of asking the LLM to phrase every result) is what makes
tool requests fast: after a tool runs, JUNO answers from the template below - no second model
call - and the reply can never contradict what the tool actually returned.
Tools without a template (summaries of the clipboard, drug labels) still use the LLM to write the answer.
"""
from __future__ import annotations

import re


def _fmt_num(v) -> str:
    if isinstance(v, float) and not v.is_integer():
        return f"{v:,.2f}".rstrip("0").rstrip(".")
    return f"{int(v):,}"


def _duration(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds} second{'s' if seconds != 1 else ''}"
    if seconds < 5400:
        m = round(seconds / 60, 1)
        return f"{m:g} minute{'s' if m != 1 else ''}"
    h = round(seconds / 3600, 1)
    return f"{h:g} hour{'s' if h != 1 else ''}"


def _calc(a, r):
    spoken = (a.get("expression", "").replace("**", " to the power of ").replace("^", " to the power of ")
              .replace("*", " times ").replace("/", " divided by ").replace("+", " plus ")
              .replace("-", " minus "))
    return f"{re.sub(r' +', ' ', spoken).strip()} equals {_fmt_num(r['result'])}."


def _volume(a, r):
    act = a.get("action", "set")
    if act == "mute":
        return "Muted."
    if act == "unmute":
        return f"Unmuted. The volume is at {r['volume']} percent."
    if "previous" in r:
        return f"Volume {'set to' if act == 'set' else 'now at'} {r['volume']} percent."
    return f"The volume is at {r['volume']} percent" + (" and muted." if r.get("muted") else ".")


def _brightness(a, r):
    if "previous" in r:
        return f"Brightness {'set to' if a.get('action') == 'set' else 'now at'} {r['brightness']} percent."
    return f"The brightness is at {r['brightness']} percent."


def _media(a, r):
    return {"play_pause": "Okay, toggled play and pause.", "next": "Skipping to the next track.",
            "previous": "Going back to the previous track.", "stop": "Stopped."}.get(
        (a.get("action") or "").lower().replace(" ", "_"), "Done.")


def _reminder(a, r):
    msg, secs = a.get("message", ""), r.get("in_seconds", 0)
    if msg.lower().startswith(("your timer", "time's up")):
        return f"Okay, timer set for {_duration(secs)}."
    return f"Okay, I'll remind you to {msg} in {_duration(secs)}."


def _list_reminders(a, r):
    if r["reminders"] == "none":
        return "You have no reminders."
    return "You have: " + "; ".join(f"{x['message']} at {x['at']}" for x in r["reminders"]) + "."


def _status(a, r):
    bits = []
    if r.get("battery_percent") is not None:
        bits.append(f"Battery is at {r['battery_percent']} percent" + (" and charging" if r.get("charging") else
                                                                      " and not charging"))
    bits.append(f"CPU {round(r['cpu_percent'])} percent, memory {round(r['memory_used_percent'])} percent used")
    bits.append(f"{r['disk_free_gb']} gigabytes free on disk")
    return ", ".join(bits) + "."


def _find(a, r):
    found = r["found"]
    if isinstance(found, str):
        return "I couldn't find any matching files."
    first = found[0]
    more = f" plus {len(found) - 1} more" if len(found) > 1 else ""
    return f"I found {first['name']} in {first['folder'].split(chr(92))[-1]}{more}. Say open the first one to open it."


def _who(a, r):
    people = r.get("people") or []
    if not people:
        return "I don't see anyone in front of the camera."
    return "I can see " + ", ".join(people) + "."


def _facts(a, r):
    facts = r.get("facts") or []
    return ("You told me: " + " ".join(facts[-3:])) if facts else "I don't have anything saved about that yet."


def _interactions(a, r):
    hits = r["interactions"]
    if isinstance(hits, str):
        return "I found no known interaction in my small demo table, but please check with a pharmacist."
    return " ".join(f"{' with '.join(h['drugs'])}: {h['level'].lower()} risk. {h['note']}" for h in hits) + \
        " Please check with a doctor or pharmacist before combining them."


def _red_flags(a, r):
    flags = r["red_flags"]
    if isinstance(flags, str):
        return "No emergency warning signs matched, but if you're worried please see a doctor."
    return " ".join(f"{f['flag']}. {f['advice']}" for f in flags)


def _site(a, r):
    return f"Opening {a.get('site', 'it')}."


# tool name -> (speak, icon, confirm)
_TABLE = {
    "calculator": (_calc, "🧮", None),
    "get_datetime": (lambda a, r: f"It's {r['time']} on {r['date']}.", "🕒", None),
    "open_app": (lambda a, r: r.get("result") or f"Opening {a.get('app')}.", "🚀", None),
    "remember_fact": (lambda a, r: "Okay, I'll remember that.", "🧠", None),
    "recall_facts": (_facts, "🧠", None),
    "who_is_here": (_who, "👤", None),
    "look_at_camera": (lambda a, r: r.get("answer") or "I couldn't see anything.", "📷", None),
    "check_drug_interactions": (_interactions, "💊", None),
    "check_red_flags": (_red_flags, "🚑", None),
    "drug_info": (None, "💊", None),
    "set_volume": (_volume, "🔊", None),
    "set_brightness": (_brightness, "🔆", None),
    "media_control": (_media, "🎵", None),
    "open_website": (_site, "🌐", None),
    "web_search": (lambda a, r: f"Searching {r.get('on', 'the web')} for {r.get('searched', a.get('query'))}.", "🔎", None),
    "set_reminder": (_reminder, "⏰", None),
    "list_reminders": (_list_reminders, "⏰", None),
    "read_screen": (lambda a, r: r.get("answer") or "I couldn't read the screen.", "🖥️", None),
    "read_clipboard": (None, "📋", None),
    "system_status": (_status, "📊", None),
    "find_files": (_find, "📁", None),
    "open_file": (lambda a, r: f"Opening {r.get('opened', 'the file')}.", "📂", None),
    "take_screenshot": (lambda a, r: f"Saved a screenshot called {r['saved']} in your Pictures folder.", "📸", None),
    "lock_computer": (lambda a, r: "Locking your computer.", "🔒",
                      lambda a: "Do you want me to lock your computer?"),
    "close_app": (lambda a, r: f"Closed {r.get('closed', 'it')}.", "❌",
                  lambda a: f"Should I close {a.get('app', 'that app')}? Any unsaved work in it will be lost."),
    "create_note": (lambda a, r: "Okay, I saved that note.", "📝", None),
    "daily_briefing": (lambda a, r: r["spoken"], "☀️", None),
    "get_weather": (lambda a, r: r["spoken"], "⛅", None),
    "wiki_summary": (lambda a, r: r["spoken"], "📚", None),
}


def apply(tools) -> None:
    """Attach the spoken reply, icon and confirmation question to each tool (in place)."""
    for t in tools:
        spec = _TABLE.get(t.name)
        if spec:
            t.speak, t.icon, t.confirm = spec
        if t.name == "find_files":
            t.skip_if_followed_by = ("open_file",)
