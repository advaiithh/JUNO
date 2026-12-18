"""
Reflex skills - the fast path in front of the LLM.

Common, unambiguous commands ("volume to 30", "pause", "battery", "remind me in 10 minutes to
stretch") are recognised with strict whole-sentence patterns and turned straight into tool calls.
No language-model call is needed to choose the tool, and the tool's own template writes the reply,
so these requests are answered in milliseconds instead of seconds.

    route("turn the volume down to 30 percent")  ->  [("set_volume", {"action": "set", "level": 30})]
    route("who wrote hamlet")                    ->  None   (not a command: goes to the LLM)

Anything that is not matched exactly returns None and is handled by the LLM agent, so a wrong
match is far worse than a miss: every pattern is anchored to the whole sentence.
"""
from __future__ import annotations

import re

_NUM_WORDS = {"zero": 0, "one": 1, "a": 1, "an": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
              "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
              "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
              "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
              "hundred": 100, "half": 0.5}
_NUM = r"(?:\d+(?:\.\d+)?|half(?: an?)?|(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[ -](?:one|two|three|four|five|six|seven|eight|nine))?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|an?|hundred)"
_UNIT = r"(?:seconds?|secs?|minutes?|mins?|hours?|hrs?)"


def to_number(s: str) -> float | None:
    s = s.strip().lower().replace("-", " ")
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return float(s)
    if s.startswith("half"):
        return 0.5
    total, ok = 0, False
    for w in s.split():
        if w in _NUM_WORDS:
            total += _NUM_WORDS[w]
            ok = True
        else:
            return None
    return total if ok else None


def _minutes(n: str, unit: str) -> dict:
    v = to_number(n)
    unit = unit.lower()
    if v is None:
        return {}
    if unit.startswith("h"):
        return {"minutes": v * 60}
    if unit.startswith("m"):
        return {"minutes": v}
    return {"seconds": v}


# words people put in front of / behind a command that carry no meaning
_LEAD = re.compile(r"^(?:(?:hey|hi|ok|okay|hello|yo)\s+)?(?:juno\s+)?(?:please\s+)?"
                   r"(?:(?:can|could|would|will) you\s+(?:please\s+)?|i (?:want|need) you to\s+|i'?d like you to\s+|go ahead and\s+)?"
                   r"(?:please\s+)?", re.I)
_TAIL = re.compile(r"\s+(?:please|for me|now|right now|thanks|thank you)$", re.I)


def _clean(text: str) -> str:
    t = text.lower().replace("’", "'").strip()
    t = re.sub(r"[.!?,]+$", "", t).strip()
    t = re.sub(r"\bjuno\b[,]?", "", t) if t.startswith(("hey juno", "ok juno", "okay juno", "juno")) else t
    for _ in range(2):
        t = _LEAD.sub("", t).strip()
        t = _TAIL.sub("", t).strip()
    return re.sub(r"\s+", " ", t)


def _sites():
    try:
        from pc_tools import SITES
        return sorted(SITES, key=len, reverse=True)
    except Exception:
        return []


_APPS_CLOSE = r"notepad|calculator|calc|chrome|browser|edge|firefox|spotify|vlc|word|excel|powerpoint|paint|file explorer|explorer"

_RULES: list[tuple[re.Pattern, callable]] = []


def rule(pattern: str):
    def deco(fn):
        _RULES.append((re.compile(pattern, re.I), fn))
        return fn
    return deco


# ── arithmetic (exact, no LLM) ────────────────────────────────────────────────
@rule(r"^(?:what(?:'s| is)|calculate|compute|how much is|work out|whats)\s+(.+)$")
def _calc(m, t):
    e = m.group(1).strip()
    e = re.sub(r"(?<=\d),(?=\d{3})", "", e)                                   # 1,234 -> 1234
    pct = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:%|percent) of (\d+(?:\.\d+)?)", e)
    if pct:
        return [("calculator", {"expression": f"({pct.group(1)}/100)*{pct.group(2)}"})]
    e = re.sub(r"\bto the power of\b|\bto the power\b|\^", "**", e)
    e = re.sub(r"\b(?:multiplied by|times|into)\b|(?<=\d)\s*[x×]\s*(?=\d)", "*", e)
    e = re.sub(r"\b(?:divided by|over)\b|÷", "/", e)
    e = re.sub(r"\bplus\b", "+", e)
    e = re.sub(r"\bminus\b", "-", e)
    e = re.sub(r"\s+", "", e)
    if re.fullmatch(r"[\d.+\-*/()]+", e) and re.search(r"\d[+\-*/]+[\d(]", e):
        return [("calculator", {"expression": e})]
    return None


# ── time, date, apps ──────────────────────────────────────────────────────────
@rule(r"^what(?:'s| is) (?:the )?(?:current )?(?:time|date|day)(?: is it)?(?: today| now| right now)?$|^what time is it(?: now| right now)?$|"
      r"^(?:tell me )?the (?:time|date)$|^(?:what(?:'s| is) )?today'?s date$|^what day (?:is it|of the week is it)(?: today)?$|"
      r"^what date is it(?: today)?$|^what day is (?:it )?today$|^time$|^date$|^what is today$|^what(?:'s| is) today$")
def _time(m, t):
    return [("get_datetime", {})]


_APP_ALIASES = {"notepad": "notepad", "calculator": "calculator", "calc": "calculator", "file explorer": "file explorer",
                "explorer": "file explorer", "my files": "file explorer", "files": "file explorer", "browser": "browser",
                "chrome": "browser", "firefox": "browser", "terminal": "terminal", "cmd": "terminal",
                "command prompt": "terminal"}


@rule(r"^(?:open|launch|start|run)(?: the)? (" + "|".join(sorted(map(re.escape, _APP_ALIASES), key=len, reverse=True))
      + r")(?: app| window)?$")
def _app(m, t):
    return [("open_app", {"app": _APP_ALIASES[m.group(1)]})]


# ── volume ────────────────────────────────────────────────────────────────────
_VOL = r"(?:the )?(?:sound |system |master |speaker )?volume"


@rule(rf"^(?:(?:set|turn|put|change|make|bring) )?{_VOL}(?: (?:down|up))? (?:to|at) ({_NUM})(?: ?%| percent)?$")
def _vol_set(m, t):
    n = to_number(m.group(1))
    return [("set_volume", {"action": "set", "level": int(n)})] if n is not None and 0 <= n <= 100 else None


@rule(rf"^(?:set|put) {_VOL} ({_NUM})(?: ?%| percent)?$|^{_VOL} ({_NUM})(?: ?%| percent)$")
def _vol_set2(m, t):
    n = to_number(m.group(1) or m.group(2))
    return [("set_volume", {"action": "set", "level": int(n)})] if n is not None and 0 <= n <= 100 else None


@rule(rf"^(?:(?:turn|bring|put|make|pump|crank) )?(?:the )?(?:volume|sound|it|music) (up|down)(?: (?:a bit|a little|a lot|slightly))?(?: by ({_NUM})(?: ?%| percent)?)?$"
      rf"|^(?:turn|bring|put|pump|crank) (up|down) (?:the )?(?:volume|sound|music)(?: (?:a bit|a little|a lot|slightly))?(?: by ({_NUM})(?: ?%| percent)?)?$")
def _vol_step(m, t):
    args = {"action": m.group(1) or m.group(3)}
    amount = m.group(2) or m.group(4)
    if amount and to_number(amount):
        args["level"] = int(to_number(amount))
    return [("set_volume", args)]


@rule(rf"^(?:(?:increase|raise|lower|decrease|reduce|boost) {_VOL}(?: by ({_NUM})(?: ?%| percent)?)?)$")
def _vol_verb(m, t):
    args = {"action": "up" if re.match(r"increase|raise|boost", t) else "down"}
    if m.group(1) and to_number(m.group(1)):
        args["level"] = int(to_number(m.group(1)))
    return [("set_volume", args)]


@rule(r"^(?:(?:turn|make) it |a bit |a little )?(louder|quieter|softer)$")
def _vol_comp(m, t):
    return [("set_volume", {"action": "up" if m.group(1) == "louder" else "down"})]


@rule(rf"^(mute|unmute)(?: (?:the )?(?:sound|volume|audio|it|speakers?|computer|laptop|pc))?$|^turn (on|off) the (?:sound|volume|audio)$")
def _mute(m, t):
    if m.group(1):
        return [("set_volume", {"action": m.group(1)})]
    return [("set_volume", {"action": "unmute" if m.group(2) == "on" else "mute"})]


# ── brightness ────────────────────────────────────────────────────────────────
_BR = r"(?:the )?(?:screen |display |monitor )?brightness"


@rule(rf"^(?:(?:set|turn|put|change|make|bring) )?{_BR}(?: (?:down|up))? (?:to|at) ({_NUM})(?: ?%| percent)?$|^set {_BR} ({_NUM})(?: ?%| percent)?$")
def _br_set(m, t):
    n = to_number(m.group(1) or m.group(2))
    return [("set_brightness", {"action": "set", "level": int(n)})] if n is not None and 0 <= n <= 100 else None


@rule(rf"^(?:(?:increase|raise) {_BR}|{_BR} up|(?:turn|make) the (?:screen|display) brighter|make (?:it|the screen) brighter|brighter)$")
def _br_up(m, t):
    return [("set_brightness", {"action": "up"})]


@rule(rf"^(?:(?:decrease|lower|reduce) {_BR}|{_BR} down|dim the (?:screen|display)|(?:turn|make) the (?:screen|display) (?:dimmer|darker)|make (?:it|the screen) (?:dimmer|darker)|dimmer|darker)$")
def _br_down(m, t):
    return [("set_brightness", {"action": "down"})]


# ── media ─────────────────────────────────────────────────────────────────────
_MEDIA_NOUN = r"(?: the)?(?: music| song| video| track| playback| media| it| spotify| youtube)?"


@rule(rf"^(pause|resume|play|stop|play ?pause|continue){_MEDIA_NOUN}$")
def _media_pp(m, t):
    return [("media_control", {"action": "stop" if m.group(1) == "stop" else "play_pause"})]


@rule(rf"^(?:play )?(?:the )?(next|skip)(?: the)?(?: song| track| video| one)?$|^skip{_MEDIA_NOUN}$")
def _media_next(m, t):
    return [("media_control", {"action": "next"})]


@rule(r"^(?:play )?(?:the )?(previous|last|go back)(?: song| track| video| one)?$")
def _media_prev(m, t):
    return [("media_control", {"action": "previous"})]


# ── web ───────────────────────────────────────────────────────────────────────
@rule(r"^(?:open|go to|launch|visit|take me to|show me)(?: the)? (.+?)(?: website| site| page| app)?$")
def _site(m, t):
    name = m.group(1).strip().removeprefix("www.")
    if name in _sites():
        return [("open_website", {"site": name})]
    if re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|org|net|io|in|dev|ai|edu|co|app)", name):
        return [("open_website", {"site": name})]
    return None


@rule(r"^(?:open|go to|launch|visit) (youtube|google|wikipedia|amazon|maps)(?: and| then|, then| and then)? (?:search|look up|find)(?: for)? (.+)$")
def _open_and_search(m, t):                       # "open youtube and search lofi" -> search ON youtube
    return [("web_search", {"query": m.group(2).strip(), "where": m.group(1).lower()})]


@rule(r"^(?:search|look up|google)(?: for)? (youtube|google|wikipedia|maps|amazon|images) (?:for )?(.+)$")
def _search_on(m, t):
    return [("web_search", {"query": m.group(2).strip(), "where": m.group(1).lower()})]


@rule(r"^(?:search|look up|google)(?: for)? (.+?)(?: (?:on|in) (youtube|google|wikipedia|maps|amazon|images))?$")
def _search(m, t):
    q = m.group(1).strip()
    if len(q) < 2 or re.match(r"(youtube|google|wikipedia|maps|amazon|images)$", q):
        return None
    return [("web_search", {"query": q, "where": (m.group(2) or "google").lower()})]


@rule(r"^play (.+?) on youtube$")
def _play_yt(m, t):
    return [("web_search", {"query": m.group(1).strip(), "where": "youtube"})]


# ── files ─────────────────────────────────────────────────────────────────────
_ORD = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5, "5th": 5}
_FIND = r"(?:find|locate|where(?:'s| is))(?: me)? my (.+?)(?: file| files| document| pdf| folder)?"


@rule(rf"^{_FIND}(?:,)? (?:and )?(?:then )?open (?:it|that|the first one|the first result|the first file|the top one)$")
def _find_open(m, t):
    return [("find_files", {"name": m.group(1).strip()}), ("open_file", {"number": 1})]


@rule(rf"^{_FIND}$")
def _find(m, t):
    return [("find_files", {"name": m.group(1).strip()})]


@rule(r"^open (?:the )?(first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th|number \d)(?: one| result| file)?$")
def _open_nth(m, t):
    w = m.group(1)
    n = int(w.split()[-1]) if w.startswith("number") else _ORD[w]
    return [("open_file", {"number": n})]


# ── reminders / timers ────────────────────────────────────────────────────────
@rule(rf"^remind me (?:in|after) ({_NUM}) ({_UNIT}) (?:to|that|about) (.+)$")
def _rem1(m, t):
    a = _minutes(m.group(1), m.group(2))
    return [("set_reminder", {"message": m.group(3).strip(), **a})] if a else None


@rule(rf"^remind me (?:to|about) (.+?) (?:in|after) ({_NUM}) ({_UNIT})$")
def _rem2(m, t):
    a = _minutes(m.group(2), m.group(3))
    return [("set_reminder", {"message": m.group(1).strip(), **a})] if a else None


@rule(rf"^(?:(?:set|start|create|put) (?:a|an) )?(?:timer|alarm)(?: for| of)? ({_NUM}) ({_UNIT})(?: (?:to|for) (.+))?$|^(?:set|start) (?:a )?({_NUM}) ({_UNIT}) (?:timer|alarm)$")
def _timer(m, t):
    a = _minutes(m.group(1) or m.group(4), m.group(2) or m.group(5))
    msg = (m.group(3) or "Your timer is done").strip()
    return [("set_reminder", {"message": msg, **a})] if a else None


# ── PC / system ───────────────────────────────────────────────────────────────
@rule(r"^(?:how much )?battery(?: level| status| left| life| percentage| remaining| do i have| is left)*$|^what'?s my battery(?: level| percentage)?$|^how(?:'s| is) (?:my )?(?:battery|computer|pc|laptop|system)(?: doing)?$|^(?:system|computer|pc|laptop) status$|^how much (?:ram|memory|disk space|storage)(?: do i have| is (?:free|left))?(?: left| free)?$")
def _status(m, t):
    return [("system_status", {})]


@rule(r"^(?:take|grab|capture)(?: a| me a)? screenshot(?: of (?:my|the) screen)?$|^screenshot$|^capture (?:my |the )?screen$")
def _shot(m, t):
    return [("take_screenshot", {})]


@rule(r"^what(?:'s| is)(?: on)? my screen(?: right now| now)?$|^what am i looking at$|^read (?:my|the) screen$|^what(?:'s| is) on (?:the )?screen$|^explain (?:this|the) (?:error|screen|page)$|^describe my screen$")
def _screen(m, t):
    return [("read_screen", {"question": "What is on this screen? Mention any error messages."})]


@rule(r"^lock(?: my| the)?(?: computer| pc| laptop| screen| system)?$")
def _lock(m, t):
    return [("lock_computer", {})]


@rule(rf"^(?:close|quit|exit|kill)(?: the)? ({_APPS_CLOSE})(?: app| window)?$")
def _close(m, t):
    return [("close_app", {"app": m.group(1).lower()})]


@rule(r"^(?:give me |read me |tell me )?(?:my |the )?(?:daily |morning )?(?:briefing|brief)$|^brief me$|^good morning$|^what'?s (?:up|new) today$|^summary of my day$|^what'?s my day(?: like)?$")
def _brief(m, t):
    return [("daily_briefing", {})]


@rule(r"^(?:what(?:'s| is)|how(?:'s| is)) the weather(?: like)?(?: (?:in|at|for) ([a-z][a-z .'-]+?))?(?: (?:today|right now|now|outside))?$|^weather(?: (?:in|for) ([a-z][a-z .'-]+?))?$|^will it rain(?: (?:in|at) ([a-z][a-z .'-]+?))?(?: today)?$|^is it (?:raining|going to rain)(?: (?:in|at) ([a-z][a-z .'-]+?))?(?: today)?$")
def _weather(m, t):
    city = next((g for g in m.groups() if g), None)
    if city and (city.split()[0] in {"my", "your", "the", "this", "that", "a", "an", "our", "his", "her", "here"}
                 or len(city) > 30):
        return None                                   # "the weather in my head" is not a city
    return [("get_weather", {"city": city.strip()} if city else {})]


@rule(r"^(?:make|take|write|create|save|add)(?: a)? note(?: that| saying| to| of)? (.+)$|^note(?: down| that)? (.+)$")
def _note(m, t):
    return [("create_note", {"text": (m.group(1) or m.group(2)).strip()})]


@rule(r"^who(?:'s| is) (?:here|in front of me|in front of the camera|there)$|^who am i$|^do you (?:see|recogni[sz]e) me$|^who do you see$")
def _who(m, t):
    return [("who_is_here", {})]


_SPLIT = re.compile(r"\s*(?:,\s*and then|,\s*then|\band then\b|\bthen\b|\band\b|,)\s*", re.I)


def _match_one(text: str):
    t = _clean(text)
    if not t:
        return None
    for pat, fn in _RULES:
        m = pat.match(t)
        if m:
            r = fn(m, t)
            if r:
                return r
    return None


def route(text: str):
    """Tool calls for a request made only of known commands, or None (-> the LLM agent decides)."""
    if not text or len(text) > 140:
        return None
    one = _match_one(text)
    if one:
        return one
    parts = [p for p in _SPLIT.split(text) if p and p.strip()]
    if len(parts) < 2 or len(parts) > 3:
        return None
    calls = []
    for p in parts:
        r = _match_one(p)
        if not r and calls and calls[-1][0] == "open_app":          # "open notepad and calculator"
            alias = re.sub(r"^(?:the |my )", "", p.strip().lower())
            if alias in _APP_ALIASES:
                r = [("open_app", {"app": _APP_ALIASES[alias]})]
        if not r:
            return None
        calls.extend(r)
    return calls
