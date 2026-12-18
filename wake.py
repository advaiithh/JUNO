"""
"Hey JUNO" wake phrase detection.

In hands-free mode the page cuts the microphone into utterances (voice activity detection) and sends
each one to the server. A tiny English Whisper model (tiny.en, ~0.3 s) transcribes it and this module
checks whether it starts with the wake phrase. Utterances that do not are dropped on the spot - they
are never sent to the main speech model or the LLM, and nothing is stored.

    "Hey Juno, what time is it?"   -> matched, command "what time is it"
    "Hey Juno"                     -> matched, no command  (JUNO answers "Yes?" and listens)
    "Juno turn the volume down"    -> matched, command "turn the volume down"
    "what time is it"              -> not matched
    "see you in June"              -> not matched ("june" only counts right after "hey")
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

_PREFIX = {"hey", "hi", "hello", "ok", "okay", "yo", "hay", "hei", "a", "hey,"}
_STRONG = {"juno", "juneau", "junoo", "junot", "junu", "juna", "juno's", "jeno", "jno", "junio", "junow", "jewno"}
_AFTER_PREFIX = _STRONG | {"june", "juno,", "jun", "joono", "dunno", "chuno", "genu", "gino", "janu", "jenu", "juneo"}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower().replace("’", "'"))


def _is_juno(tok: str, after_prefix: bool) -> bool:
    if tok in _STRONG or (after_prefix and tok in _AFTER_PREFIX):
        return True
    return after_prefix and len(tok) >= 3 and SequenceMatcher(None, tok, "juno").ratio() >= 0.72


def match(text: str) -> tuple[bool, str]:
    """(matched, command_after_the_wake_phrase)."""
    toks = _tokens(text)
    if not toks:
        return False, ""
    # "hey juno ..." / "ok juno ..."
    if toks[0] in _PREFIX and len(toks) >= 2:
        if _is_juno(toks[1], True):
            return True, " ".join(toks[2:])
        if len(toks) >= 3 and _is_juno(toks[1] + toks[2], True):       # "ju no", "jew no"
            return True, " ".join(toks[3:])
    # "juno, ..." (said without "hey")
    if _is_juno(toks[0], False):
        return True, " ".join(toks[1:])
    if len(toks) >= 2 and toks[0] in {"ju", "jew", "joo", "dj"} and toks[1] in {"no", "know", "noo"}:
        return True, " ".join(toks[2:])
    return False, ""


def strip_wake_phrase(text: str) -> str:
    """The transcript without the leading wake phrase (keeps the original casing and punctuation)."""
    m = re.match(r"^\s*(?:(?:hey|hi|hello|ok|okay|yo|hay|hei|a)[ ,.]+)?(?:ju[ -]?no|juneau|junoo|junot|junu|juna|jeno|jno|junio|june|jewno|dj no|joono)\b[ ,.!?:-]*",
                 text, re.I)
    return text[m.end():].strip() if m else text.strip()


class WakeGate:
    """Loads tiny.en lazily and answers: is this utterance addressed to JUNO?"""

    def __init__(self, model_name: str = "tiny.en", threads: int = 4):
        self.model_name, self.threads, self._model = model_name, threads, None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(self.model_name, device="cpu", compute_type="int8", cpu_threads=self.threads)
        return self._model

    def warm(self):
        import numpy as np
        list(self._load().transcribe(np.zeros(16000, dtype=np.float32), language="en", beam_size=1)[0])

    def check(self, audio) -> tuple[bool, str, str]:
        """(matched, command_after_wake_phrase, what_was_heard)."""
        segs, _ = self._load().transcribe(audio, language="en", beam_size=1, vad_filter=True,
                                          condition_on_previous_text=False, temperature=0.0,
                                          initial_prompt="Hey Juno, what time is it?")
        heard = " ".join(s.text.strip() for s in segs).strip()
        ok, command = match(heard)
        return ok, command, heard
