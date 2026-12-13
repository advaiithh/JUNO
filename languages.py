"""
Languages JUNO can understand (Whisper) and speak (Piper).

Whisper understands all of these out of the box. To make JUNO *speak* a language,
download its Piper voice:   python voice_manager.py --lang ml hi
"""
from pathlib import Path

VOICE_DIR = Path(__file__).resolve().parent / "piper" / "voices"
PIPER_VOICES_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main"

# code: (English name, native name, recommended Piper voice)
LANGUAGES = {
    "en": ("English",   "English",   "en_US-amy-medium"),
    "ml": ("Malayalam", "മലയാളം",    "ml_IN-arjun-medium"),
    "hi": ("Hindi",     "हिन्दी",      "hi_IN-pratham-medium"),
    "ta": ("Tamil",     "தமிழ்",      "ta_IN-google-medium"),
    "te": ("Telugu",    "తెలుగు",     "te_IN-maya-medium"),
    "kn": ("Kannada",   "ಕನ್ನಡ",      "kn_IN-google-medium"),
    "bn": ("Bengali",   "বাংলা",      "bn_BD-google-medium"),
    "mr": ("Marathi",   "मराठी",      "mr_IN-google-medium"),
    "gu": ("Gujarati",  "ગુજરાતી",     "gu_IN-google-medium"),
    "ur": ("Urdu",      "اردو",       "ur_PK-aegis_female-medium"),
    "ar": ("Arabic",    "العربية",    "ar_JO-kareem-medium"),
    "es": ("Spanish",   "Español",   "es_ES-davefx-medium"),
    "fr": ("French",    "Français",  "fr_FR-siwis-medium"),
    "de": ("German",    "Deutsch",   "de_DE-thorsten-medium"),
    "it": ("Italian",   "Italiano",  "it_IT-paola-medium"),
    "pt": ("Portuguese", "Português", "pt_BR-faber-medium"),
    "ru": ("Russian",   "Русский",   "ru_RU-denis-medium"),
    "zh": ("Chinese",   "中文",       "zh_CN-huayan-medium"),
    "ja": ("Japanese",  "日本語",      "ja_JP-hi_fi_captain-medium"),
    "ko": ("Korean",    "한국어",      "ko_KR-kss-medium"),
    "tr": ("Turkish",   "Türkçe",    "tr_TR-dfki-medium"),
}


def voice_url(key: str) -> str:
    """HuggingFace URL of a Piper voice, e.g. ml_IN-arjun-medium."""
    locale, name, quality = key.split("-")[0], "-".join(key.split("-")[1:-1]), key.split("-")[-1]
    return f"{PIPER_VOICES_URL}/{locale.split('_')[0]}/{locale}/{name}/{quality}/{key}.onnx"


def installed_voice(code: str) -> Path | None:
    """An installed Piper voice for this language (recommended one first), or None."""
    if code not in LANGUAGES:
        return None
    preferred = VOICE_DIR / f"{LANGUAGES[code][2]}.onnx"
    candidates = [preferred] + sorted(VOICE_DIR.glob(f"{LANGUAGES[code][2].split('-')[0]}-*.onnx"))
    for path in candidates:
        if path.exists() and Path(str(path) + ".json").exists():
            return path
    return None


def language_list() -> list[dict]:
    return [{"code": c, "name": n, "native": nat, "voice": installed_voice(c) is not None}
            for c, (n, nat, _) in LANGUAGES.items()]
