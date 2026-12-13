"""
JUNO face authentication.

Identity : dlib ResNet face embeddings (128-D) from the `face_recognition` library.
Liveness : the person must blink during a short burst of frames, so a printed
           photo or a still picture on a phone screen is rejected.
Storage  : registered_faces.json (plain JSON - never pickle, which can run code).

Register people with:  python register_face.py
Test from the terminal: python face_auth.py
"""
from __future__ import annotations

import json
import math
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import face_recognition

BASE_DIR = Path(__file__).resolve().parent
FACES_FILE = BASE_DIR / "registered_faces.json"
ENCODING_MODEL = "dlib_resnet_v1_128"

# ── Tuning ────────────────────────────────────────────────────────────────────
MATCH_TOLERANCE = 0.50   # dlib distance; lower = stricter (library default is 0.6)
REJECT_DISTANCE = 0.60   # any sampled frame further than this -> different person
MIN_FACE_FRAMES = 6      # frames that must show exactly one usable face
MIN_FACE_SIZE = 80       # face height in pixels (full-resolution frame)
DETECT_SCALE = 0.5       # run the face detector on half-size frames for speed
MAX_JUMP = 0.6           # max face-centre movement between frames, in face widths
MIN_OPEN_EAR = 0.18      # eyes must be clearly open at some point
BLINK_CLOSED_RATIO = 0.70  # eyes "closed" when EAR < 70% of the open level
BLINK_REOPEN_RATIO = 0.85  # eyes "open" when EAR > 85% of the open level

_lock = threading.Lock()          # dlib models are not safe for concurrent calls
_cache: dict = {"mtime": None, "people": {}}


# ── Storage ──────────────────────────────────────────────────────────────────
def _read_store() -> dict:
    if not FACES_FILE.exists():
        return {"version": 1, "model": ENCODING_MODEL, "people": {}}
    with open(FACES_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("model") != ENCODING_MODEL:
        raise ValueError(
            f"{FACES_FILE.name} was made with a different face model. "
            "Delete it and register again with: python register_face.py"
        )
    return data


def load_people() -> dict[str, list[np.ndarray]]:
    """Return {name: [128-D encodings]} for everyone registered (cached by file mtime)."""
    mtime = FACES_FILE.stat().st_mtime if FACES_FILE.exists() else None
    if mtime != _cache["mtime"]:
        people = {}
        for name, entry in _read_store().get("people", {}).items():
            encs = [np.asarray(e, dtype=np.float64) for e in entry.get("encodings", [])]
            encs = [e for e in encs if e.shape == (128,)]
            if encs:
                people[name] = encs
        _cache.update(mtime=mtime, people=people)
    return _cache["people"]


def save_person(name: str, encodings: list[np.ndarray]) -> None:
    data = _read_store()
    data["people"][name] = {
        "encodings": [np.asarray(e, dtype=float).round(6).tolist() for e in encodings],
        "registered_at": datetime.now().isoformat(timespec="seconds"),
    }
    tmp = FACES_FILE.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    tmp.replace(FACES_FILE)


def delete_person(name: str) -> bool:
    data = _read_store()
    if name not in data["people"]:
        return False
    del data["people"][name]
    with open(FACES_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return True


# ── Face analysis ────────────────────────────────────────────────────────────
@dataclass
class FrameInfo:
    faces: int                        # number of faces found
    location: tuple | None = None     # (top, right, bottom, left) in full-res pixels
    ear: float | None = None          # eye aspect ratio (None if face unusable)
    reason: str = ""                  # ok | dark | no_face | multi | small


@dataclass
class AuthResult:
    authenticated: bool
    message: str
    person: str | None = None
    confidence: float = 0.0
    liveness: bool = False
    stats: str = ""                   # per-burst diagnostics for the server log


def eye_aspect_ratio(eye) -> float:
    """EAR from the 6 dlib eye landmarks: high when open, drops sharply on a blink."""
    p = np.asarray(eye, dtype=float)
    vertical = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    horizontal = np.linalg.norm(p[0] - p[3])
    return float(vertical / (2.0 * horizontal)) if horizontal > 0 else 0.0


_clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
# Haar cascades were removed from the main OpenCV 5 package; use them only if present.
_haar = (cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
         if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data") else None)


def enhance(rgb: np.ndarray) -> np.ndarray:
    """Boost local contrast (CLAHE on lightness) so dark / backlit faces are detectable."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = _clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def _hog(rgb: np.ndarray, scale: float = DETECT_SCALE) -> list[tuple]:
    small = cv2.resize(rgb, (0, 0), fx=scale, fy=scale) if scale != 1 else rgb
    boxes = face_recognition.face_locations(small, number_of_times_to_upsample=1, model="hog")
    return [tuple(int(round(v / scale)) for v in box) for box in boxes]


def detect_faces(rgb: np.ndarray, enhanced: np.ndarray | None = None) -> list[tuple]:
    """Face boxes (top, right, bottom, left) in full-resolution coordinates.
    Tries, cheapest first: HOG on the half-size frame -> HOG on a contrast-boosted
    frame -> HOG on the full-size boosted frame -> Haar cascade (if available)."""
    boxes = _hog(rgb)
    if boxes:
        return boxes
    enhanced = enhance(rgb) if enhanced is None else enhanced
    boxes = _hog(enhanced) or _hog(enhanced, scale=1.0)
    if boxes or _haar is None:
        return boxes
    gray = cv2.cvtColor(enhanced, cv2.COLOR_RGB2GRAY)
    found = _haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE))
    if len(found) == 0:
        return []
    x, y, w, h = max(found, key=lambda f: f[2] * f[3])   # Haar can add false hits: keep the largest
    return [(int(y), int(x + w), int(y + h), int(x))]


def analyze_frame(rgb: np.ndarray) -> FrameInfo:
    if float(rgb.mean()) < 12:
        return FrameInfo(faces=0, reason="dark")
    enhanced = enhance(rgb)
    boxes = detect_faces(rgb, enhanced)
    if len(boxes) != 1:
        return FrameInfo(faces=len(boxes), reason="no_face" if not boxes else "multi")
    top, right, bottom, left = boxes[0]
    h, w = rgb.shape[:2]
    loc = (max(0, top), min(w, right), min(h, bottom), max(0, left))
    if loc[2] - loc[0] < MIN_FACE_SIZE:
        return FrameInfo(faces=1, location=loc, reason="small")
    marks = face_recognition.face_landmarks(enhanced, face_locations=[loc], model="large")
    if not marks:
        return FrameInfo(faces=1, location=loc, reason="no_face")
    ear = (eye_aspect_ratio(marks[0]["left_eye"]) + eye_aspect_ratio(marks[0]["right_eye"])) / 2
    return FrameInfo(faces=1, location=loc, ear=ear, reason="ok")


def encode_face(rgb: np.ndarray, location: tuple) -> np.ndarray | None:
    encs = face_recognition.face_encodings(rgb, known_face_locations=[location])
    return encs[0] if encs else None


def detect_blink(ears: list[float]) -> tuple[bool, int | None]:
    """True if the eyes are open, then clearly close, then open again."""
    if len(ears) < 5:
        return False, None
    arr = np.asarray(ears, dtype=float)
    open_level = float(np.percentile(arr, 80))
    if open_level < MIN_OPEN_EAR:
        return False, None
    closed, reopened = open_level * BLINK_CLOSED_RATIO, open_level * BLINK_REOPEN_RATIO
    for i in np.argsort(arr):                       # try the most-closed frames first
        if arr[i] > closed:
            break
        if (arr[:i] >= reopened).any() and (arr[i + 1:] >= reopened).any():
            return True, int(i)
    return False, None


def _centre(loc):
    top, right, bottom, left = loc
    return (left + right) / 2, (top + bottom) / 2, max(1, right - left)


# ── Verification ─────────────────────────────────────────────────────────────
class LivenessSession:
    """Incremental face unlock: frames are added as they arrive from the camera and
    the session decides as soon as it has seen a registered face blink, instead of
    waiting for a fixed-length recording. Typical unlock: 1-2 s after you blink."""

    def __init__(self, people: dict | None = None):
        self.people = load_people() if people is None else people
        self.total = 0
        self.counts = {"ok": 0, "dark": 0, "no_face": 0, "multi": 0, "small": 0}
        self.ears: list[float] = []
        self.last_loc = None
        self.jumped = False
        self.size = (0, 0)
        self.recent = deque(maxlen=12)                  # (usable index, rgb, location)
        self.dists: dict[int, dict[str, float]] = {}    # usable index -> {person: distance}
        self.blinked, self.closed_idx = False, None
        self.result: AuthResult | None = None
        self.started = time.time()

    # -- feeding frames --------------------------------------------------------
    def add(self, frame_bgr: np.ndarray) -> AuthResult | None:
        """Analyse one frame. Returns the final result once decided, else None."""
        if self.result is not None:
            return self.result
        if frame_bgr is None or frame_bgr.ndim != 3:
            return None
        with _lock:
            self._analyse(frame_bgr)
        return self.decide(final=False)

    def _analyse(self, frame_bgr):
        self.total += 1
        self.size = frame_bgr.shape[1], frame_bgr.shape[0]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        info = analyze_frame(rgb)
        self.counts[info.reason or "no_face"] = self.counts.get(info.reason or "no_face", 0) + 1
        if info.reason != "ok":
            return
        idx = len(self.ears)
        self.ears.append(info.ear)
        if self.last_loc is not None:       # same face must stay in place (no swapping photos/faces)
            ax, ay, aw = _centre(self.last_loc)
            bx, by, _ = _centre(info.location)
            self.jumped |= math.hypot(ax - bx, ay - by) > MAX_JUMP * aw
        self.last_loc = info.location
        self.recent.append((idx, rgb, info.location))
        if idx % 3 == 0:                    # identity on every 3rd usable frame
            self._encode(idx, rgb, info.location)
        if not self.blinked:
            self.blinked, self.closed_idx = detect_blink(self.ears)
            if self.blinked and self.closed_idx not in self.dists:
                for j, f_rgb, loc in self.recent:     # identity of the face that actually blinked
                    if j == self.closed_idx:
                        self._encode(j, f_rgb, loc)

    def _encode(self, idx, rgb, loc):
        enc = encode_face(rgb, loc)
        if enc is not None:
            self.dists[idx] = {name: float(np.min(face_recognition.face_distance(known, enc)))
                               for name, known in self.people.items()}

    # -- decision --------------------------------------------------------------
    def _identity(self):
        if not self.dists:
            return None, [], False
        per_person = {name: [d[name] for d in self.dists.values()] for name in self.people}
        person = min(per_person, key=lambda n: float(np.median(per_person[n])))
        dists = per_person[person]
        ok = (float(np.median(dists)) <= MATCH_TOLERANCE and max(dists) <= REJECT_DISTANCE
              and sum(d <= MATCH_TOLERANCE for d in dists) >= math.ceil(0.8 * len(dists)))
        return person, dists, ok

    def stats(self) -> str:
        w, h = self.size
        s = f"{self.total} frames {w}x{h} in {time.time() - self.started:.1f}s: " + \
            ", ".join(f"{k}={v}" for k, v in self.counts.items() if v)
        if self.ears:
            s += f", eye ratio {min(self.ears):.2f}-{max(self.ears):.2f}, blink={'yes' if self.blinked else 'no'}"
        person, dists, _ = self._identity()
        if dists:
            s += f", closest={person} distance median {np.median(dists):.2f} max {max(dists):.2f} (n={len(dists)})"
        return s

    def _done(self, ok, message, person=None, confidence=0.0):
        self.result = AuthResult(ok, message, person=person, confidence=confidence, liveness=ok, stats=self.stats())
        return self.result

    def decide(self, final: bool = True) -> AuthResult | None:
        if self.result is not None:
            return self.result
        if not self.people:
            return self._done(False, "No one is registered yet. Run: python register_face.py")
        if self.counts["multi"] >= 2:
            return self._done(False, "More than one face in view. Only the person logging in should face the camera.")
        if self.jumped:
            return self._done(False, "Please hold still while verifying.")

        person, dists, identity_ok = self._identity()
        if len(dists) >= 3 and float(np.median(dists)) > REJECT_DISTANCE:      # clearly a stranger: stop early
            return self._done(False, f"Face not recognised (distance {np.median(dists):.2f}). If this is you, "
                                     "re-register in this lighting: python register_face.py")
        usable = len(self.ears)
        if (self.blinked and self.closed_idx in self.dists and identity_ok
                and len(dists) >= 3 and usable >= MIN_FACE_FRAMES):
            confidence = round(max(0.0, min(1.0, 1.0 - float(np.median(dists)))) * 100, 1)
            return self._done(True, f"Welcome, {person}!", person=person, confidence=confidence)

        if not final and not (self.total >= 10 and usable == 0):   # keep collecting frames
            return None

        # Final verdict with whatever was collected
        if usable < MIN_FACE_FRAMES:
            if self.total < MIN_FACE_FRAMES:
                return self._done(False, f"Only {self.total} camera frames were received; at least "
                                         f"{MIN_FACE_FRAMES} are needed.")
            if self.counts["dark"] > self.total / 2:
                return self._done(False, "The camera image is black or very dark. Is another app using the "
                                         "camera, or is the lens covered?")
            if self.counts["small"] >= max(self.counts["no_face"], 1):
                return self._done(False, "Your face is too small in the picture. Move a little closer to the camera.")
            return self._done(False, f"Couldn't find your face in {self.total - usable} of {self.total} frames. "
                                     "Keep your whole face (forehead to chin) inside the oval, and face a light "
                                     "- not a bright window.")
        if dists and not identity_ok:
            return self._done(False, f"Face not recognised (distance {np.median(dists):.2f}). If this is you, "
                                     "re-register in this lighting: python register_face.py")
        if not self.blinked:
            return self._done(False, "Liveness check: please blink once while looking at the camera.")
        return self._done(False, "Face not clearly visible. Please try again.")


def verify_sequence(frames_bgr: list[np.ndarray]) -> AuthResult:
    """Verify a whole burst of frames at once (terminal test / simple clients)."""
    try:
        session = LivenessSession()
    except Exception as e:
        return AuthResult(False, f"Could not read registered faces: {e}")
    for frame in frames_bgr:
        result = session.add(frame)
        if result is not None:
            return result
    return session.decide(final=True)


CAMERA_BUSY_MESSAGE = ("The camera only gives black or static images. Close every other app or browser "
                       "tab using the camera (including the JUNO login page) and try again.")


def frame_looks_valid(frame) -> bool:
    """False for black frames and for the coloured static Windows returns when the
    camera is busy in another app."""
    if frame is None or frame.size == 0:
        return False
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if gray.mean() < 12:
        return False
    # In real images neighbouring pixels are almost the same (correlation ~0.9+);
    # in static they are unrelated (correlation ~0).
    g = gray[::2, ::2].astype(np.float32)
    a, b = g[:, :-1].ravel(), g[:, 1:].ravel()
    if a.std() < 1e-3 or b.std() < 1e-3:
        return True                                        # flat but bright image: not static
    return float(np.corrcoef(a, b)[0, 1]) > 0.5


def open_camera(index: int = 0, warmup: int = 20):
    """Open the webcam with a backend that returns real images.
    Tries the default Windows backend (Media Foundation) first, then DirectShow."""
    backends = [("default", cv2.CAP_ANY)]
    if sys.platform == "win32":
        backends.append(("DirectShow", cv2.CAP_DSHOW))
    for name, backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        good = 0
        for _ in range(warmup):                  # also lets auto-exposure settle
            ok, frame = cap.read()
            good += bool(ok and frame_looks_valid(frame))
        if good >= warmup // 4:
            return cap, f"Camera opened ({name})"
        cap.release()
    return None, CAMERA_BUSY_MESSAGE


def capture_and_verify(camera_index: int = 0, seconds: float = 3.0) -> AuthResult:
    """Capture a burst from the local camera and verify it (for terminal testing)."""
    cap, message = open_camera(camera_index)
    if cap is None:
        return AuthResult(False, message)
    frames = []
    try:
        end = time.time() + seconds
        while time.time() < end:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
            time.sleep(0.1)
    finally:
        cap.release()
    return verify_sequence(frames[::max(1, len(frames) // 24)])


if __name__ == "__main__":
    print("Look at the camera and blink once during the next 3 seconds...")
    result = capture_and_verify()
    print(f"Authenticated: {result.authenticated}")
    print(f"Person:        {result.person}")
    print(f"Confidence:    {result.confidence}%")
    print(f"Message:       {result.message}")
    print(f"Diagnostics:   {result.stats}")
