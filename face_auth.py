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
import threading
import time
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
MIN_FACE_FRAMES = 8      # frames that must show exactly one usable face
MIN_FACE_SIZE = 80       # face height in pixels (full-resolution frame)
DETECT_SCALE = 0.5       # run the face detector on half-size frames for speed
MAX_JUMP = 0.6           # max face-centre movement between frames, in face widths
IDENTITY_SAMPLES = 6     # frames (spread over the burst) checked for identity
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


@dataclass
class AuthResult:
    authenticated: bool
    message: str
    person: str | None = None
    confidence: float = 0.0
    liveness: bool = False


def eye_aspect_ratio(eye) -> float:
    """EAR from the 6 dlib eye landmarks: high when open, drops sharply on a blink."""
    p = np.asarray(eye, dtype=float)
    vertical = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    horizontal = np.linalg.norm(p[0] - p[3])
    return float(vertical / (2.0 * horizontal)) if horizontal > 0 else 0.0


def detect_faces(rgb: np.ndarray) -> list[tuple]:
    """Face boxes (top, right, bottom, left) in full-resolution coordinates."""
    small = cv2.resize(rgb, (0, 0), fx=DETECT_SCALE, fy=DETECT_SCALE)
    boxes = face_recognition.face_locations(small, number_of_times_to_upsample=1, model="hog")
    return [tuple(int(round(v / DETECT_SCALE)) for v in box) for box in boxes]


def analyze_frame(rgb: np.ndarray) -> FrameInfo:
    boxes = detect_faces(rgb)
    if len(boxes) != 1:
        return FrameInfo(faces=len(boxes))
    top, right, bottom, left = boxes[0]
    h, w = rgb.shape[:2]
    loc = (max(0, top), min(w, right), min(h, bottom), max(0, left))
    if loc[2] - loc[0] < MIN_FACE_SIZE:
        return FrameInfo(faces=1, location=loc)
    marks = face_recognition.face_landmarks(rgb, face_locations=[loc], model="large")
    if not marks:
        return FrameInfo(faces=1, location=loc)
    ear = (eye_aspect_ratio(marks[0]["left_eye"]) + eye_aspect_ratio(marks[0]["right_eye"])) / 2
    return FrameInfo(faces=1, location=loc, ear=ear)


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
def verify_sequence(frames_bgr: list[np.ndarray]) -> AuthResult:
    """Check a ~3 second burst of frames: one live (blinking) registered person."""
    with _lock:
        return _verify_sequence(frames_bgr)


def _verify_sequence(frames_bgr: list[np.ndarray]) -> AuthResult:
    try:
        people = load_people()
    except Exception as e:
        return AuthResult(False, f"Could not read registered faces: {e}")
    if not people:
        return AuthResult(False, "No one is registered yet. Run: python register_face.py")

    usable, multi_face_frames = [], 0
    for frame in frames_bgr:
        if frame is None or frame.ndim != 3:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        info = analyze_frame(rgb)
        if info.faces > 1:
            multi_face_frames += 1
        elif info.ear is not None:
            usable.append((rgb, info))

    if multi_face_frames >= 2:
        return AuthResult(False, "More than one face in view. Only the person logging in should face the camera.")
    if len(usable) < MIN_FACE_FRAMES:
        return AuthResult(False, "Face not clearly visible. Move closer, face the camera and improve the lighting.")

    # The same face must stay in place across the burst (no swapping faces/photos).
    for (_, a), (_, b) in zip(usable, usable[1:]):
        ax, ay, aw = _centre(a.location)
        bx, by, _ = _centre(b.location)
        if math.hypot(ax - bx, ay - by) > MAX_JUMP * aw:
            return AuthResult(False, "Please hold still while verifying.")

    blinked, closed_idx = detect_blink([info.ear for _, info in usable])

    # Identity: frames spread across the burst, plus the closed-eye frame.
    picks = set(np.linspace(0, len(usable) - 1, IDENTITY_SAMPLES).round().astype(int).tolist())
    if closed_idx is not None:
        picks.add(closed_idx)
    per_person: dict[str, list[float]] = {name: [] for name in people}
    for k in sorted(picks):
        rgb, info = usable[k]
        enc = encode_face(rgb, info.location)
        if enc is None:
            return AuthResult(False, "Face not clearly visible. Please try again.")
        for name, known in people.items():
            per_person[name].append(float(np.min(face_recognition.face_distance(known, enc))))

    person = min(per_person, key=lambda n: float(np.median(per_person[n])))
    dists = per_person[person]
    median_d = float(np.median(dists))
    close_enough = sum(d <= MATCH_TOLERANCE for d in dists)
    identity_ok = (
        median_d <= MATCH_TOLERANCE
        and max(dists) <= REJECT_DISTANCE
        and close_enough >= math.ceil(0.8 * len(dists))
    )
    if not identity_ok:
        return AuthResult(False, f"Face not recognised (distance {median_d:.2f}).")
    if not blinked:
        return AuthResult(False, "Liveness check: please blink once while looking at the camera.")

    confidence = round(max(0.0, min(1.0, 1.0 - median_d)) * 100, 1)
    return AuthResult(True, f"Welcome, {person}!", person=person, confidence=confidence, liveness=True)


def capture_and_verify(camera_index: int = 0, seconds: float = 3.0) -> AuthResult:
    """Capture a burst from the local camera and verify it (for terminal testing)."""
    backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
    cap = cv2.VideoCapture(camera_index, backend)
    if not cap.isOpened():
        return AuthResult(False, "Could not open camera")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    frames = []
    try:
        for _ in range(5):                      # let auto-exposure settle
            cap.read()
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
