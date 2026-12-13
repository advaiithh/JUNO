"""
JUNO face registration.

    python register_face.py              register a person (asks for a name)
    python register_face.py --list       list registered people
    python register_face.py --delete NAME

Captures sharp, single-face samples from the webcam, turns them into 128-D
dlib face embeddings and stores them in registered_faces.json.
Everyone registered here can log in to JUNO.
"""
import argparse
import re
import sys
import time

import cv2
import numpy as np
import face_recognition

import face_auth

SAMPLES = 12               # embeddings to keep
CAPTURE_INTERVAL = 0.35    # seconds between captures
MIN_SHARPNESS = 40.0       # Laplacian variance of the face crop; lower = blurry
OUTLIER_DISTANCE = 0.45    # samples further than this from the average are dropped
MIN_GOOD_SAMPLES = 8


def sharpness(bgr, loc):
    top, right, bottom, left = loc
    crop = cv2.cvtColor(bgr[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(crop, cv2.CV_64F).var()) if crop.size else 0.0


def capture_samples(camera_index=0):
    cap, message = face_auth.open_camera(camera_index)
    if cap is None:
        print("ERROR:", message)
        return None
    print(message)

    samples, last, bad_frames = [], 0.0, 0
    hint = "Look at the camera"
    try:
        while len(samples) < SAMPLES:
            ok, frame = cap.read()
            if not ok:
                print("ERROR: Could not read from the camera.")
                return None
            if not face_auth.frame_looks_valid(frame):
                bad_frames += 1
                if bad_frames > 60:              # ~2 seconds of static/black
                    print("ERROR:", face_auth.CAMERA_BUSY_MESSAGE)
                    return None
                continue
            bad_frames = 0
            view = frame.copy()
            now = time.time()
            if now - last >= CAPTURE_INTERVAL:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                boxes = face_auth.detect_faces(rgb)
                if len(boxes) == 0:
                    hint = "No face found - move into the frame"
                elif len(boxes) > 1:
                    hint = "Only one person please"
                else:
                    loc = boxes[0]
                    top, right, bottom, left = loc
                    if bottom - top < 120:
                        hint = "Move closer"
                    elif sharpness(frame, loc) < MIN_SHARPNESS:
                        hint = "Too blurry - hold still / add light"
                    else:
                        enc = face_auth.encode_face(rgb, loc)
                        if enc is not None:
                            samples.append(enc)
                            last = now
                            hint = "Good! Slowly turn your head a little left / right"
                    cv2.rectangle(view, (left, top), (right, bottom), (0, 220, 0), 2)
            cv2.putText(view, f"Samples {len(samples)}/{SAMPLES}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 0), 2)
            cv2.putText(view, hint, (10, view.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(view, "Q = cancel", (view.shape[1] - 130, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.imshow("JUNO Face Registration", view)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                print("Registration cancelled.")
                return None
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return samples


def clean_samples(samples):
    """Drop captures that don't look like the rest (bad angle, motion, wrong face)."""
    arr = np.asarray(samples)
    centre = np.median(arr, axis=0)
    dists = np.linalg.norm(arr - centre, axis=1)
    return [s for s, d in zip(samples, dists) if d <= OUTLIER_DISTANCE]


def register():
    name = input("Name of the person to register: ").strip()
    if not re.fullmatch(r"[\w .'-]{1,40}", name):
        print("Please use 1-40 letters, numbers, spaces, dots or dashes.")
        return False
    people = face_auth.load_people()
    if name in people and input(f"'{name}' is already registered. Replace? (y/n): ").lower() != "y":
        return False

    print("\nA camera window will open. Look at it in good light;")
    print(f"{SAMPLES} samples are captured automatically.\n")
    samples = capture_samples()
    if not samples:
        return False

    good = clean_samples(samples)
    if len(good) < MIN_GOOD_SAMPLES:
        print(f"Only {len(good)} consistent samples - please try again with steadier, brighter conditions.")
        return False

    mean = np.mean(good, axis=0)
    for other, encs in people.items():
        if other != name and float(np.min(face_recognition.face_distance(encs, mean))) < face_auth.MATCH_TOLERANCE:
            print(f"WARNING: this face looks very similar to '{other}', who is already registered.")

    face_auth.save_person(name, good)
    print(f"\nRegistered '{name}' with {len(good)} samples -> {face_auth.FACES_FILE.name}")
    print("Start JUNO and log in: blink once when the login page asks.")
    return True


def main():
    parser = argparse.ArgumentParser(description="Register faces for JUNO login")
    parser.add_argument("--list", action="store_true", help="list registered people")
    parser.add_argument("--delete", metavar="NAME", help="remove a registered person")
    args = parser.parse_args()

    if args.list:
        people = face_auth.load_people()
        print("\n".join(f"- {n} ({len(e)} samples)" for n, e in people.items()) or "No one is registered.")
    elif args.delete:
        print("Deleted." if face_auth.delete_person(args.delete) else f"'{args.delete}' is not registered.")
    else:
        sys.exit(0 if register() else 1)


if __name__ == "__main__":
    main()
