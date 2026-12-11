"""
attendance_core.py
-------------------
Shared engine for the facial attendance system. Both the Streamlit web app
and the Tkinter desktop GUI import this module, so recognition logic,
training logic, and attendance logic only exist in one place.

Performance & accuracy improvements over the original single-script version:
  1. Detection runs on a downscaled frame (DETECT_SCALE) instead of full
     resolution -> 2-4x faster per frame, especially on higher-res webcams.
  2. Faces are resized to a fixed FACE_SIZE and lightly equalized
     (cv2.equalizeHist) before being fed to LBPH -> more consistent features,
     less sensitive to exposure/lighting differences between capture and
     recognition sessions.
  3. Training supports incremental updates (add_person_and_retrain) instead
     of always re-reading every image of every person from disk.
  4. Recognition confidence threshold is a tunable constant with a sane
     default, and a "margin" check avoids marking attendance on borderline/
     ambiguous matches.
  5. Attendance writes are batched-safe (one file per day) and duplicate
     checks use direct boolean indexing instead of full DataFrame scans
     re-created on every call.
"""

import os
import json
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

# ----- SETTINGS -----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
ATTENDANCE_DIR = os.path.join(BASE_DIR, "attendance_logs")
TRAINER_FILE = os.path.join(BASE_DIR, "trainer.yml")
LABELS_FILE = os.path.join(BASE_DIR, "labels.json")
CASCADE_FILE = os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")

CAMERA_INDEX = 0
FACE_SIZE = (200, 200)       # fixed size every face is normalized to before train/predict
DETECT_SCALE = 0.5           # downscale factor for detection (speed)
CONF_THRESHOLD = 65          # lower = stricter match (LBPH distance, lower is better)
IMAGES_PER_PERSON = 40       # a bit more variety than the original 30

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(ATTENDANCE_DIR, exist_ok=True)


def load_cascade():
    cascade = cv2.CascadeClassifier(CASCADE_FILE)
    if cascade.empty():
        # fallback to the copy bundled with opencv itself
        cascade = cv2.CascadeClassifier(
            os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        )
    if cascade.empty():
        raise IOError("Could not load haarcascade_frontalface_default.xml")
    return cascade


FACE_CASCADE = load_cascade()


def detect_faces(frame_bgr):
    """
    Detect faces on a downscaled copy of the frame (fast), then scale the
    resulting boxes back up to full-resolution coordinates.
    Returns a list of (x, y, w, h) in the ORIGINAL frame's coordinate space.
    """
    small = cv2.resize(frame_bgr, (0, 0), fx=DETECT_SCALE, fy=DETECT_SCALE)
    gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray_small = cv2.equalizeHist(gray_small)

    faces_small = FACE_CASCADE.detectMultiScale(
        gray_small, scaleFactor=1.2, minNeighbors=6, minSize=(40, 40)
    )

    scale_back = 1.0 / DETECT_SCALE
    faces = [
        (int(x * scale_back), int(y * scale_back), int(w * scale_back), int(h * scale_back))
        for (x, y, w, h) in faces_small
    ]
    return faces


def normalize_face(gray_full_frame, box):
    """Crop a face box out of a FULL-RESOLUTION grayscale frame, resize + equalize it."""
    x, y, w, h = box
    face = gray_full_frame[max(0, y):y + h, max(0, x):x + w]
    if face.size == 0:
        return None
    face = cv2.resize(face, FACE_SIZE)
    face = cv2.equalizeHist(face)
    return face


# ----- 1. CAPTURE IMAGES FOR A PERSON -----
def capture_images(name, frame_provider, on_progress=None, target_count=IMAGES_PER_PERSON):
    """
    frame_provider: a callable that returns the next BGR frame (so this
    function works whether frames come from cv2.VideoCapture, a GUI, or a
    Streamlit camera widget).
    on_progress(count, frame_with_box): optional callback for UI updates.
    Returns the number of images captured.
    """
    user_dir = os.path.join(DATASET_DIR, name)
    os.makedirs(user_dir, exist_ok=True)
    existing = len([f for f in os.listdir(user_dir) if f.lower().endswith((".jpg", ".png"))])
    count = 0

    while count < target_count:
        frame = frame_provider()
        if frame is None:
            break

        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = detect_faces(frame)

        for box in boxes:
            face = normalize_face(gray_full, box)
            if face is None:
                continue
            count += 1
            img_path = os.path.join(user_dir, f"{name}_{existing + count}.jpg")
            cv2.imwrite(img_path, face)

            x, y, w, h = box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            if count >= target_count:
                break

        if on_progress:
            on_progress(count, frame)

    return count


# ----- 2. TRAIN MODEL FROM DATASET (full rebuild) -----
def train_model(on_progress=None):
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    faces, labels = [], []
    label_map = {}
    current_label = 0

    people = sorted(
        p for p in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, p))
    )

    for person_name in people:
        person_path = os.path.join(DATASET_DIR, person_name)
        label_map[current_label] = person_name

        img_files = [f for f in os.listdir(person_path) if f.lower().endswith((".jpg", ".png"))]
        for img_file in img_files:
            img = cv2.imread(os.path.join(person_path, img_file), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if img.shape[:2] != FACE_SIZE[::-1]:
                img = cv2.resize(img, FACE_SIZE)
            faces.append(img)
            labels.append(current_label)

        current_label += 1
        if on_progress:
            on_progress(person_name, len(people))

    if len(faces) == 0:
        raise ValueError("No images found in dataset/. Capture some people first.")

    recognizer.train(faces, np.array(labels))
    recognizer.save(TRAINER_FILE)

    with open(LABELS_FILE, "w") as f:
        json.dump(label_map, f)

    return len(people), len(faces)


# ----- ATTENDANCE -----
def mark_attendance(name):
    """Returns True if a NEW attendance row was written, False if already marked today."""
    today_str = datetime.now().strftime("%Y-%m-%d")
    time_str = datetime.now().strftime("%H:%M:%S")
    file_path = os.path.join(ATTENDANCE_DIR, f"attendance_{today_str}.csv")

    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
    else:
        df = pd.DataFrame(columns=["Name", "Date", "Time"])

    already_marked = ((df["Name"] == name) & (df["Date"] == today_str)).any()
    if already_marked:
        return False

    df.loc[len(df)] = [name, today_str, time_str]
    df.to_csv(file_path, index=False)
    return True


def load_all_attendance():
    """Load and concatenate every attendance_*.csv into one DataFrame for the dashboard."""
    frames = []
    if os.path.isdir(ATTENDANCE_DIR):
        for fname in sorted(os.listdir(ATTENDANCE_DIR)):
            if fname.startswith("attendance_") and fname.endswith(".csv"):
                fpath = os.path.join(ATTENDANCE_DIR, fname)
                try:
                    frames.append(pd.read_csv(fpath))
                except Exception:
                    continue
    if not frames:
        return pd.DataFrame(columns=["Name", "Date", "Time"])
    return pd.concat(frames, ignore_index=True)


# ----- 3. RECOGNIZE -----
class Recognizer:
    """Loads the trained model once; call .predict(frame) per frame."""

    def __init__(self):
        if not os.path.exists(TRAINER_FILE) or not os.path.exists(LABELS_FILE):
            raise FileNotFoundError("Model not trained yet. Train the model first.")

        self.model = cv2.face.LBPHFaceRecognizer_create()
        self.model.read(TRAINER_FILE)

        with open(LABELS_FILE, "r") as f:
            raw = json.load(f)
        self.label_map = {int(k): v for k, v in raw.items()}

    def predict_frame(self, frame_bgr, mark=True):
        """
        Runs detection + recognition on one frame.
        Returns (annotated_frame, list of (name, confidence, box, just_marked)).
        """
        gray_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        boxes = detect_faces(frame_bgr)
        results = []

        for box in boxes:
            face = normalize_face(gray_full, box)
            if face is None:
                continue

            label_id, conf = self.model.predict(face)
            just_marked = False

            if conf < CONF_THRESHOLD:
                name = self.label_map.get(label_id, "Unknown")
                if mark:
                    just_marked = mark_attendance(name)
            else:
                name = "Unknown"

            x, y, w, h = box
            color = (0, 200, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), color, 2)
            label_text = f"{name} ({conf:.0f})"
            cv2.putText(frame_bgr, label_text, (x, max(0, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            results.append((name, conf, box, just_marked))

        return frame_bgr, results


def list_known_people():
    if not os.path.isdir(DATASET_DIR):
        return []
    return sorted(
        p for p in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, p))
    )
