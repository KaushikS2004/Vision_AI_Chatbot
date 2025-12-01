# models/pipeline.py
from PIL import Image, ImageOps
import cv2
import numpy as np
import tempfile
from pathlib import Path
import os
import re

# Optional HEIC support (safe if not installed)
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception:
    pass

import face_recognition

from .loaders import (
    get_yolo,
    get_mp_hands,
    get_tts,
    get_sign_model,
    project_path,
)

# ---------------- Product KB (extend as you like) ----------------
PRODUCT_KB = {
    "coke":  {"name": "Coca-Cola (regular)", "serving": "355 ml can", "calories": 140},
    "pepsi": {"name": "Pepsi (regular)",     "serving": "355 ml can", "calories": 150},
    "kitkat":{"name": "KitKat (4-finger)",   "serving": "41.5 g",     "calories": 209},
}
ALIASES = {
    "coke":  ["coke", "coca cola", "coca-cola", "coca–cola", "cola"],
    "pepsi": ["pepsi"],
    "kitkat":["kitkat", "kit kat", "kit-kat"]
}

def resolve_product_key(text: str, labels: list[str]):
    t = (text or "").lower()
    for key, names in ALIASES.items():
        if any(alias in t for alias in names):
            return key
    for key, names in ALIASES.items():
        if any(any(alias in l.lower() for alias in names) for l in labels):
            return key
    return None


# ---------------- YOLO object detection ----------------
def yolo_detect_labels_and_image(image: Image.Image):
    """
    Returns (labels, annotated_image)
    """
    model = get_yolo()
    res = model.predict(image, verbose=False)
    labels = []
    annotated = image
    if len(res):
        r0 = res[0]
        names = model.names
        if r0.boxes is not None:
            for b in r0.boxes:
                cls_id = int(b.cls[0])
                labels.append(names.get(cls_id, str(cls_id)))
        # pretty plot for UI
        bgr = r0.plot()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        annotated = Image.fromarray(rgb)
    return labels, annotated


# ---------------- OCR (optional) ----------------
def ocr_read_text(pil_image: Image.Image) -> str | None:
    """
    Returns OCR text if pytesseract + Tesseract installed; else None.
    """
    try:
        import pytesseract
        text = pytesseract.image_to_string(pil_image)
        clean = re.sub(r"\s+", " ", text).strip()
        return clean or None
    except Exception:
        return None


# ---------------- Face recognition ----------------
TOLERANCE = 0.64

def run_face_recognition(image: Image.Image):
    """
    Detect & identify known faces from /known_faces.
    Returns (annotated_image, names_list)
    """
    rgb = np.array(ImageOps.exif_transpose(image).convert("RGB"))

    # Load known encodings
    known_dir = project_path("known_faces")
    os.makedirs(known_dir, exist_ok=True)
    known_enc, known_names = [], []

    for fname in sorted(os.listdir(known_dir)):
        if fname.lower().endswith((".jpg", ".jpeg", ".png")):
            try:
                arr = np.array(Image.open(os.path.join(known_dir, fname)).convert("RGB"))
                encs = face_recognition.face_encodings(arr)
                if encs:
                    known_enc.append(encs[0])
                    known_names.append(os.path.splitext(fname)[0])
            except Exception as e:
                print(f"[known_faces] skip {fname}: {e}")

    # Detect faces in input
    locs = face_recognition.face_locations(rgb, number_of_times_to_upsample=1, model="hog")
    if not locs:
        # fallback to CNN if available
        try:
            locs = face_recognition.face_locations(rgb, number_of_times_to_upsample=1, model="cnn")
        except Exception:
            pass
    encs = face_recognition.face_encodings(rgb, locs)

    names = []
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for (top, right, bottom, left), enc in zip(locs, encs):
        name = "Unknown"
        if known_enc:
            matches = face_recognition.compare_faces(known_enc, enc, tolerance=TOLERANCE)
            dists   = face_recognition.face_distance(known_enc, enc)
            if len(dists):
                best = int(np.argmin(dists))
                if matches[best]:
                    name = known_names[best]
        names.append(name)
        cv2.rectangle(bgr, (left, top), (right, bottom), (0,255,0), 2)
        cv2.putText(bgr, name, (left, max(20, top-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    annotated = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return annotated, names


# ---------------- Sign-language (basic commands) ----------------
def _extract_features_from_landmarks(lm) -> np.ndarray:
    # 21 landmarks × (x,y,z), normalized by wrist (0)
    wx, wy, wz = lm[0].x, lm[0].y, lm[0].z
    feats = []
    for j in range(21):
        feats += [lm[j].x - wx, lm[j].y - wy, lm[j].z - wz]
    return np.array(feats, dtype=np.float32)

SIGN_TO_TEXT = {
    # Map trained sign labels -> phrases
    "HELLO": "hello",
    "HI": "hi",
    "WHAT_IS_THIS": "what is this",
    "CALORIES": "how many calories does this have",
    "READ_LABEL": "read label",
}

def sign_video_to_text(video_path: str) -> str | None:
    """
    Uses trained RandomForest (if present) to map a short video to a command phrase.
    Returns phrase or None.
    """
    clf, labels = get_sign_model()
    if clf is None:
        return None

    import mediapipe as mp
    hands = get_mp_hands()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    votes = {}
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(cv2.resize(frame, (0,0), fx=0.7, fy=0.7), cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)
        if result.multi_hand_landmarks:
            lm = result.multi_hand_landmarks[0].landmark
            feats = _extract_features_from_landmarks(lm).reshape(1, -1)
            pred = clf.predict(feats)[0]
            votes[pred] = votes.get(pred, 0) + 1

    cap.release()
    if not votes:
        return None
    label = max(votes, key=votes.get)
    return SIGN_TO_TEXT.get(label)


# ---------------- TTS helper ----------------
def tts_save_wav(text: str) -> str | None:
    if not text:
        return None
    engine = get_tts()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as fp:
        out_path = fp.name
    engine.save_to_file(text, out_path)
    engine.runAndWait()
    return out_path
