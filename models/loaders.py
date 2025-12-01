import os
import json
import pyttsx3
import mediapipe as mp
from ultralytics import YOLO
import joblib
from pathlib import Path

def project_path(*parts) -> str:
    return str((Path(__file__).resolve().parent.parent / Path(*parts)).resolve())

# ---------- YOLO ----------
_yolo = None
def get_yolo(weights_path=None):
    global _yolo
    if _yolo is None:
        weights_path = weights_path or project_path("weights", "yolov8n.pt")
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"YOLO weights not found at {weights_path}")
        _yolo = YOLO(weights_path)
    return _yolo

# ---------- MediaPipe Hands ----------
_mp_hands = None
def get_mp_hands():
    global _mp_hands
    if _mp_hands is None:
        _mp_hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6
        )
    return _mp_hands

_mp_draw = mp.solutions.drawing_utils
def get_mp_draw():
    return _mp_draw

# ---------- TTS ----------
_tts = None
def get_tts():
    global _tts
    if _tts is None:
        _tts = pyttsx3.init()
        _tts.setProperty("rate", 155)
    return _tts

# ---------- Sign Model ----------
_SIGN_CLF = None
_SIGN_LABELS = None
def get_sign_model():
    global _SIGN_CLF, _SIGN_LABELS
    model_path = project_path("models", "sign_model.joblib")
    labels_path = project_path("models", "sign_labels.json")
    if os.path.exists(model_path) and os.path.exists(labels_path):
        _SIGN_CLF = joblib.load(model_path)
        with open(labels_path, "r") as f:
            _SIGN_LABELS = json.load(f)
        return _SIGN_CLF, _SIGN_LABELS
    return None, None
