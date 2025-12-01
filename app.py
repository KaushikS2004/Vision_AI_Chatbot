"""
app.py — Vision AI App (YOLO + Face Recognition + Sign-from-Video)

Gestures (from recorded/uploaded video only):
- 👍 Thumbs-up  → Object detection
- 🖐 Open palm  → Face recognition

Install (inside your venv):
  pip install -U ultralytics face_recognition mediapipe==0.10.14 gradio opencv-python numpy pillow

Run:
  python app.py
"""

import os
import glob
import shutil
import subprocess
from typing import List, Tuple, Optional, Dict

import cv2
import numpy as np
import gradio as gr

# DL libs
from ultralytics import YOLO
import face_recognition
import mediapipe as mp

# Use a stable built-in theme; all visual polish is applied via CSS for compatibility
ui_theme = gr.themes.Soft()

# Optional CUDA for YOLO
try:
    import torch
    _HAS_CUDA = torch.cuda.is_available()
except Exception:
    _HAS_CUDA = False


# =================== Utilities ===================

def speak(text: str):
    text = str(text or "").strip()
    if not text:
        return
    if shutil.which("say"):
        try:
            subprocess.run(["say", text], check=False)
            return
        except Exception:
            pass
    for cmd in [["spd-say", text], ["espeak", text]]:
        if shutil.which(cmd[0]):
            try:
                subprocess.run(cmd, check=False)
                return
            except Exception:
                pass
    print(f"[TTS] {text}")


_LAST_FRAME = None  # keep last valid frame for robustness

def sanitize_rgb(img) -> Optional[np.ndarray]:
    """Accept numpy/PIL/dict and return contiguous HxWx3 uint8 RGB; fallback to last good frame."""
    global _LAST_FRAME
    try:
        if isinstance(img, dict) and "image" in img:
            img = img["image"]

        try:
            from PIL import Image
            if img is not None and str(type(img)).endswith("PIL.Image.Image'>"):
                img = np.array(img.convert("RGB"))
        except Exception:
            pass

        if img is None or not isinstance(img, np.ndarray):
            return _LAST_FRAME

        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.ndim != 3:
            return _LAST_FRAME

        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        elif img.shape[2] == 1:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] < 3:
            return _LAST_FRAME

        if img.dtype != np.uint8:
            if img.dtype in (np.float32, np.float64) and np.nanmax(img) <= 1.0:
                img = (img * 255.0).clip(0, 255).astype(np.uint8)
            else:
                img = img.clip(0, 255).astype(np.uint8)

        img = np.ascontiguousarray(img)
        _LAST_FRAME = img
        return img
    except Exception:
        return _LAST_FRAME


# =================== Face Recognition ===================

class FaceGallery:
    def __init__(self, root: str = "known_faces"):
        self.root = root
        self.labels: List[str] = []
        self.encodings: List[np.ndarray] = []
        self._loaded = False
        self.last_report: str = ""

    def load(self) -> Tuple[int, int]:
        self.labels.clear()
        self.encodings.clear()
        report = []
        people_ok, enc_total = 0, 0

        if not os.path.isdir(self.root):
            self._loaded = True
            self.last_report = "known_faces/ not found.\n"
            return 0, 0

        person_dirs = sorted([d for d in glob.glob(os.path.join(self.root, "*")) if os.path.isdir(d)])
        if not person_dirs:
            self.last_report = "No subfolders under known_faces/ (expected known_faces/<Name>/...).\n"
            self._loaded = True
            return 0, 0

        for pdir in person_dirs:
            label = os.path.basename(pdir)
            paths = []
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp", "*.JPG", "*.JPEG", "*.PNG", "*.BMP", "*.WEBP"):
                paths.extend(glob.glob(os.path.join(pdir, ext)))
            paths = sorted(paths)
            report.append(f"[{label}] {len(paths)} file(s)")
            added_for_person = 0

            for p in paths:
                try:
                    if os.path.basename(p).startswith("."):
                        continue

                    img = face_recognition.load_image_file(p)
                    img = sanitize_rgb(img)
                    if img is None:
                        report.append(f"  - {os.path.basename(p)}: INVALID IMAGE")
                        continue

                    h, w = img.shape[:2]
                    if max(h, w) > 1800:
                        scale = 1800.0 / max(h, w)
                        img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)

                    locs = face_recognition.face_locations(img, model="hog", number_of_times_to_upsample=2)
                    if not locs:
                        try:
                            locs = face_recognition.face_locations(img, model="cnn", number_of_times_to_upsample=0)
                        except Exception:
                            pass
                    if not locs:
                        report.append(f"  - {os.path.basename(p)}: NO FACE FOUND")
                        continue

                    cnt = 0
                    encs = face_recognition.face_encodings(
                        img, known_face_locations=locs[:1], num_jitters=2, model="large"
                    )
                    if encs:
                        self.encodings.append(encs[0]); self.labels.append(label); cnt += 1

                    img_flip = np.ascontiguousarray(img[:, ::-1, :])
                    locs_flip = face_recognition.face_locations(img_flip, model="hog", number_of_times_to_upsample=2)
                    if not locs_flip:
                        try:
                            locs_flip = face_recognition.face_locations(img_flip, model="cnn", number_of_times_to_upsample=0)
                        except Exception:
                            pass
                    encs_f = face_recognition.face_encodings(
                        img_flip, known_face_locations=locs_flip[:1] if locs_flip else None, num_jitters=2, model="large"
                    )
                    if encs_f:
                        self.encodings.append(encs_f[0]); self.labels.append(label); cnt += 1

                    added_for_person += cnt
                    enc_total += cnt
                    report.append(f"  - {os.path.basename(p)}: OK ({cnt} enc)")

                except Exception as e:
                    report.append(f"  - {os.path.basename(p)}: ERROR {type(e).__name__}")

            if added_for_person > 0:
                people_ok += 1
            else:
                report.append(f"  -> WARNING: No usable encodings for '{label}'")

        self._loaded = True
        self.last_report = "\n".join(report) + f"\n\nSUMMARY: {enc_total} encodings across {people_ok} people.\n"
        return people_ok, enc_total

    def recognize(
        self, image_rgb: np.ndarray, tolerance: float = 0.65
    ) -> Tuple[str, Optional[Tuple[int, int, int, int]], Dict[str, float]]:
        if not self._loaded:
            self.load()

        locs = face_recognition.face_locations(image_rgb, model="hog", number_of_times_to_upsample=1)
        if not locs:
            try:
                locs = face_recognition.face_locations(image_rgb, model="cnn", number_of_times_to_upsample=0)
            except Exception:
                pass
        if not locs:
            return "No face found", None, {}

        loc = locs[0]
        encs_live = face_recognition.face_encodings(image_rgb, [loc], num_jitters=2, model="large")
        if not encs_live:
            return "No face encodings", None, {}

        q = encs_live[0]
        if not self.encodings:
            return "Unknown", loc, {}

        dists = face_recognition.face_distance(self.encodings, q)

        per_min: Dict[str, float] = {}
        for lab, dist in zip(self.labels, dists):
            d = float(dist)
            if lab not in per_min or d < per_min[lab]:
                per_min[lab] = d

        best_label, best_dist = "Unknown", 10.0
        for lab, d in per_min.items():
            if d < best_dist:
                best_label, best_dist = lab, d

        if best_dist <= tolerance:
            return best_label, loc, per_min
        return "Unknown", loc, per_min


face_db = FaceGallery(root="known_faces")


# =================== Object Detection ===================

class ObjectDetector:
    def __init__(self, model_name: str = "yolov8s.pt"):
        self.model_name = model_name
        self._load_model(model_name)

    def _load_model(self, model_name: str):
        self.model = YOLO(model_name)
        self.device = "cuda" if _HAS_CUDA else "cpu"
        self.fp16 = (self.device == "cuda")

    def reload(self, model_name: str):
        model_name = model_name.strip() if model_name else ""
        if model_name and model_name != self.model_name:
            self.model_name = model_name
            self._load_model(self.model_name)

    def detect(self, image_rgb: np.ndarray, conf: float = 0.35, imgsz: int = 896) -> Tuple[np.ndarray, List[str]]:
        results = self.model.predict(
            source=image_rgb,
            imgsz=int(imgsz),
            conf=float(conf),
            iou=0.5,
            agnostic_nms=True,
            device=self.device,
            half=self.fp16,
            verbose=False,
        )
        res = results[0]
        annotated_bgr = res.plot()
        labels: List[str] = []
        if res.boxes is not None and len(res.boxes) > 0:
            names = res.names
            for b in res.boxes:
                cls_id = int(b.cls[0])
                labels.append(names.get(cls_id, f"id_{cls_id}"))
        return annotated_bgr, labels


detector = ObjectDetector()


# =================== Gestures (Video-based) ===================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

_HANDS = None
_HAND_STYLE = mp_styles.get_default_hand_landmarks_style()
_CONN_STYLE = mp_styles.get_default_hand_connections_style()

def _get_hands():
    global _HANDS
    if _HANDS is None:
        _HANDS = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6,
        )
    return _HANDS

def _reset_hands():
    global _HANDS
    try:
        if _HANDS is not None:
            _HANDS.close()
    except Exception:
        pass
    _HANDS = None

def _gesture_from_landmarks(hand_landmarks) -> str:
    """Return 'thumbs_up', 'open_palm', or 'unknown' based on simple finger-up rules."""
    lm = hand_landmarks.landmark

    def up(i_tip, i_pip):
        return lm[i_tip].y < lm[i_pip].y  # smaller y = higher in image

    thumb_up  = lm[mp_hands.HandLandmark.THUMB_TIP].y < lm[mp_hands.HandLandmark.THUMB_IP].y
    index_up  = up(mp_hands.HandLandmark.INDEX_FINGER_TIP,  mp_hands.HandLandmark.INDEX_FINGER_PIP)
    middle_up = up(mp_hands.HandLandmark.MIDDLE_FINGER_TIP, mp_hands.HandLandmark.MIDDLE_FINGER_PIP)
    ring_up   = up(mp_hands.HandLandmark.RING_FINGER_TIP,   mp_hands.HandLandmark.RING_FINGER_PIP)
    pinky_up  = up(mp_hands.HandLandmark.PINKY_TIP,         mp_hands.HandLandmark.PINKY_PIP)

    fingers_up = sum([index_up, middle_up, ring_up, pinky_up])

    if thumb_up and fingers_up <= 2:
        return "thumbs_up"
    if fingers_up >= 4:
        return "open_palm"
    return "unknown"


def analyze_video_core(video_path: str, mode: str, conf: float, tol: float, imgsz: int,
                       show_landmarks: bool = True, frame_step: int = 3):
    """Read a recorded/uploaded video and apply gesture-driven actions on sampled frames."""
    if not video_path or not os.path.exists(video_path):
        return None, "No video found."

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, "Could not open the video."

    try:
        hands = _get_hands()
    except Exception:
        _reset_hands()
        hands = _get_hands()

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    summary_lines = []
    preview_bgr = None

    idx = 0
    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break
        if idx % frame_step != 0:
            idx += 1
            continue

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = hands.process(frame_rgb)

        if res and res.multi_hand_landmarks:
            hls = res.multi_hand_landmarks[0]
            gesture = _gesture_from_landmarks(hls)

            t_sec = idx / fps
            timestamp = f"{t_sec:.1f}s"
            out_bgr = frame_bgr.copy()

            if show_landmarks:
                mp_drawing.draw_landmarks(out_bgr, hls, mp_hands.HAND_CONNECTIONS, _HAND_STYLE, _CONN_STYLE)

            if gesture == "thumbs_up" or (gesture == "unknown" and mode == "Object Detection"):
                det_img_bgr, labels = detector.detect(frame_rgb, conf=conf, imgsz=imgsz)
                out_bgr = det_img_bgr
                msg = ("I see: " + ", ".join(sorted(set(labels)))) if labels else "No objects."
                summary_lines.append(f"[{timestamp}] 👍 Thumbs-up → {msg}")
                if preview_bgr is None:
                    preview_bgr = out_bgr.copy()

            elif gesture == "open_palm" or (gesture == "unknown" and mode == "Face Recognition"):
                label, loc, _ = face_db.recognize(frame_rgb, tolerance=tol)
                if loc:
                    top, right, bottom, left = loc
                    cv2.rectangle(out_bgr, (left, top), (right, bottom), (0, 255, 0), 2)
                    cv2.putText(out_bgr, label, (left, max(0, top - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                msg = f"This is {label}." if label not in ("Unknown", "No face found", "No face encodings") else label
                summary_lines.append(f"[{timestamp}] 🖐 Open palm → {msg}")
                if preview_bgr is None:
                    preview_bgr = out_bgr.copy()

        idx += 1

    cap.release()

    if preview_bgr is None:
        cap2 = cv2.VideoCapture(video_path)
        if cap2.isOpened():
            mid = max(0, (total // 2) - 1)
            cap2.set(cv2.CAP_PROP_POS_FRAMES, mid)
            ok, fr = cap2.read()
            if ok:
                preview_bgr = fr
            cap2.release()

    if preview_bgr is None:
        return None, "Processed the video but found no usable frames."

    preview_rgb = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
    summary = "No gestures detected. Try clearer hand visibility and lighting." if not summary_lines \
              else "RESULTS:\n" + "\n".join(summary_lines)

    return preview_rgb, summary


# =================== API Endpoints ===================

def api_detect(image_rgb: np.ndarray, conf: float, imgsz: int, model_name: str) -> Tuple[np.ndarray, str]:
    image_rgb = sanitize_rgb(image_rgb)
    if image_rgb is None:
        return None, "Please upload or capture an image."
    if model_name:
        detector.reload(model_name)
    annotated_bgr, labels = detector.detect(image_rgb, conf=conf, imgsz=imgsz)
    if labels:
        counts = {}
        for lbl in labels:
            counts[lbl] = counts.get(lbl, 0) + 1
        summary = ", ".join([f"{k} ({v})" if v > 1 else k for k, v in counts.items()])
        msg = f"I see: {summary}"
    else:
        msg = "I didn't detect anything."
    speak(msg)
    return cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), msg


def api_recognize(image_rgb: np.ndarray, tolerance: float) -> Tuple[np.ndarray, str]:
    image_rgb = sanitize_rgb(image_rgb)
    if image_rgb is None:
        return None, "Please upload or capture an image."
    label, loc, _ = face_db.recognize(image_rgb, tolerance=tolerance)
    out = image_rgb.copy()
    if loc:
        top, right, bottom, left = loc
        cv2.rectangle(out, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(out, label, (left, max(0, top - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    msg = f"This is {label}." if label not in ("Unknown", "No face found", "No face encodings") else label
    speak(msg)
    return out, msg


def reload_gallery() -> str:
    face_db.load()
    return face_db.last_report


# =================== UI ===================

with gr.Blocks(
    title="Vision AI Chatbot",
    theme=ui_theme,
    css=r"""
/* Load Inter font safely */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
* { font-family: Inter, system-ui, -apple-system, Segoe UI, Roboto, 'Helvetica Neue', Arial, 'Noto Sans', 'Liberation Sans', sans-serif; }

/* Layout */
.gradio-container {max-width: 1152px !important; margin: 0 auto;}
.header-card {background: linear-gradient(135deg,#111729 0%,#0E1426 100%);
  border:1px solid #1E2A3E; padding:20px 22px; border-radius: 18px;
  box-shadow: 0 6px 28px rgba(0,0,0,.35); margin-bottom: 14px;}
.header-title {font-size: 26px; font-weight: 800; letter-spacing:.2px;}
.header-sub {opacity:.85; margin-top:6px}
.card {border-radius: 16px !important; border:1px solid #1E2A3E !important; background:#111729 !important;}
.sleek-media img, .sleek-media video, .sleek-media canvas {border-radius: 14px !important; border:1px solid #223047;}
.gr-button {border-radius: 12px !important; padding: 10px 14px !important;}
.gradio-tabs .tabitem {padding-top: 6px;}
.gradio-tabs .tab-nav button {border-radius: 10px !important;}
textarea, input, .gr-textbox {border-radius: 12px !important;}
.section-title {font-size:18px; font-weight:800; margin:10px 0 6px;}
.footer {text-align:center; opacity:.8; margin-top:18px; font-size:14px;}
"""
) as demo:
    # Header (no emoji)
    gr.HTML(
        '''<div class="header-card">
             <div class="header-title">Vision AI Chatbot</div>
             <div class="header-sub">Thumbs-up → <b>Object Detection</b> · Open palm → <b>Face Recognition</b>.
             Upload images or a short video and let the model do the rest.</div>
           </div>'''
    )

    # Diagnostics as a dropdown
    with gr.Row(elem_classes="card"):
        with gr.Column():
            with gr.Accordion("System Status (Diagnostics)", open=False):
                status = gr.Textbox(label=None, interactive=False, value=reload_gallery(), lines=12)
        with gr.Column(scale=0, min_width=220):
            gr.Markdown("")  # spacer
            refresh_btn = gr.Button("🔄 Reload known_faces encodings", variant="secondary")
            refresh_btn.click(fn=reload_gallery, outputs=status)

    # Object Detection
    with gr.Tab("Object Detection"):
        with gr.Group(elem_classes="card"):
            gr.Markdown("### 🔍 Object Detection", elem_classes="section-title")
            model_name = gr.Textbox(value="yolov8s.pt", label="YOLO model (e.g., yolov8s.pt / yolov8m.pt / yolov8n.pt)")
            img_in_det = gr.Image(label="Image (upload or webcam)", sources=["upload", "webcam"],
                                  type="numpy", elem_classes="sleek-media")
            conf_det = gr.Slider(0.1, 0.9, value=0.35, step=0.05, label="Confidence (lower = more detections)")
            imgsz_det = gr.Slider(448, 1280, value=896, step=64, label="Image Size (higher = better recall, slower)")
            run_det = gr.Button("Run Detection")
            img_out_det = gr.Image(label="Detections", interactive=False, elem_classes="sleek-media")
            txt_out_det = gr.Textbox(label="Result", interactive=False)
            run_det.click(api_detect, inputs=[img_in_det, conf_det, imgsz_det, model_name],
                          outputs=[img_out_det, txt_out_det])

    # Face Recognition
    with gr.Tab("Face Recognition"):
        with gr.Group(elem_classes="card"):
            gr.Markdown("### 🧑‍🦰 Face Recognition", elem_classes="section-title")
            img_in_face = gr.Image(label="Image (upload or webcam)", sources=["upload", "webcam"],
                                   type="numpy", elem_classes="sleek-media")
            tol = gr.Slider(0.45, 0.9, value=0.65, step=0.01, label="Match Tolerance (higher = more lenient)")
            run_face = gr.Button("Recognize Face")
            img_out_face = gr.Image(label="Annotated", interactive=False, elem_classes="sleek-media")
            txt_out_face = gr.Textbox(label="Result", interactive=False)
            run_face.click(api_recognize, inputs=[img_in_face, tol], outputs=[img_out_face, txt_out_face])

    # Sign from Video
    with gr.Tab("Sign from Video"):
        with gr.Group(elem_classes="card"):
            gr.Markdown("### 🎞️ Sign from Video", elem_classes="section-title")
            gr.Markdown(
                "Upload or record a short video showing your hand signs. "
                "The app samples frames and reacts to gestures:\n"
                "• 👍 → object detection  • 🖐 → face recognition  \n"
                "_Tip: 5–15 seconds works best._"
            )

            mode_dd = gr.Dropdown(
                label="Forced Mode (used if gesture is unclear)",
                choices=["Auto (use gestures)", "Object Detection", "Face Recognition"],
                value="Auto (use gestures)"
            )
            conf_live = gr.Slider(0.1, 0.9, value=0.35, step=0.05, label="YOLO Confidence")
            tol_live = gr.Slider(0.45, 0.9, value=0.65, step=0.01, label="Face Tolerance")
            imgsz_live = gr.Slider(448, 1280, value=896, step=64, label="YOLO Image Size")
            show_lm = gr.Checkbox(value=True, label="Draw hand landmarks on preview")
            frame_step = gr.Slider(1, 10, value=3, step=1, label="Analyze every Nth frame (higher = faster)")

            vid_in = gr.Video(label="Video (record/upload)", elem_classes="sleek-media")
            vid_out = gr.Image(label="Annotated Preview", interactive=False, elem_classes="sleek-media")
            vid_msg = gr.Textbox(label="Summary", interactive=False, lines=8)

            def analyze_video(video, mode, conf, tol_v, imgsz_v, show_landmarks, step):
                if video is None:
                    return None, "No video uploaded."
                try:
                    conf = 0.35 if conf is None else float(conf)
                    tol_v = 0.65 if tol_v is None else float(tol_v)
                    imgsz_v = 896 if imgsz_v is None else int(imgsz_v)
                    step = 3 if step is None else int(step)
                    preview_rgb, summary = analyze_video_core(
                        video, mode or "Auto (use gestures)",
                        conf=conf, tol=tol_v, imgsz=imgsz_v,
                        show_landmarks=bool(show_landmarks),
                        frame_step=step
                    )
                    return preview_rgb, summary
                except Exception as e:
                    return None, f"Video error: {type(e).__name__}: {e}"

            run_vid = gr.Button("Analyze Video")
            run_vid.click(
                analyze_video,
                inputs=[vid_in, mode_dd, conf_live, tol_live, imgsz_live, show_lm, frame_step],
                outputs=[vid_out, vid_msg]
            )

    # Notes & Footer
    gr.Markdown(
        "#### Notes\n"
        "• Good, even lighting helps both object and face results.\n"
        "• Add images to `known_faces/<name>/...` then use **Reload** in diagnostics.\n"
        "• Change YOLO model in the Object Detection tab (e.g., `yolov8n.pt` for speed)."
    )
    gr.HTML('<div class="footer">Built with Gradio • Built by <b>Kaushik</b>, <b>Arjun</b>, <b>Saravanan</b></div>')

# ===== Functions used above =====

def analyze_video_core(video_path: str, mode: str, conf: float, tol: float, imgsz: int,
                       show_landmarks: bool = True, frame_step: int = 3):
    # (same implementation as defined earlier in this file; kept once to avoid duplication)
    if not video_path or not os.path.exists(video_path):
        return None, "No video found."

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, "Could not open the video."

    try:
        hands = _get_hands()
    except Exception:
        _reset_hands()
        hands = _get_hands()

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    summary_lines = []
    preview_bgr = None

    idx = 0
    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break
        if idx % frame_step != 0:
            idx += 1
            continue

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = hands.process(frame_rgb)

        if res and res.multi_hand_landmarks:
            hls = res.multi_hand_landmarks[0]
            gesture = _gesture_from_landmarks(hls)

            t_sec = idx / fps
            timestamp = f"{t_sec:.1f}s"
            out_bgr = frame_bgr.copy()

            if show_landmarks:
                mp_drawing.draw_landmarks(out_bgr, hls, mp_hands.HAND_CONNECTIONS, _HAND_STYLE, _CONN_STYLE)

            if gesture == "thumbs_up" or (gesture == "unknown" and mode == "Object Detection"):
                det_img_bgr, labels = detector.detect(frame_rgb, conf=conf, imgsz=imgsz)
                out_bgr = det_img_bgr
                msg = ("I see: " + ", ".join(sorted(set(labels)))) if labels else "No objects."
                summary_lines.append(f"[{timestamp}] 👍 Thumbs-up → {msg}")
                if preview_bgr is None:
                    preview_bgr = out_bgr.copy()

            elif gesture == "open_palm" or (gesture == "unknown" and mode == "Face Recognition"):
                label, loc, _ = face_db.recognize(frame_rgb, tolerance=tol)
                if loc:
                    top, right, bottom, left = loc
                    cv2.rectangle(out_bgr, (left, top), (right, bottom), (0, 255, 0), 2)
                    cv2.putText(out_bgr, label, (left, max(0, top - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                msg = f"This is {label}." if label not in ("Unknown", "No face found", "No face encodings") else label
                summary_lines.append(f"[{timestamp}] 🖐 Open palm → {msg}")
                if preview_bgr is None:
                    preview_bgr = out_bgr.copy()

        idx += 1

    cap.release()

    if preview_bgr is None:
        cap2 = cv2.VideoCapture(video_path)
        if cap2.isOpened():
            mid = max(0, (total // 2) - 1)
            cap2.set(cv2.CAP_PROP_POS_FRAMES, mid)
            ok, fr = cap2.read()
            if ok:
                preview_bgr = fr
            cap2.release()

    if preview_bgr is None:
        return None, "Processed the video but found no usable frames."

    preview_rgb = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
    summary = "No gestures detected. Try clearer hand visibility and lighting." if not summary_lines \
              else "RESULTS:\n" + "\n".join(summary_lines)

    return preview_rgb, summary


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", show_api=False)
