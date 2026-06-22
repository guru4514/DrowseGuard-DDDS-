from flask import Flask, Response, jsonify, request, send_from_directory
from flask_cors import CORS
import cv2
import json
import threading
import time
import numpy as np
import os
from detector import DrowsinessDetector

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "frontend"))

# ── Shared state ─────────────────────────────────────────
lock         = threading.Lock()
output_frame = None
current_status = {
    "face_detected": False,
    "ear": 0.0,
    "mar": 0.0,
    "cnn_drowsy": False,
    "ear_alert": False,
    "mar_alert": False,
    "long_eye_closure": False,
    "eye_closure_frames": 0,
    "alert_level": "none",
    "message": "Initializing..."
}

detector = DrowsinessDetector(
    predictor_path="shape_predictor_68_face_landmarks.dat",
    cnn_model_path="models/drowsiness_cnn.h5"
)
# ─────────────────────────────────────────────────────────


def capture_loop():
    """Background thread: read webcam, run detection, update shared frame."""
    global output_frame, current_status
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        annotated, status = detector.process_frame(frame)

        with lock:
            output_frame = annotated.copy()
            current_status = status

        time.sleep(0.01)   # ~100fps cap for CPU safety


def generate_mjpeg():
    """Yield MJPEG stream."""
    global output_frame
    while True:
        with lock:
            if output_frame is None:
                time.sleep(0.05)
                continue
            ret, buf = cv2.imencode(".jpg", output_frame,
                                    [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ret:
                continue
            frame_bytes = buf.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            frame_bytes +
            b"\r\n"
        )
        time.sleep(0.033)   # ~30 fps to client


@app.route("/video_feed")
def video_feed():
    return Response(generate_mjpeg(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/status")
def status():
    with lock:
        return jsonify(current_status)


@app.route("/reset", methods=["POST"])
def reset():
    detector.reset_counters()
    return jsonify({"ok": True})


if __name__ == "__main__":
    t = threading.Thread(target=capture_loop, daemon=True)
    t.start()
    app.run(host="0.0.0.0", port=5000, threaded=True)