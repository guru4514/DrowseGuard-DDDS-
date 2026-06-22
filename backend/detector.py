import cv2
import numpy as np
from scipy.spatial import distance as dist
import dlib
from imutils import face_utils
import tensorflow as tf

# ── Thresholds ───────────────────────────────────────────
EAR_THRESHOLD       = 0.25   # below → eye closing
MAR_THRESHOLD       = 0.60   # above → yawning
CONSEC_FRAMES_EAR   = 20     # ~0.67s at 30fps before alert
CONSEC_FRAMES_MAR   = 15
CNN_DROWSY_CONF     = 0.75   # CNN must be ≥75% confident

# dlib landmark indices
(L_START, L_END) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(R_START, R_END) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
(M_START, M_END) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]
# ─────────────────────────────────────────────────────────


def eye_aspect_ratio(eye):
    """Compute EAR for one eye."""
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)


def mouth_aspect_ratio(mouth):
    """Compute MAR (mouth openness ratio)."""
    A = dist.euclidean(mouth[2], mouth[10])   # 51-59
    B = dist.euclidean(mouth[4], mouth[8])    # 53-57
    C = dist.euclidean(mouth[0], mouth[6])    # 49-55
    return (A + B) / (2.0 * C)


def extract_eye_roi(frame, eye_pts, padding=4):
    """Crop and preprocess eye region for CNN."""
    (x, y, w, h) = cv2.boundingRect(np.array(eye_pts))
    roi = frame[
        max(0, y - padding): y + h + padding,
        max(0, x - padding): x + w + padding
    ]
    if roi.size == 0:
        return None
    roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    roi = cv2.resize(roi, (24, 24))
    roi = roi.astype("float32") / 255.0
    roi = np.expand_dims(roi, axis=-1)   # (24,24,1)
    roi = np.expand_dims(roi, axis=0)    # (1,24,24,1)
    return roi


class DrowsinessDetector:
    def __init__(self, predictor_path="shape_predictor_68_face_landmarks.dat",
                 cnn_model_path="models/drowsiness_cnn.h5"):

        self.detector  = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(predictor_path)

        # Load CNN (optional – graceful fallback if missing)
        self.cnn = None
        try:
            self.cnn = tf.keras.models.load_model(cnn_model_path)
            print("✅ CNN model loaded.")
        except Exception as e:
            print(f"⚠️  CNN model not found ({e}). Running EAR+MAR only.")

        self.ear_counter  = 0
        self.mar_counter  = 0
        self.ear_alert    = False
        self.mar_alert    = False

    def reset_counters(self):
        self.ear_counter = 0
        self.mar_counter = 0
        self.ear_alert   = False
        self.mar_alert   = False

    def process_frame(self, frame):
        """
        Returns:
            annotated_frame : BGR frame with overlays
            status          : dict with keys –
                ear, mar, cnn_drowsy, ear_alert, mar_alert,
                alert_level  ('none' | 'warning' | 'danger')
                message
        """
        gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects  = self.detector(gray, 0)

        status = {
            "face_detected": len(rects) > 0,
            "ear": 0.0,
            "mar": 0.0,
            "cnn_drowsy": False,
            "ear_alert": False,
            "mar_alert": False,
            "alert_level": "none",
            "message": "Driver Alert ✅"
        }

        if not rects:
            status["alert_level"] = "warning"
            status["message"]     = "No face detected – check camera"
            return frame, status

        # ── Use largest detected face ──────────────────────
        rect  = max(rects, key=lambda r: r.area())
        shape = self.predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        left_eye  = shape[L_START:L_END]
        right_eye = shape[R_START:R_END]
        mouth     = shape[M_START:M_END]

        # ── EAR ───────────────────────────────────────────
        ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
        status["ear"] = round(float(ear), 3)

        # ── MAR ───────────────────────────────────────────
        mar = mouth_aspect_ratio(mouth)
        status["mar"] = round(float(mar), 3)

        # ── CNN eye-state ─────────────────────────────────
        cnn_drowsy = False
        if self.cnn is not None:
            for eye_pts in [left_eye, right_eye]:
                roi = extract_eye_roi(frame, eye_pts)
                if roi is not None:
                    pred = self.cnn.predict(roi, verbose=0)[0]
                    # index 1 = "closed / drowsy"
                    if pred[1] >= CNN_DROWSY_CONF:
                        cnn_drowsy = True
                        break
        status["cnn_drowsy"] = cnn_drowsy

        # ── Counter logic ─────────────────────────────────
        ear_low = ear < EAR_THRESHOLD
        mar_high = mar > MAR_THRESHOLD

        # EAR alert: low EAR AND (CNN confirms OR no CNN loaded)
        if ear_low and (cnn_drowsy or self.cnn is None):
            self.ear_counter += 1
        else:
            self.ear_counter = max(0, self.ear_counter - 1)

        if mar_high:
            self.mar_counter += 1
        else:
            self.mar_counter = max(0, self.mar_counter - 1)

        self.ear_alert = self.ear_counter >= CONSEC_FRAMES_EAR
        self.mar_alert = self.mar_counter >= CONSEC_FRAMES_MAR
        status["ear_alert"] = self.ear_alert
        status["mar_alert"] = self.mar_alert

        # ── Alert level ───────────────────────────────────
        if self.ear_alert and self.mar_alert:
            status["alert_level"] = "danger"
            status["message"]     = "🚨 DANGER: DROWSY! Pull over immediately!"
        elif self.ear_alert:
            status["alert_level"] = "warning"
            status["message"]     = "⚠️ Eyes closing — Drink water & rest!"
        elif self.mar_alert:
            status["alert_level"] = "warning"
            status["message"]     = "⚠️ Yawning detected — Drink water & rest!"
        else:
            status["alert_level"] = "none"
            status["message"]     = "Driver Alert ✅"

        # ── Draw overlays ──────────────────────────────────
        self._draw_overlay(frame, shape, left_eye, right_eye, mouth,
                           ear, mar, status["alert_level"])

        return frame, status

    def _draw_overlay(self, frame, shape, left_eye, right_eye, mouth,
                      ear, mar, alert_level):
        COLOR = {
            "none":    (0, 220, 100),
            "warning": (0, 200, 255),
            "danger":  (0, 60, 255)
        }
        c = COLOR.get(alert_level, (255, 255, 255))

        # Draw eye hulls
        for eye in [left_eye, right_eye]:
            hull = cv2.convexHull(eye)
            cv2.drawContours(frame, [hull], -1, c, 1)

        # Draw mouth hull
        mouth_hull = cv2.convexHull(mouth)
        cv2.drawContours(frame, [mouth_hull], -1, c, 1)

        # Metrics text
        cv2.putText(frame, f"EAR: {ear:.3f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, c, 2)
        cv2.putText(frame, f"MAR: {mar:.3f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, c, 2)

        # Alert banner
        if alert_level == "danger":
            cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]),
                          (0, 0, 200), 6)
            cv2.putText(frame, "!! DROWSY – PULL OVER !!",
                        (30, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 0, 255), 2)
        elif alert_level == "warning":
            cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]),
                          (0, 165, 255), 4)