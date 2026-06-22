# DrowseGuard (Driver Drowsiness Detection System)

Real-time driver drowsiness monitoring using a webcam. The backend runs a Flask server that:
- Captures webcam frames and performs drowsiness detection (EAR + MAR)
- Optionally uses a CNN model for eye-state classification
- Serves a live MJPEG stream and a dashboard UI

## Project Structure

- `backend/` — Flask API + OpenCV/dlib/TensorFlow detection pipeline
- `frontend/` — Single-page dashboard (served by Flask at `/`)
- `models/` — (currently empty) project-level model artifacts (not used by the running app)

## Requirements

- Windows 10/11 (works on other OSes too, but instructions below are Windows-first)
- Python (a virtual environment is recommended)
- A working webcam

## Setup (Windows)

From the repository root:

```powershell
# 1) Create and activate a virtual environment
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1

# 2) Install Python dependencies
pip install -r backend\requirements.txt
```

Notes:
- This repo uses `backend/requirements.txt`.
- On Windows, installing `dlib` can be difficult. If `pip install dlib` fails, try installing a prebuilt wheel package instead:

```powershell
pip install dlib-bin
```

## Run the Project

Start the Flask backend **from the `backend/` folder** (important so relative model/predictor paths resolve):

```powershell
cd backend
python app.py
```

Then open:
- http://127.0.0.1:5000

Stop the server with `Ctrl+C`.

## CNN Model (Optional)

By default, the app will run with geometric features (EAR + MAR). If the CNN model file is missing, the backend prints a message similar to:

> `CNN model not found ... Running EAR+MAR only.`

To enable CNN eye classification, provide the file at:

- `backend/models/drowsiness_cnn.h5`

### Train the CNN (optional)

`backend/train_model.py` expects a dataset layout like:

```
backend/data/
  train/
    open/
    closed/
  val/
    open/
    closed/
```

To train and save the model:

```powershell
cd backend
python train_model.py
```

This will attempt to save:
- `backend/models/drowsiness_cnn.h5`
- `backend/models/accuracy_curve.png`
- `backend/models/confusion_matrix.png`

## API Endpoints

- `GET /` — Dashboard UI (serves `frontend/index.html`)
- `GET /video_feed` — MJPEG webcam stream
- `GET /status` — JSON status (EAR/MAR/alerts)
- `POST /reset` — Reset alert counters

## Troubleshooting

- **No camera feed / black screen**: Ensure a webcam is connected and not in use by another app. The backend uses `cv2.VideoCapture(0)`.
- **`shape_predictor_68_face_landmarks.dat` not found**: Run from `backend/` (`cd backend; python app.py`).
- **Port already in use**: Close the process using port 5000 or change the port in `backend/app.py`.
- **TensorFlow/oneDNN startup logs**: These are normal informational logs on startup.
