# Student Attendance System

Face models (all permissively licensed, safe for commercial deployment - no InsightFace code or weights):

| Stage | Model | License | Source |
|---|---|---|---|
| Detection + 5 landmarks | YuNet (`face_detection_yunet_2026may.onnx`) | MIT | OpenCV Model Zoo |
| Recognition (128-d) | SFace / MobileFaceNet (`face_recognition_sface_2021dec.onnx`) | Apache-2.0 | OpenCV Model Zoo |

Both run on ONNX Runtime (CPU by default, NVIDIA GPU with `onnxruntime-gpu` + `ATT_GPU=1`).

## Setup
1) Create a virtual env and install all the requirements in requirements.txt
    >> python -m venv .venv && source .venv/bin/activate
    >> pip install -r requirements.txt
2) Download the face models (once; ~38 MB, SHA-256 verified, saved in ./models)
    >> python download_models.py
3) Start the APIs of the face backend in terminal 1
    >> uvicorn webapp.main:app --port 8000
4) Run the ui in terminal 2
    >> cd frontend
    >> npm install
    >> npm run dev  # http://localhost:5173

Command-line scripts work as before (`enroll.py`, then `attendance.py`). Embeddings files from the
old model are refused with a clear message - re-run `enroll.py`.

## Settings (Admin > Settings) - new defaults for SFace
| Setting | Old (buffalo_l) | New (SFace) |
|---|---|---|
| Mark present at similarity | 0.40 | 0.50 |
| Suggest for review at | 0.30 | 0.42 |
| Detector input size / tiles | 1280 / 2 | 1600 / 3 |
| Detector confidence | 0.45 | 0.60 |
| Flag look-alike enrollments at | 0.60 | 0.70 |

Saved values for these are reset once, automatically, on the first start after the upgrade.
SFace gives *different* people higher similarity than ArcFace did, so do not lower the present
threshold below ~0.48 without checking the validation report.

## Environment variables
| Variable | Default | Meaning |
|---|---|---|
| `ATT_MODEL_DIR` | `./models` | where the .onnx files live |
| `ATT_GPU` | `0` | `1` = use CUDA if onnxruntime-gpu is installed |
| `ATT_DATA_DIR` | `./data` | database, photos, crops |
| `ATT_ADMIN_USER` / `ATT_ADMIN_PASS`, `ATT_EMPLOYEE_USER` / `ATT_EMPLOYEE_PASS`, `ATT_SECRET_KEY` | demo values | **change before real use** |

## Sections: one student, many sections
A student can belong to several sections (core class plus subject or elective groups). Each
timetable slot still belongs to one section, and its roster is everyone in that section.
- **Students page:** select students, then "Sections of selected" -> Add to / Remove from.
- **Spreadsheet (Sections page):** one row per student-section pair, or several sections in one
  cell (`CSE-A, ML-Elective`). Missing sections are created. Rows only add memberships.
Existing databases are migrated automatically on the next start.

## Camera (class photos and enrollment)
- **Class page:** "Take photos with camera" (in-app camera) or, on phones, "Use phone camera app".
- **Enrollment page:** "Enroll with camera" captures front / left 45 / right 45 with live
  guidance (move closer, turn left/right, hold still) and auto-captures when the pose is right.

Browsers only allow the camera on **HTTPS or localhost**. On the same computer,
http://localhost:5173 works. To test from a phone on the same Wi-Fi:
    mkcert -install && mkcert 192.168.1.20 localhost        # your computer's LAN IP
    cd frontend
    VITE_HTTPS_CERT=./192.168.1.20+1.pem VITE_HTTPS_KEY=./192.168.1.20+1-key.pem npm run dev
    # open https://192.168.1.20:5173 on the phone
For production, serve the built frontend and the API behind HTTPS (nginx/Caddy). A mobile app
can wrap the same frontend with Capacitor; it then needs camera permission in the app manifest.
