# ExamGuard

**ExamGuard** is a real-time, webcam-based AI study and focus monitoring desktop application built with Python, OpenCV, MediaPipe FaceMesh, and YOLOv8. It monitors common distractions while studying or preparing for exams, displays live visual alerts, and plays audio reminders.

---

## Features

- **Mobile Phone Detection:** Uses a pre-trained YOLOv8n (`yolov8n.pt`) model to detect cell phones in the camera frame and trigger an alert (`PUT THE PHONE AWAY!`).
- **Temporal Mouth Movement Detection:** Uses multi-frame geometric and oscillatory analysis (`mouth_detector.py`) over MediaPipe FaceMesh landmarks to detect speaking, laughing, and exaggerated mouth movements while suppressing static closed smiles and static toothy smiles.
- **Gaze / Looking Away Detection:** Tracks horizontal head orientation using symmetric facial landmarks to detect sustained left/right turns (`FOCUS ON SCREEN!`).
- **Sleep / Eyes-Closed Detection:** Monitors eye aspect ratio across consecutive frames (`WAKE UP & STUDY!`).
- **Face Covered / Missing Detection:** Alerts when no face is visible for a sustained period (`DONT COVER YOUR FACE!`).
- **Prioritized Audio Alerts & Cooldowns:** Plays distinct MP3 alerts for each event with priority ordering and cooldown handling to prevent overlapping spam.
- **Windows Camera Backend Fallback:** Automatically tries `cv2.CAP_DSHOW`, `cv2.CAP_MSMF`, and `cv2.CAP_ANY` across camera indices `0` and `1`, verifies frame reads, releases failed handles, and logs diagnostic messages.
- **Interactive Controls:** Resizable window that maximizes on startup on Windows, fullscreen toggle (`F`), and clean exit (`Q` or `Esc`).

---

## Technologies Used

- **Python 3.11** (recommended; validated with Python 3.11.9)
- **OpenCV (`opencv-python`)** — Webcam capture, frame rendering, window controls
- **MediaPipe & cvzone** — Facial landmark detection (`FaceMeshDetector`)
- **Ultralytics YOLOv8 (`yolov8n.pt`)** — Real-time cell phone object detection
- **Pygame (`pygame.mixer`)** — Audio alert playback
- **PyInstaller** — Optional Windows executable packaging via `ExamGuard.spec`

---

## Project Structure

```text
ExamGuard/
├── app.py                   # Main application loop, UI overlays, camera fallback, and alarm logic
├── mouth_detector.py        # Multi-frame temporal mouth movement detector
├── test_mouth_detector.py   # Unit tests for mouth movement detection
├── requirements.txt         # Python dependency list
├── ExamGuard.spec           # PyInstaller build specification
├── yolov8n.pt               # YOLOv8n object detection model
├── face_landmarker.task     # MediaPipe Face Landmarker model
├── hand_landmarker.task     # MediaPipe Hand Landmarker model
├── alarm.mp3                # Sleep / eyes-closed alert sound
├── chup.mp3                 # Talking / mouth movement alert sound
├── idhardekh.mp3            # Looking-away alert sound
├── paudio.mp3               # Phone detected alert sound
├── faudio.mp3               # Face covered / missing alert sound
├── .gitignore               # Git ignore rules
├── .gitattributes           # Git attributes
└── README.md                # Project documentation
```

---

## Required Model Files and Audio Assets

Keep the following files in the project root directory alongside `app.py`:

- **Models:**
  - `yolov8n.pt`
  - `face_landmarker.task`
  - `hand_landmarker.task`
- **Audio alerts:**
  - `alarm.mp3` (sleep warning)
  - `chup.mp3` (talking / mouth movement warning)
  - `idhardekh.mp3` (looking-away warning)
  - `paudio.mp3` (phone detected warning)
  - `faudio.mp3` (face covered / missing warning)

---

## Two Ways to Use ExamGuard

### Option 1: Easy Way (Windows Executable — No Python Needed)

1. Go to the **Releases** page on GitHub and download **`ExamGuard-Windows.zip`**.
2. Right-click `ExamGuard-Windows.zip` and choose **Extract All...**.
3. Open the extracted **`ExamGuard`** folder and double-click **`ExamGuard.exe`**.

All required models (`yolov8n.pt`, `face_landmarker.task`, `hand_landmarker.task`), audio alerts, and runtime libraries are already bundled inside the folder.

---

### Option 2: Developer / Run from Source

#### Prerequisites

- Windows 10 or 11
- Working webcam and speakers/headphones
- **Python 3.11** (recommended for compatibility with `pygame` and `mediapipe`)

#### Setup

1. Clone or download this repository and open PowerShell in the project directory:

   ```powershell
   cd "path\to\ExamGuard"
   ```

2. Create and activate a virtual environment:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Upgrade `pip` and install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

4. Ensure all required model files (`yolov8n.pt`, `face_landmarker.task`, `hand_landmarker.task`) and audio alert files (`alarm.mp3`, `chup.mp3`, `idhardekh.mp3`, `paudio.mp3`, `faudio.mp3`) remain in the project root folder alongside `app.py`.

5. Run ExamGuard:

   ```powershell
   python app.py
   ```

### Controls

- **`F`** — Toggle fullscreen mode
- **`Q`** or **`Esc`** — Quit the application cleanly
- Closing the window (`X`) also exits and releases the camera and audio resources

### Optional: Building a Windows Executable

You can package ExamGuard as a Windows `onedir` bundle using the included PyInstaller spec:

```powershell
python -m PyInstaller --noconfirm ExamGuard.spec
```

The output will be created in `dist\ExamGuard\ExamGuard.exe`.

---

## How to Run Tests

Run the synthetic landmark behavioral tests for `mouth_detector.py`:

```powershell
python -m unittest test_mouth_detector.py -v
```

These tests verify:
- Normal closed smiling does not trigger an alert
- Static open/toothy smiling does not trigger an alert
- Single-frame mouth-open spikes do not trigger an alert
- Normal speaking triggers an alert once per episode
- Laughing (wide/corner-lifted with oscillation) triggers an alert once per episode
- Loud/exaggerated speaking triggers an alert once per episode
- Cooldown and re-triggering work properly after returning to rest

---

## Important Webcam and Privacy Information

- **Local processing only:** All webcam frames are processed locally on your device in real time. ExamGuard does **not** record, save, or upload video or images.
- **No microphone recording:** ExamGuard uses camera-based facial landmarks only and does **not** record or analyze microphone audio. Because visual landmarks measure mouth *movement* rather than acoustic *volume*, quiet vs. loud speech cannot be separated by decibels without explicit audio input.
- **Camera permissions (Windows):** Ensure **Settings → Privacy & security → Camera → Let desktop apps access your camera** is enabled, and close other apps (Zoom, Meet, Teams, Camera app) that may lock the webcam.
- **Mouth detection note:** Mouth movement alone does not prove suspicious activity; it is intended as a lightweight study-focus reminder.

---

## License

Provided as-is for educational and personal use.
