import sys
import os
import time
import platform
import traceback
import cv2
import cvzone
from cvzone.FaceMeshModule import FaceMeshDetector
from ultralytics import YOLO
import pygame
from mouth_detector import MouthDetectionConfig, MouthMovementDetector

# Standard PyInstaller resource_path helper function (supports dev, PyInstaller onefile, and onedir _internal)
def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller (_MEIPASS and _internal) """
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = sys._MEIPASS
    except AttributeError:
        base_path = os.path.dirname(os.path.abspath(__file__))

    # Direct path
    direct_path = os.path.join(base_path, relative_path)
    if os.path.exists(direct_path):
        return direct_path

    # Check in _internal folder (PyInstaller onedir distribution)
    internal_path = os.path.join(base_path, "_internal", relative_path)
    if os.path.exists(internal_path):
        return internal_path

    # Check relative to executable if running as frozen binary
    if getattr(sys, 'frozen', False):
        exe_dir = os.path.dirname(sys.executable)
        exe_internal = os.path.join(exe_dir, "_internal", relative_path)
        if os.path.exists(exe_internal):
            return exe_internal
        exe_direct = os.path.join(exe_dir, relative_path)
        if os.path.exists(exe_direct):
            return exe_direct

    return direct_path

# Ensure working directory points to resource directory
os.chdir(getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__))))

# Configure MediaPipe task models using resource_path
FACE_LANDMARKER_PATH = resource_path("face_landmarker.task")
HAND_LANDMARKER_PATH = resource_path("hand_landmarker.task")
FaceMeshDetector.MODEL_NAME = FACE_LANDMARKER_PATH

try:
    from cvzone.HandTrackingModule import HandDetector
    HandDetector.MODEL_NAME = HAND_LANDMARKER_PATH
except Exception:
    pass

# Initialize Pygame Mixer
pygame.mixer.init()

def load_sound(filename):
    """
    Load an audio file with proper extension wrapped with resource_path().
    """
    if not os.path.splitext(filename)[1]:
        filename = f"{filename}.mp3"
    return pygame.mixer.Sound(resource_path(filename))

# Load Audio Assets with explicit .mp3 extensions via resource_path()
alarm_sleep = pygame.mixer.Sound(resource_path("alarm.mp3"))         # Alarm 1: Sleepy / Eyes closed
alarm_chup = pygame.mixer.Sound(resource_path("chup.mp3"))           # Alarm 2: Talking / Speaking
alarm_idhardekh = pygame.mixer.Sound(resource_path("idhardekh.mp3")) # Alarm 3: Looking away
alarm_phone = pygame.mixer.Sound(resource_path("paudio.mp3"))        # Mobile Phone alarm
alarm_facehide = pygame.mixer.Sound(resource_path("faudio.mp3"))     # Face covered alarm

# Cooldown Configuration (in seconds) between successive triggers of the same alert
COOLDOWNS = {
    'phone': 2.0,
    'talking': 3.0,        # Proper cooldown between "STOP TALKING & FOCUS!" alarms
    'looking_away': 3.0,   # Proper cooldown between "FOCUS ON SCREEN!" alarms
    'sleep': 2.0,
    'facehide': 2.0
}

# Timestamps of when alerts finished playing (or were last triggered)
last_played_time = {k: 0.0 for k in COOLDOWNS}

# Track currently active audio alert ('phone', 'talking', 'looking_away', 'sleep', 'facehide', or None)
current_playing = None

def open_camera(indices=(0, 1), width=1280, height=720):
    """Open the first working camera across Windows backends and indices.

    Tries CAP_DSHOW first on Windows (more reliable in packaged builds),
    then CAP_MSMF, then CAP_ANY, across indices 0 and 1. Releases any
    failed VideoCapture instances before returning or exiting.
    """
    if platform.system() == "Windows":
        backends = [
            ("CAP_DSHOW", cv2.CAP_DSHOW),
            ("CAP_MSMF", cv2.CAP_MSMF),
            ("CAP_ANY", cv2.CAP_ANY),
        ]
    else:
        backends = [("CAP_ANY", cv2.CAP_ANY)]

    for backend_name, backend in backends:
        for idx in indices:
            candidate = None
            try:
                candidate = (
                    cv2.VideoCapture(idx)
                    if backend == cv2.CAP_ANY
                    else cv2.VideoCapture(idx, backend)
                )
                if not candidate.isOpened():
                    print(f"[WARN] Camera backend={backend_name}, index={idx} failed to open.")
                    candidate.release()
                    continue

                candidate.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                candidate.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

                # Verify at least one frame can be read (warmup up to 3 attempts)
                read_ok = False
                for _ in range(3):
                    ok, frame = candidate.read()
                    if ok and frame is not None:
                        read_ok = True
                        break

                if read_ok:
                    print(f"[INFO] Camera opened successfully: backend={backend_name}, index={idx}")
                    return candidate

                print(f"[WARN] Camera backend={backend_name}, index={idx} opened but failed to read frame.")
                candidate.release()
            except Exception as exc:
                print(f"[WARN] Camera backend={backend_name}, index={idx} raised error: {exc}")
                if candidate is not None:
                    candidate.release()

    return None


def pause_on_error():
    """Keep console open on error when launched interactively/via desktop shortcut."""
    try:
        if getattr(sys, "frozen", False) or (sys.stdin is not None and sys.stdin.isatty()):
            input("\nPress Enter to close...")
    except Exception:
        pass


# Initialize Camera
cap = open_camera(indices=(0, 1), width=1280, height=720)

if cap is None or not cap.isOpened():
    print("[ERROR] Could not open any camera (tried indices 0, 1 with CAP_DSHOW, CAP_MSMF, CAP_ANY).")
    print("[ERROR] Ensure no other app is using the webcam and Windows Camera Privacy allows desktop apps.")
    pygame.quit()
    pause_on_error()
    sys.exit(1)

# Initialize Window (WINDOW_NORMAL allows resizing, maximize, and fullscreen)
WINDOW_NAME = "ExamGuard - AI Monitor"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, 1280, 720)
window_maximized = False
is_fullscreen = False

# Initialize Face Mesh and YOLO Model
face_detector = FaceMeshDetector(maxFaces=1)
phone_detector = YOLO(resource_path("yolov8n.pt"))  # COCO pre-trained lightweight model

# COCO Dataset Class Names
classNames = phone_detector.names  # Class '67' is 'cell phone' in standard COCO

# Landmark Indices for Distraction Detection
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
FACE_LEFT = 130
FACE_RIGHT = 243
FACE_CHEEK_LEFT = 234    # Canonical symmetric lateral left face edge
FACE_CHEEK_RIGHT = 454   # Canonical symmetric lateral right face edge
NOSE_TIP = 1
UPPER_LIP = 13           # Inner upper lip
LOWER_LIP = 14           # Inner lower lip

# Frame Counters & Thresholds
closed_frames = 0
SLEEP_THRESHOLD_FRAMES = 12       # ~0.4s of eyes closed triggers sleep warning

covered_frames = 0
COVER_THRESHOLD_FRAMES = 20       # ~0.6 seconds of missing face triggers warning

MOUTH_CONFIDENCE_THRESHOLD = 0.45   # Configurable confidence threshold [0.0 - 1.0]
MOUTH_PERSISTENCE_FRAMES = 8        # Sustained high-confidence frames required before alerting
MOUTH_WINDOW_FRAMES = 30            # Temporal sliding window size (~1-3s depending on FPS)
MOUTH_RETRIGGER_COOLDOWN_SEC = 4.0  # Cooldown after an episode before re-triggering

MOUTH_DETECTION_CONFIG = MouthDetectionConfig(
    window_size=MOUTH_WINDOW_FRAMES,
    confidence_threshold=MOUTH_CONFIDENCE_THRESHOLD,
    persistence_frames=MOUTH_PERSISTENCE_FRAMES,
    retrigger_cooldown_sec=MOUTH_RETRIGGER_COOLDOWN_SEC,
)
mouth_detector = MouthMovementDetector(MOUTH_DETECTION_CONFIG)

look_away_frames = 0
LOOK_AWAY_THRESHOLD_FRAMES = 12   # ~0.4s of sustained looking away triggers warning
LOOK_AWAY_MIN = 0.25              # Normal forward viewing is completely ignored (0.25 - 0.75)
LOOK_AWAY_MAX = 0.75              # Triggers on significant turn to either side

try:
    while True:
        success, img = cap.read()
        if not success:
            print("[INFO] Camera stream ended or frame could not be read.")
            break

        # Check if ANY sound is currently playing to completion
        is_audio_busy = pygame.mixer.get_busy()

        # If audio finished playing, record finish timestamp and reset active tracking state
        if not is_audio_busy and current_playing is not None:
            last_played_time[current_playing] = time.time()
            current_playing = None

        current_time = time.time()

        # ------------------- 1. FACE MESH & BEHAVIOR ANALYSIS -------------------
        img, faces = face_detector.findFaceMesh(img, draw=False)
        is_sleepy = False
        is_face_covered = False
        is_talking = False
        should_trigger_talking = False
        is_looking_away = False

        if faces:
            # Face visible -> Reset covered frames counter
            covered_frames = 0
            face = faces[0]

            # Face scale reference
            face_dist, _ = face_detector.findDistance(face[FACE_LEFT], face[FACE_RIGHT])

            # A. Eye Aspect Ratio (Sleep detection)
            eye_dist, _ = face_detector.findDistance(face[LEFT_EYE_TOP], face[LEFT_EYE_BOTTOM])
            ratio = (eye_dist / face_dist) * 100 if face_dist > 0 else 0

            if ratio < 11.0:
                closed_frames += 1
                if closed_frames >= SLEEP_THRESHOLD_FRAMES:
                    is_sleepy = True
            else:
                closed_frames = 0

            # B. Mouth Movement (Temporal speaking / exaggerated laughter detection)
            mouth_dist, _ = face_detector.findDistance(face[UPPER_LIP], face[LOWER_LIP])
            mouth_ratio = (mouth_dist / face_dist) * 100 if face_dist > 0 else 0

            mouth_result = mouth_detector.update(face, timestamp=current_time)
            is_talking = mouth_result.is_active
            should_trigger_talking = mouth_result.should_trigger

            # C. Gaze / Head Orientation (Looking away left-right detection)
            # Uses canonical symmetric lateral cheek landmarks (234 & 454) relative to nose tip (1)
            d_left = abs(face[NOSE_TIP][0] - face[FACE_CHEEK_LEFT][0])
            d_right = abs(face[FACE_CHEEK_RIGHT][0] - face[NOSE_TIP][0])
            total_span = d_left + d_right

            yaw_ratio = (d_left / total_span) if total_span > 0 else 0.5

            is_turned_away = (yaw_ratio < LOOK_AWAY_MIN or yaw_ratio > LOOK_AWAY_MAX)

            if is_turned_away:
                look_away_frames += 1
                if look_away_frames >= LOOK_AWAY_THRESHOLD_FRAMES:
                    is_looking_away = True
            else:
                look_away_frames = 0

            # Clean dashboard metrics at top
            cvzone.putTextRect(img, f"Eye: {int(ratio)}", (30, 35), scale=1, thickness=1)
            cvzone.putTextRect(img, f"Mouth: {int(mouth_ratio)}", (140, 35), scale=1, thickness=1)
            cvzone.putTextRect(img, f"Gaze: {int(yaw_ratio * 100)}%", (270, 35), scale=1, thickness=1)

        else:
            # Face missing/covered -> Reset counters and increment covered frames counter
            closed_frames = 0
            mouth_detector.reset()
            look_away_frames = 0
            covered_frames += 1
            
            if covered_frames >= COVER_THRESHOLD_FRAMES:
                is_face_covered = True

        # ------------------- 2. PHONE DETECTION -------------------
        results = phone_detector.predict(img, stream=True, verbose=False)
        phone_detected = False

        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])

                if classNames.get(cls_id) == "cell phone" and conf > 0.45:
                    phone_detected = True
                    
                    # Bounding box visual
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 2)
                    cvzone.putTextRect(img, f"Phone detected! {int(conf*100)}%", (x1, max(y1 - 10, 30)), scale=1, thickness=1, colorR=(255, 0, 255))

        # ------------------- 3. ALARM LOGIC & DISPLAY -------------------
        def trigger_alarm(alert_name, sound_obj, interrupt_lower=False):
            global current_playing
            # Do not replay while this alert's audio track is already playing
            if current_playing == alert_name and is_audio_busy:
                return

            # Enforce cooldown period after last completion
            if (current_time - last_played_time.get(alert_name, 0.0)) < COOLDOWNS.get(alert_name, 2.0):
                return

            # Interrupt lower priority alert if needed
            if is_audio_busy and interrupt_lower:
                pygame.mixer.stop()
            elif is_audio_busy:
                return

            sound_obj.play(0)
            current_playing = alert_name
            last_played_time[alert_name] = current_time

        # Priority 1: Phone warning (Active device distraction - highest priority)
        if phone_detected:
            covered_frames = 0
            is_face_covered = False
            cvzone.putTextRect(img, "PUT THE PHONE AWAY!", (50, 100), scale=2, thickness=3, colorR=(0, 165, 255))
            trigger_alarm('phone', alarm_phone, interrupt_lower=True)

        # Priority 2: Speaking / Talking warning ("chup")
        elif is_talking:
            cvzone.putTextRect(img, "STOP TALKING & FOCUS!", (50, 100), scale=2, thickness=3, colorR=(0, 0, 255))
            if should_trigger_talking:
                trigger_alarm('talking', alarm_chup, interrupt_lower=(current_playing in ['looking_away', 'sleep', 'facehide', None]))

        # Priority 3: Looking away left / right warning ("idhardekh")
        elif is_looking_away:
            cvzone.putTextRect(img, "FOCUS ON SCREEN!", (50, 100), scale=2, thickness=3, colorR=(0, 140, 255))
            trigger_alarm('looking_away', alarm_idhardekh, interrupt_lower=(current_playing in ['sleep', 'facehide', None]))

        # Priority 4: Sleep warning ("alarm")
        elif is_sleepy:
            cvzone.putTextRect(img, "WAKE UP & STUDY!", (50, 100), scale=2, thickness=3, colorR=(0, 0, 255))
            trigger_alarm('sleep', alarm_sleep, interrupt_lower=(current_playing in ['facehide', None]))

        # Priority 5: Face covered warning ("faudio")
        elif is_face_covered:
            cvzone.putTextRect(img, "DONT COVER YOUR FACE!", (50, 100), scale=2, thickness=3, colorR=(0, 0, 255))
            trigger_alarm('facehide', alarm_facehide, interrupt_lower=False)

        # Display active warning overlay if audio is still finishing up
        elif is_audio_busy:
            if current_playing == 'phone':
                cvzone.putTextRect(img, "PUT THE PHONE AWAY!", (50, 100), scale=2, thickness=3, colorR=(0, 165, 255))
            elif current_playing == 'talking':
                cvzone.putTextRect(img, "STOP TALKING & FOCUS!", (50, 100), scale=2, thickness=3, colorR=(0, 0, 255))
            elif current_playing == 'looking_away':
                cvzone.putTextRect(img, "FOCUS ON SCREEN!", (50, 100), scale=2, thickness=3, colorR=(0, 140, 255))
            elif current_playing == 'sleep':
                cvzone.putTextRect(img, "WAKE UP & STUDY!", (50, 100), scale=2, thickness=3, colorR=(0, 0, 255))
            elif current_playing == 'facehide':
                cvzone.putTextRect(img, "DONT COVER YOUR FACE!", (50, 100), scale=2, thickness=3, colorR=(0, 0, 255))

        # Render display
        cv2.imshow(WINDOW_NAME, img)

        # Maximize the window once on startup on Windows
        if not window_maximized:
            try:
                if platform.system() == "Windows":
                    import ctypes
                    hwnd = ctypes.windll.user32.FindWindowW(None, WINDOW_NAME)
                    if hwnd:
                        ctypes.windll.user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE = 3
                        window_maximized = True
            except Exception:
                window_maximized = True

        # Check if user closed the window by clicking the 'X' button
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break

        # Check for keyboard inputs: 'q'/'Q'/ESC to exit, 'f'/'F' to toggle fullscreen
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q') or key == 27:
            break
        elif key == ord('f') or key == ord('F'):
            is_fullscreen = not is_fullscreen
            prop = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, prop)

except KeyboardInterrupt:
    pass
except Exception:
    print("[ERROR] Unexpected runtime error:")
    traceback.print_exc()
    pause_on_error()

finally:
    # Proper Exit & Clean Resource Release
    if cap.isOpened():
        cap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    pygame.mixer.stop()
    pygame.mixer.quit()
    pygame.quit()
    sys.exit(0)
