"""
STEP 1 - DATA COLLECTION
Tested for: Python 3.12.4, mediapipe 0.10.13, opencv 4.13, numpy 2.3.4
Run: python 1_collect_data.py
"""

import cv2
import mediapipe as mp
import numpy as np
import os
import time
import urllib.request

DATASET_DIR       = "dataset"
SAMPLES_PER_CLASS = 100
LETTERS           = ["hello", "thankyou", "please", "sorry", "SOS",
                     "yes", "no", "stop"]
TASK_FILE         = "hand_landmarker.task"

os.makedirs(DATASET_DIR, exist_ok=True)

# ── Auto-download MediaPipe hand model ───────────────────────────────
if not os.path.exists(TASK_FILE):
    print("Downloading hand model (~30MB), please wait...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, TASK_FILE)
    print("Download complete!\n")

BaseOptions           = mp.tasks.BaseOptions
HandLandmarker        = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=TASK_FILE),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

# ── Normalize landmarks (scale/position invariant) ───────────────────
def normalize_landmarks(hand_landmarks):
    arr = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32)
    arr -= arr[0]                          # center on wrist
    scale = np.max(np.abs(arr)) or 1.0
    arr /= scale
    return arr.flatten()

# ── Bounding box around hand ─────────────────────────────────────────
def get_hand_bbox(lms, frame_w, frame_h, padding=30):
    xs = [lm.x * frame_w for lm in lms]
    ys = [lm.y * frame_h for lm in lms]
    x1 = max(0, int(min(xs)) - padding)
    y1 = max(0, int(min(ys)) - padding)
    x2 = min(frame_w, int(max(xs)) + padding)
    y2 = min(frame_h, int(max(ys)) + padding)
    return x1, y1, x2, y2

def draw_hand(frame, lms):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms]
    chains = [
        [0,1,2,3,4],[0,5,6,7,8],[0,9,10,11,12],
        [0,13,14,15,16],[0,17,18,19,20],[5,9,13,17]
    ]
    for chain in chains:
        for i in range(len(chain)-1):
            cv2.line(frame, pts[chain[i]], pts[chain[i+1]], (0,200,140), 2)
    for pt in pts:
        cv2.circle(frame, pt, 5, (80,160,255), -1)

def draw_hand_frame(frame, lms, collecting):
    """Draws a glowing bounding box around the detected hand."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = get_hand_bbox(lms, w, h, padding=35)
    color = (0, 220, 80) if collecting else (80, 160, 255)
    # Glow effect: draw thick faded outer rect first
    cv2.rectangle(frame, (x1-3, y1-3), (x2+3, y2+3), tuple(c//3 for c in color), 2)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    # Corner accents
    corner_len = 18
    thick = 3
    for cx, cy, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame, (cx, cy), (cx + dx*corner_len, cy), color, thick)
        cv2.line(frame, (cx, cy), (cx, cy + dy*corner_len), color, thick)

def draw_ui(frame, letter, count, total, collecting, countdown):
    h, w = frame.shape[:2]
    # Top banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 80), (10, 12, 22), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    # Sign badge
    cv2.rectangle(frame, (12, 10), (80, 70), (0, 200, 120), -1)
    cv2.rectangle(frame, (12, 10), (80, 70), (0, 255, 160), 1)
    font_scale = 1.0 if len(letter) == 1 else 0.45
    text_y = 55 if len(letter) == 1 else 47
    cv2.putText(frame, letter[:8], (16, text_y),
                cv2.FONT_HERSHEY_DUPLEX, font_scale, (5, 5, 15), 2)

    if collecting:
        txt = f"Collecting: {count}/{total}"
        col = (0, 220, 100)
    else:
        txt = "Auto-start in 2s  |  SPACE = start now  |  Q = quit"
        col = (140, 140, 180)
    cv2.putText(frame, txt, (92, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1)

    # Progress bar
    if collecting and total > 0:
        bar_w = int((count / total) * (w - 20))
        cv2.rectangle(frame, (10, h-20), (w-10, h-10), (35, 35, 55), -1)
        cv2.rectangle(frame, (10, h-20), (10+bar_w, h-10), (0, 220, 100), -1)
        pct_txt = f"{int(count/total*100)}%"
        cv2.putText(frame, pct_txt, (w//2 - 15, h-12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200,200,200), 1)

    if countdown > 0:
        # Semi-transparent overlay for countdown
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (w//2-70, h//2-70), (w//2+70, h//2+50), (10,10,20), -1)
        cv2.addWeighted(overlay2, 0.7, frame, 0.3, 0, frame)
        cv2.putText(frame, str(countdown), (w//2-28, h//2+30),
                    cv2.FONT_HERSHEY_DUPLEX, 3.5, (0, 220, 100), 6)


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 720)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("ERROR: Cannot open camera.")
        return

    print("="*55)
    print("  SIGN LANGUAGE — DATA COLLECTION  v2.0")
    print("="*55)
    print(f"  Signs to collect : {' | '.join(LETTERS)}")
    print(f"  Samples per sign : {SAMPLES_PER_CLASS}")
    print("  SPACE = start  |  Q = quit")
    print("="*55 + "\n")

    with HandLandmarker.create_from_options(options) as landmarker:
        for letter in LETTERS:
            letter_dir = os.path.join(DATASET_DIR, letter)
            os.makedirs(letter_dir, exist_ok=True)

            existing = len([f for f in os.listdir(letter_dir) if f.endswith('.npy')])
            if existing >= SAMPLES_PER_CLASS:
                print(f"[SKIP] {letter} — already has {existing} samples")
                continue

            print(f"\n>>> Get ready for: [ {letter} ]")
            collecting      = False
            count           = existing
            countdown_val   = 0
            countdown_start = None
            auto_arm_start  = None

            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Camera read failed!")
                    break

                frame  = cv2.flip(frame, 1)
                rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect(mp_img)

                hand_detected = bool(result.hand_landmarks)

                if hand_detected:
                    draw_hand(frame, result.hand_landmarks[0])
                    draw_hand_frame(frame, result.hand_landmarks[0], collecting)

                # Countdown logic
                if countdown_val > 0:
                    elapsed   = time.time() - countdown_start
                    remaining = 3 - int(elapsed)
                    if remaining > 0:
                        draw_ui(frame, letter, count, SAMPLES_PER_CLASS, False, remaining)
                        cv2.imshow("Data Collection", frame)
                        cv2.waitKey(1)
                        continue
                    else:
                        collecting    = True
                        countdown_val = 0

                draw_ui(frame, letter, count, SAMPLES_PER_CLASS, collecting, 0)

                # No-hand indicator
                if not hand_detected and not collecting:
                    cv2.putText(frame, "No hand detected", (10, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 200), 1)

                # Save sample
                if collecting and hand_detected:
                    arr = normalize_landmarks(result.hand_landmarks[0])
                    np.save(os.path.join(letter_dir, f"{count}.npy"), arr)
                    count += 1
                    print(f"  [{letter}] {count}/{SAMPLES_PER_CLASS}", end="\r")
                    if count >= SAMPLES_PER_CLASS:
                        print(f"\n  ✅ Done [{letter}]!")
                        time.sleep(0.4)
                        break

                cv2.imshow("Data Collection", frame)
                key = cv2.waitKey(10)

                if key == ord('q'):
                    print("\nQuitting...")
                    cap.release()
                    cv2.destroyAllWindows()
                    return

                # Auto-start after 2 seconds idle
                if not collecting and countdown_val == 0:
                    if auto_arm_start is None:
                        auto_arm_start = time.time()
                    elif time.time() - auto_arm_start > 2:
                        print(f"  Auto-starting in 3s... sign '{letter}'!")
                        countdown_val   = 3
                        countdown_start = time.time()
                        auto_arm_start  = None

                # Manual start
                if (key == 32 or key == 13) and not collecting and countdown_val == 0:
                    print(f"  Starting in 3s... sign '{letter}'!")
                    countdown_val   = 3
                    countdown_start = time.time()
                    auto_arm_start  = None

    cap.release()
    cv2.destroyAllWindows()
    print("\n✅ All done! Now run: python 2_train_model.py")

if __name__ == "__main__":
    main()
