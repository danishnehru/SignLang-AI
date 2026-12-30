"""
STEP 3 - REAL-TIME TRANSLATOR  v2.0
Tested for: Python 3.12.4, mediapipe 0.10.13, opencv 4.13,
            scikit-learn 1.7.2, numpy 2.3.4, pyttsx3 2.90

Run: python 3_realtime.py

Controls:
  SPACE     = add space to sentence
  BACKSPACE = delete last character
  C         = clear sentence
  S         = speak sentence aloud
  H         = toggle sign history panel
  Q         = quit
"""

import cv2
import mediapipe as mp
import numpy as np
import pickle
import time
import os
import urllib.request
import pyttsx3

# ── Config ───────────────────────────────────────────────────────────
MODEL_PATH   = "model.pkl"
TASK_FILE    = "hand_landmarker.task"
HOLD_SECONDS = 1.5
MIN_CONF     = 0.55

# ── TTS ──────────────────────────────────────────────────────────────
tts = pyttsx3.init()
tts.setProperty('rate', 150)

def speak(text):
    if not text.strip():
        return
    tts.say(text.strip())
    tts.runAndWait()

# ── Load model ────────────────────────────────────────────────────────
if not os.path.exists(MODEL_PATH):
    print("ERROR: model.pkl not found! Run 2_train_model.py first.")
    exit()

with open(MODEL_PATH, "rb") as f:
    payload = pickle.load(f)
clf     = payload["model"]
classes = payload["classes"]
print(f"✅ Model loaded — {len(classes)} classes: {classes}")

# ── Download hand model ──────────────────────────────────────────────
if not os.path.exists(TASK_FILE):
    print("Downloading hand model (~30MB)...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, TASK_FILE)

BaseOptions           = mp.tasks.BaseOptions
HandLandmarker        = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=TASK_FILE),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.5,
)

# ── Normalize (must match collection) ────────────────────────────────
def normalize_landmarks(lms):
    arr = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
    arr -= arr[0]
    scale = np.max(np.abs(arr)) or 1.0
    arr /= scale
    return arr.flatten()

# ── Bounding box ─────────────────────────────────────────────────────
def get_hand_bbox(lms, w, h, padding=35):
    xs = [lm.x * w for lm in lms]
    ys = [lm.y * h for lm in lms]
    x1 = max(0, int(min(xs)) - padding)
    y1 = max(0, int(min(ys)) - padding)
    x2 = min(w, int(max(xs)) + padding)
    y2 = min(h, int(max(ys)) + padding)
    return x1, y1, x2, y2

def draw_hand_skeleton(frame, lms):
    h, w = frame.shape[:2]
    pts  = [(int(lm.x * w), int(lm.y * h)) for lm in lms]
    chains = [
        [0,1,2,3,4], [0,5,6,7,8], [0,9,10,11,12],
        [0,13,14,15,16], [0,17,18,19,20], [5,9,13,17]
    ]
    for chain in chains:
        for i in range(len(chain)-1):
            cv2.line(frame, pts[chain[i]], pts[chain[i+1]], (0,200,140), 2)
    for pt in pts:
        cv2.circle(frame, pt, 5, (80,160,255), -1)
        cv2.circle(frame, pt, 5, (0,200,140), 1)

def draw_hand_frame(frame, lms, letter, hold_pct, confirmed):
    """Animated bounding box with label that shows current prediction."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = get_hand_bbox(lms, w, h)

    # Color logic
    if letter == "SOS":
        base_color  = (0, 0, 220)
        glow_color  = (40, 40, 255)
        label_color = (0, 0, 255)
    elif confirmed:
        base_color  = (0, 220, 80)
        glow_color  = (60, 255, 120)
        label_color = (0, 220, 80)
    else:
        t = hold_pct / 100.0
        base_color  = (int(80*(1-t)), int(160*t + 80*(1-t)), int(255*(1-t)))
        glow_color  = tuple(min(255, c+40) for c in base_color)
        label_color = base_color

    # Glow (thick blurred rectangle via multiple rects)
    for pad, alpha_frac in [(6, 0.15), (4, 0.25), (2, 0.5)]:
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1-pad, y1-pad), (x2+pad, y2+pad), glow_color, 1)
        cv2.addWeighted(overlay, alpha_frac, frame, 1-alpha_frac, 0, frame)

    # Main box
    cv2.rectangle(frame, (x1, y1), (x2, y2), base_color, 2)

    # Corner accents
    cl = 20
    th = 3
    for cx, cy, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame, (cx, cy), (cx+dx*cl, cy), base_color, th)
        cv2.line(frame, (cx, cy), (cx, cy+dy*cl), base_color, th)

    # Hold progress arc on top of box
    if hold_pct > 0 and hold_pct < 100:
        bar_w = int((x2 - x1) * hold_pct / 100)
        cv2.rectangle(frame, (x1, y1-6), (x1+bar_w, y1-2), base_color, -1)

    # Label above box
    if letter:
        lbl = letter
        (tw, th2), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)
        lx = x1
        ly = max(y1 - 12, th2 + 4)
        cv2.rectangle(frame, (lx-4, ly-th2-4), (lx+tw+4, ly+4), (10,10,20), -1)
        cv2.putText(frame, lbl, (lx, ly),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, label_color, 2)


# ── Main panel UI ─────────────────────────────────────────────────────
def draw_panel(frame, letter, conf, hold_pct, sentence, history, show_history,
               session_count, fps):
    h, w = frame.shape[:2]
    PW   = 300
    px   = w - PW

    # Sidebar background
    overlay = frame.copy()
    cv2.rectangle(overlay, (px, 0), (w, h), (8, 9, 18), -1)
    cv2.addWeighted(overlay, 0.92, frame, 0.08, 0, frame)
    cv2.line(frame, (px, 0), (px, h), (35, 38, 60), 1)

    x  = px + 14
    y  = 22
    rw = PW - 28  # right edge x = x + rw

    # ── Header ──────────────────────────────────────────────────────
    cv2.putText(frame, "SIGN", (x, y),
                cv2.FONT_HERSHEY_DUPLEX, 0.75, (0, 220, 150), 1)
    cv2.putText(frame, "AI", (x + 102, y),
                cv2.FONT_HERSHEY_DUPLEX, 0.75, (80, 160, 255), 1)
    y += 13
    cv2.putText(frame, "REAL-TIME TRANSLATOR  v2.0", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.25, (50, 55, 90), 1)
    y += 8
    # FPS indicator top-right of panel
    cv2.putText(frame, f"{fps:.0f} fps", (px + PW - 55, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (45, 50, 80), 1)
    # Live dot
    cv2.circle(frame, (px + PW - 70, 12), 4, (0, 220, 100), -1)

    cv2.line(frame, (x, y), (px+PW-14, y), (30, 33, 55), 1)
    y += 14

    # ── Detected sign ────────────────────────────────────────────────
    cv2.putText(frame, "DETECTED", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.27, (55, 60, 100), 1)
    y += 6
    box_h = 90
    cv2.rectangle(frame, (x, y), (x+rw, y+box_h), (15, 16, 28), -1)
    cv2.rectangle(frame, (x, y), (x+rw, y+box_h), (30, 33, 55), 1)

    disp  = letter if letter else "—"
    s_col = (0, 220, 150) if letter and letter != "SOS" else (
            (0, 60, 255) if letter == "SOS" else (45, 48, 80))
    if letter == "SOS":
        # Pulsing red bg
        pulse = int(abs(np.sin(time.time() * 4)) * 80)
        cv2.rectangle(frame, (x, y), (x+rw, y+box_h), (0, 0, 60+pulse), -1)

    fs = 2.8 if len(disp) <= 3 else (1.2 if len(disp) <= 6 else 0.7)
    sz = cv2.getTextSize(disp, cv2.FONT_HERSHEY_DUPLEX, fs, 4)[0]
    lx = x + (rw - sz[0]) // 2
    ly = y + box_h - 10
    cv2.putText(frame, disp, (lx, ly),
                cv2.FONT_HERSHEY_DUPLEX, fs, s_col, 4)
    y += box_h + 6

    # ── Confidence bar ───────────────────────────────────────────────
    cv2.putText(frame, f"Confidence: {int(conf*100)}%", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, (55, 60, 100), 1)
    y += 7
    cv2.rectangle(frame, (x, y), (x+rw, y+5), (28, 30, 50), -1)
    bw = int(rw * conf)
    bw = max(0, min(bw, rw))
    if bw:
        colf = (0, 220, 150) if conf > 0.7 else (80, 200, 255) if conf > 0.55 else (60, 80, 200)
        cv2.rectangle(frame, (x, y), (x+bw, y+5), colf, -1)
    y += 16

    # ── Hold bar ─────────────────────────────────────────────────────
    cv2.putText(frame, f"Hold: {int(hold_pct)}%  (1.5s to confirm)", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.27, (55, 60, 100), 1)
    y += 7
    cv2.rectangle(frame, (x, y), (x+rw, y+5), (28, 30, 50), -1)
    hw   = int(rw * hold_pct / 100)
    hcol = (0, 220, 80) if hold_pct >= 100 else (80, 140, 255)
    if hw > 0:
        cv2.rectangle(frame, (x, y), (x+hw, y+5), hcol, -1)
    y += 22

    cv2.line(frame, (x, y), (x+rw, y), (30, 33, 55), 1)
    y += 12

    # ── Sentence box ─────────────────────────────────────────────────
    cv2.putText(frame, "SENTENCE", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.27, (55, 60, 100), 1)
    cv2.putText(frame, f"({len(sentence)} chars)", (x+75, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.24, (40, 44, 72), 1)
    y += 6
    s_box_h = 52
    cv2.rectangle(frame, (x, y), (x+rw, y+s_box_h), (14, 15, 26), -1)
    cv2.rectangle(frame, (x, y), (x+rw, y+s_box_h), (30, 33, 55), 1)
    # Word wrap (simple 20-char lines)
    display = sentence[-40:] if len(sentence) > 40 else sentence
    lines   = [display[i:i+19] for i in range(0, len(display), 19)] or [""]
    lines[-1] += "|"
    for li, line in enumerate(lines[-2:]):
        cv2.putText(frame, line, (x+6, y+18+li*22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 215, 240), 1)
    y += s_box_h + 8

    cv2.line(frame, (x, y), (x+rw, y), (30, 33, 55), 1)
    y += 12

    # ── History ──────────────────────────────────────────────────────
    cv2.putText(frame, "RECENT SIGNS", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.27, (55, 60, 100), 1)
    cv2.putText(frame, f"total: {session_count}", (x+100, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.24, (40, 44, 72), 1)
    y += 8

    shown = history[-5:] if show_history else history[-3:]
    for item in shown:
        color = (0, 60, 220) if item["letter"] == "SOS" else (0, 180, 100)
        cv2.rectangle(frame, (x, y), (x+rw, y+24), (16, 17, 28), -1)
        cv2.rectangle(frame, (x, y), (x, y+24), color, -1)  # left accent stripe
        cv2.putText(frame, item["letter"], (x+8, y+17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (210, 215, 240), 1)
        cv2.putText(frame, f"{item['conf']}%", (x+90, y+17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (80, 90, 130), 1)
        cv2.putText(frame, item["time"], (x+145, y+17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (55, 60, 95), 1)
        y += 28

    # ── Controls ─────────────────────────────────────────────────────
    y = h - 118
    cv2.line(frame, (x, y), (x+rw, y), (30, 33, 55), 1)
    y += 10
    cv2.putText(frame, "CONTROLS", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.27, (55, 60, 100), 1)
    y += 8
    controls = [
        ("SPACE",     "add space"),
        ("BACKSPACE", "delete last"),
        ("C",         "clear all"),
        ("S",         "speak sentence"),
        ("H",         "toggle history"),
        ("Q",         "quit"),
    ]
    for key_lbl, desc in controls:
        cv2.putText(frame, f"{key_lbl:<10}", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (80, 160, 255), 1)
        cv2.putText(frame, desc, (x+82, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (55, 60, 95), 1)
        y += 16


def main():
    sentence       = ""
    current_letter = None
    hold_start     = None
    last_added     = None
    last_added_ts  = 0
    history        = []
    session_count  = 0
    show_history   = True
    confirmed_flash = 0.0

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1024)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 576)

    if not cap.isOpened():
        print("ERROR: Cannot open camera!")
        return

    print("\n🎥 Camera started!.")
    print("Controls: SPACE | BACKSPACE | C=clear | S=speak | H=history | Q=quit\n")

    fps_counter = 0
    fps_time    = time.time()
    fps         = 0.0

    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # FPS
            fps_counter += 1
            if time.time() - fps_time >= 1.0:
                fps         = fps_counter / (time.time() - fps_time)
                fps_counter = 0
                fps_time    = time.time()

            frame  = cv2.flip(frame, 1)
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_img)

            detected = None
            conf_val = 0.0
            hold_pct = 0.0
            now      = time.time()
            confirmed = (now - confirmed_flash) < 0.4

            if result.hand_landmarks:
                lms = result.hand_landmarks[0]
                draw_hand_skeleton(frame, lms)

                arr   = normalize_landmarks(lms).reshape(1, -1)
                probs = clf.predict_proba(arr)[0]
                idx   = int(np.argmax(probs))
                detected = classes[idx]
                conf_val = float(probs[idx])

                if conf_val < MIN_CONF:
                    detected = None
                    conf_val = 0.0

                if detected:
                    if detected != current_letter:
                        current_letter = detected
                        hold_start     = now
                    else:
                        elapsed  = now - hold_start
                        hold_pct = min(100.0, (elapsed / HOLD_SECONDS) * 100)

                        if elapsed >= HOLD_SECONDS:
                            if detected != last_added or now - last_added_ts > 2.5:
                                sentence      += detected
                                last_added     = detected
                                last_added_ts  = now
                                confirmed_flash = now
                                session_count  += 1
                                t = time.strftime("%H:%M:%S")
                                history.append({
                                    "letter": detected,
                                    "conf":   int(conf_val * 100),
                                    "time":   t
                                })
                                print(f"  ✅ {detected} ({int(conf_val*100)}%) → {sentence}")
                                # Speak non-SOS signs
                                if detected != "SOS":
                                    speak(detected)
                            hold_start = now

                draw_hand_frame(frame, lms, detected, hold_pct, confirmed)

                # No-hand hint removed — hand is present
            else:
                current_letter = None
                hold_start     = None
                # Show "no hand" hint on camera area
                cv2.putText(frame, "No hand detected — show your sign",
                            (20, frame.shape[0] - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (50, 55, 90), 1)

            draw_panel(frame, detected, conf_val, hold_pct,
                       sentence, history, show_history, session_count, fps)

            cv2.imshow("SignLang AI  v2  |  Q = quit", frame)

            key = cv2.waitKey(1) & 0xFF
            if   key == ord('q'):
                break
            elif key == ord(' '):
                sentence += ' '
            elif key == 8:
                sentence = sentence[:-1]
            elif key == ord('c'):
                sentence = ''
                print("  [CLEAR]")
            elif key == ord('s'):
                print(f"  [SPEAK] '{sentence}'")
                speak(sentence)
            elif key == ord('h'):
                show_history = not show_history

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n✅ Done! Final sentence: {sentence}")

if __name__ == "__main__":
    main()
