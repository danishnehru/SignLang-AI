"""
STEP 4 - SAFETY MONITOR  v2.0
Tested for: Python 3.12.4, mediapipe 0.10.13, opencv 4.13,
            scikit-learn 1.7.2, numpy 2.3.4, pyttsx3 2.90,
            geocoder 1.38.1

Install extras:
  pip install geocoder pyttsx3

Run: python 4_safety_monitor.py

Features:
  • Detects SOS + common signs (hello, thankyou, please, sorry, etc.)
  • Hand bounding-box frame with color feedback
  • SOS: 2-second hold → beep alarm + email with Google Maps link
  • Non-SOS signs: spoken aloud via TTS
  • Live confidence + hold timer on screen
  • Dark HUD with animated SOS alert overlay
  • Press Q to quit
"""

import cv2
import mediapipe as mp
import numpy as np
import pickle
import time
import os
import smtplib
import threading
import urllib.request
import pyttsx3
import geocoder
import winsound                         # Windows beep — see note below
from email.message import EmailMessage

# ─────────────────────────────────────────────────────────────────────
# NOTE for non-Windows: replace winsound.Beep() with one of:
#   macOS/Linux:  os.system("say 'SOS'")  or  use pygame mixer
# ─────────────────────────────────────────────────────────────────────

# ── CONFIG — fill these in ───────────────────────────────────────────
EMAIL_SENDER = "  @gmail.com  "
EMAIL_PASSWORD = "  "  # Use App Password if using Gmail with 2FA
EMAIL_RECEIVER = " @gmail.com "

TASK_FILE    = "hand_landmarker.task"
MODEL_PATH   = "model.pkl"
HOLD_SECONDS = 2.0      # seconds to hold SOS before alert triggers
MIN_CONF     = 0.55
SOS_COOLDOWN = 30.0     # seconds between repeated SOS alerts

# ── TTS ──────────────────────────────────────────────────────────────
tts = pyttsx3.init()
tts.setProperty('rate', 148)

def speak_async(text):
    """Fire-and-forget TTS so it doesn't block the video loop."""
    def _speak():
        try:
            tts.say(text.strip())
            tts.runAndWait()
        except Exception:
            pass
    threading.Thread(target=_speak, daemon=True).start()

# ── Buzz alarm ───────────────────────────────────────────────────────
def play_sos_alarm():
    """Plays a 3-burst beep alarm in a background thread."""
    def _beep():
        try:
            for _ in range(3):
                winsound.Beep(1200, 300)
                time.sleep(0.1)
                winsound.Beep(900, 200)
                time.sleep(0.1)
        except Exception:
            pass           # silently skip if winsound unavailable
    threading.Thread(target=_beep, daemon=True).start()

# ── Email alert ──────────────────────────────────────────────────────
def send_sos_email(location_url, lat, lng):
    def _send():

        msg = EmailMessage()
        msg['Subject'] = "🚨 SOS ALERT — EMERGENCY DETECTED"
        msg['From']    = EMAIL_SENDER
        msg['To']      = EMAIL_RECEIVER
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        body = (
            f"⚠️  EMERGENCY ALERT\n"
            f"{'─'*40}\n"
            f"Time      : {ts}\n"
            f"Latitude  : {lat:.5f}\n"
            f"Longitude : {lng:.5f}\n"
            f"Map Link  : {location_url}\n\n"
            f"This alert was triggered automatically by the safety monitor.\n"
            f"The person made the SOS hand gesture. "
            f"Please check on them immediately.\n"
        )
        msg.set_content(body)
        try:
            with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
                smtp.login(EMAIL_SENDER, EMAIL_PASSWORD)
                smtp.send_message(msg)
            print("  📧 SOS email sent successfully!")
        except Exception as e:
            print(f"  ⚠️  Email failed: {e}")
    threading.Thread(target=_send, daemon=True).start()

def get_live_location():
    """Returns (lat, lng, maps_url) or None if unavailable."""
    try:
        g = geocoder.ip('me')
        if g.latlng and len(g.latlng) == 2:
            lat, lng = g.latlng
            url = f"https://www.google.com/maps?q={lat},{lng}"
            return lat, lng, url
    except Exception:
        pass
    return None, None, None

# ── Load model ────────────────────────────────────────────────────────
if not os.path.exists(MODEL_PATH):
    print("ERROR: model.pkl not found! Run 2_train_model.py first.")
    exit()

with open(MODEL_PATH, "rb") as f:
    payload = pickle.load(f)
clf     = payload["model"]
classes = payload["classes"]
print(f"✅ Model loaded — classes: {classes}")

# ── Download hand model ──────────────────────────────────────────────
if not os.path.exists(TASK_FILE):
    print("Downloading hand model (~30MB)...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, TASK_FILE)

BaseOptions           = mp.tasks.BaseOptions
HandLandmarker        = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode

mp_options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=TASK_FILE),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.65,
    min_hand_presence_confidence=0.65,
    min_tracking_confidence=0.55,
)

# ── Landmark helpers ─────────────────────────────────────────────────
def normalize_landmarks(lms):
    arr = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
    arr -= arr[0]
    scale = np.max(np.abs(arr)) or 1.0
    arr /= scale
    return arr.flatten()

def get_hand_bbox(lms, w, h, padding=40):
    xs = [lm.x * w for lm in lms]
    ys = [lm.y * h for lm in lms]
    return (max(0, int(min(xs))-padding),
            max(0, int(min(ys))-padding),
            min(w, int(max(xs))+padding),
            min(h, int(max(ys))+padding))

def draw_hand_skeleton(frame, lms):
    hh, w = frame.shape[:2]
    pts   = [(int(lm.x*w), int(lm.y*hh)) for lm in lms]
    chains = [[0,1,2,3,4],[0,5,6,7,8],[0,9,10,11,12],
               [0,13,14,15,16],[0,17,18,19,20],[5,9,13,17]]
    for chain in chains:
        for i in range(len(chain)-1):
            cv2.line(frame, pts[chain[i]], pts[chain[i+1]], (0,200,140), 2)
    for pt in pts:
        cv2.circle(frame, pt, 5, (80,160,255), -1)
        cv2.circle(frame, pt, 2, (0,200,140), -1)

def draw_hand_frame(frame, lms, sign, hold_pct, is_sos):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = get_hand_bbox(lms, w, h)

    if is_sos:
        pulse = abs(np.sin(time.time() * 5))
        r     = int(200 + 55*pulse)
        base  = (0, 0, r)
        glow  = (0, 0, 255)
    else:
        t    = hold_pct / 100.0
        base = (int(80*(1-t)), int(160*t+80*(1-t)), int(255*(1-t)))
        glow = tuple(min(255, c+50) for c in base)

    # Glow layers
    for pad, a in [(8, 0.1), (5, 0.2), (3, 0.35)]:
        ov = frame.copy()
        cv2.rectangle(ov, (x1-pad,y1-pad), (x2+pad,y2+pad), glow, 1)
        cv2.addWeighted(ov, a, frame, 1-a, 0, frame)

    cv2.rectangle(frame, (x1,y1), (x2,y2), base, 2)

    # Corner accents
    cl, th = 22, 3
    for cx, cy, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame, (cx,cy), (cx+dx*cl,cy), base, th)
        cv2.line(frame, (cx,cy), (cx,cy+dy*cl), base, th)

    # Hold bar
    if hold_pct > 0:
        bw = int((x2-x1) * hold_pct / 100)
        cv2.rectangle(frame, (x1,y1-7), (x1+bw,y1-2), base, -1)

    # Sign label above box
    if sign:
        (tw, th2), _ = cv2.getTextSize(sign, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)
        lx = x1
        ly = max(y1-14, th2+4)
        cv2.rectangle(frame, (lx-4,ly-th2-4), (lx+tw+6,ly+4), (8,8,15), -1)
        cv2.putText(frame, sign, (lx, ly), cv2.FONT_HERSHEY_DUPLEX, 0.7, base, 2)


# ── SOS alert overlay ────────────────────────────────────────────────
def draw_sos_overlay(frame, elapsed, threshold):
    h, w = frame.shape[:2]
    pulse = abs(np.sin(time.time() * 6))

    # Top and bottom red bars
    bar_h = int(8 + 8*pulse)
    cv2.rectangle(frame, (0,0), (w, bar_h), (0, 0, int(180+75*pulse)), -1)
    cv2.rectangle(frame, (0,h-bar_h), (w,h), (0, 0, int(180+75*pulse)), -1)

    # Central SOS text
    alpha = 0.35 + 0.25*pulse
    ov = frame.copy()
    cv2.rectangle(ov, (w//2-160, h//2-55), (w//2+160, h//2+55), (0,0,30), -1)
    cv2.addWeighted(ov, alpha, frame, 1-alpha, 0, frame)
    cv2.putText(frame, "! SOS !", (w//2-140, h//2+20),
                cv2.FONT_HERSHEY_DUPLEX, 2.2,
                (0, int(80*pulse), int(220+35*pulse)), 4)

    # Hold progress bar
    pct  = min(1.0, elapsed / threshold)
    bw   = int(w * pct)
    cv2.rectangle(frame, (0, h//2+62), (w, h//2+70), (30,0,0), -1)
    cv2.rectangle(frame, (0, h//2+62), (bw, h//2+70), (0, 0, 220), -1)
    cv2.putText(frame, f"Alerting in {max(0, threshold-elapsed):.1f}s",
                (w//2-90, h//2+90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 60, 60), 1)


# ── HUD panel ────────────────────────────────────────────────────────
def draw_hud(frame, sign, conf, hold_pct, last_alert_ts, alert_count,
             recent, fps, location_str):
    h, w = frame.shape[:2]
    PW = 280
    px = w - PW

    ov = frame.copy()
    cv2.rectangle(ov, (px,0), (w,h), (6,7,14), -1)
    cv2.addWeighted(ov, 0.91, frame, 0.09, 0, frame)
    cv2.line(frame, (px,0), (px,h), (30,32,52), 1)

    x  = px + 12
    rw = PW - 24
    y  = 20

    # Title
    cv2.putText(frame, "SAFETY MONITOR", (x, y),
                cv2.FONT_HERSHEY_DUPLEX, 0.60, (0,200,120), 1)
    y += 12
    cv2.putText(frame, "SignLang AI  v2.0", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.26, (40,44,72), 1)
    cv2.putText(frame, f"{fps:.0f}fps", (px+PW-48, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, (40,44,72), 1)
    cv2.circle(frame, (px+PW-58, 13), 4, (0,200,100), -1)
    y += 10
    cv2.line(frame, (x,y), (x+rw,y), (28,30,50), 1)
    y += 12

    # Current detection
    cv2.putText(frame, "DETECTED", (x,y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.26, (50,55,90), 1)
    y += 6
    bh = 80
    cv2.rectangle(frame, (x,y), (x+rw,y+bh), (12,13,22), -1)
    cv2.rectangle(frame, (x,y), (x+rw,y+bh), (28,30,50), 1)
    disp = sign if sign else "—"
    if sign == "SOS":
        pulse = abs(np.sin(time.time()*5))
        sc = (0, int(30*pulse), int(200+55*pulse))
    elif sign:
        sc = (0, 200, 120)
    else:
        sc = (40,44,72)
    fs = 2.4 if len(disp) <= 3 else (1.0 if len(disp) <= 6 else 0.65)
    sz = cv2.getTextSize(disp, cv2.FONT_HERSHEY_DUPLEX, fs, 4)[0]
    cv2.putText(frame, disp, (x+(rw-sz[0])//2, y+bh-10),
                cv2.FONT_HERSHEY_DUPLEX, fs, sc, 4)
    y += bh + 6

    # Conf bar
    cv2.putText(frame, f"Confidence {int(conf*100)}%", (x,y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (50,55,90), 1)
    y += 7
    cv2.rectangle(frame, (x,y), (x+rw,y+5), (25,27,45), -1)
    bw = int(rw * conf)
    if bw:
        cc = (0,200,120) if conf>0.7 else (80,200,255) if conf>0.55 else (60,80,200)
        cv2.rectangle(frame, (x,y), (x+bw,y+5), cc, -1)
    y += 16

    # SOS hold bar
    cv2.putText(frame, f"SOS Hold {int(hold_pct)}%", (x,y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (50,55,90), 1)
    y += 7
    cv2.rectangle(frame, (x,y), (x+rw,y+5), (25,27,45), -1)
    hw = int(rw * hold_pct / 100)
    if hw:
        hc = (0,60,220) if sign=="SOS" else (60,80,140)
        cv2.rectangle(frame, (x,y), (x+hw,y+5), hc, -1)
    y += 20

    cv2.line(frame, (x,y), (x+rw,y), (28,30,50), 1)
    y += 12

    # Alert stats
    cv2.putText(frame, "ALERT STATUS", (x,y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.26, (50,55,90), 1)
    y += 8
    if last_alert_ts:
        age = time.time() - last_alert_ts
        ts_str = time.strftime("%H:%M:%S", time.localtime(last_alert_ts))
        cv2.putText(frame, f"Last alert: {ts_str}", (x,y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (0,150,80), 1)
        y += 14
        cv2.putText(frame, f"Alerts sent: {alert_count}", (x,y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (0,150,80), 1)
    else:
        cv2.putText(frame, "No alert sent yet", (x,y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (40,44,72), 1)
    y += 18

    # Location
    cv2.putText(frame, "LOCATION", (x,y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.26, (50,55,90), 1)
    y += 8
    loc_col = (0,180,100) if location_str != "Unavailable" else (60,60,100)
    cv2.putText(frame, location_str[:28], (x,y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, loc_col, 1)
    y += 18

    cv2.line(frame, (x,y), (x+rw,y), (28,30,50), 1)
    y += 10

    # Recent detections
    cv2.putText(frame, "RECENT", (x,y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.26, (50,55,90), 1)
    y += 8
    for item in recent[-5:]:
        is_s = item["sign"]=="SOS"
        color = (0,50,180) if is_s else (0,160,90)
        cv2.rectangle(frame, (x,y), (x+rw,y+22), (13,14,24), -1)
        cv2.rectangle(frame, (x,y), (x+3,y+22), color, -1)
        cv2.putText(frame, item["sign"], (x+8,y+16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200,210,230), 1)
        cv2.putText(frame, f"{item['conf']}%", (x+85,y+16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (70,80,120), 1)
        cv2.putText(frame, item["time"], (x+130,y+16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (50,56,88), 1)
        y += 26

    # Controls at bottom
    y = h - 55
    cv2.line(frame, (x,y), (x+rw,y), (28,30,50), 1)
    y += 10
    for k, d in [("Q", "quit"), ("R", "reset alert")]:
        cv2.putText(frame, k, (x,y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (80,160,255), 1)
        cv2.putText(frame, f" = {d}", (x+14,y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (50,55,88), 1)
        y += 16


# ── Main ─────────────────────────────────────────────────────────────
def main():
    sos_hold_start  = None
    alert_sent      = False
    last_alert_ts   = None
    alert_count     = 0
    last_spoken     = ""
    last_spoken_ts  = 0
    recent          = []
    location_str    = "Fetching..."

    # Pre-fetch location in background
    def _fetch_loc():
        nonlocal location_str
        lat, lng, _ = get_live_location()
        if lat:
            location_str = f"{lat:.4f}, {lng:.4f}"
        else:
            location_str = "Unavailable"
    threading.Thread(target=_fetch_loc, daemon=True).start()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1024)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 576)
    if not cap.isOpened():
        print("ERROR: Camera not found!")
        return

    fps_counter = 0
    fps_time    = time.time()
    fps         = 0.0

    print("\n🛡️  Safety Monitor Active!")
    print("   SOS: alarm + email alert")
    print("   Others: spoken aloud via TTS")
    print("   Press Q to quit, R to reset alert\n")

    with HandLandmarker.create_from_options(mp_options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            fps_counter += 1
            if time.time() - fps_time >= 1.0:
                fps         = fps_counter / (time.time() - fps_time)
                fps_counter = 0
                fps_time    = time.time()

            frame  = cv2.flip(frame, 1)
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_img)

            sign     = None
            conf_val = 0.0
            hold_pct = 0.0
            now      = time.time()

            if result.hand_landmarks:
                lms = result.hand_landmarks[0]
                draw_hand_skeleton(frame, lms)

                arr   = normalize_landmarks(lms).reshape(1,-1)
                probs = clf.predict_proba(arr)[0]
                idx   = int(np.argmax(probs))
                sign  = classes[idx]
                conf_val = float(probs[idx])

                if conf_val < MIN_CONF:
                    sign     = None
                    conf_val = 0.0

                is_sos = sign == "SOS"

                if sign:
                    draw_hand_frame(frame, lms, sign, hold_pct, is_sos)

                # ── SOS logic ────────────────────────────────────────
                if is_sos:
                    if sos_hold_start is None:
                        sos_hold_start = now

                    elapsed  = now - sos_hold_start
                    hold_pct = min(100.0, (elapsed / HOLD_SECONDS) * 100)
                    draw_sos_overlay(frame, elapsed, HOLD_SECONDS)

                    if elapsed >= HOLD_SECONDS:
                        cooldown_ok = (last_alert_ts is None or
                                       now - last_alert_ts > SOS_COOLDOWN)
                        if not alert_sent and cooldown_ok:
                            alert_sent  = True
                            last_alert_ts = now
                            alert_count += 1
                            print("\n🚨 SOS TRIGGERED!")

                            # Buzzer
                            play_sos_alarm()

                            # TTS
                            speak_async("Emergency detected! Sending location alert.")

                            # Location + Email
                            lat, lng, maps_url = get_live_location()
                            if lat:
                                print(f"   📍 Location: {lat:.5f}, {lng:.5f}")
                                print(f"   🗺️  {maps_url}")
                                send_sos_email(maps_url, lat, lng)
                            else:
                                print("   ⚠️  Could not get location (IP geolocation failed)")
                                send_sos_email("Location unavailable", 0, 0)

                            recent.append({
                                "sign": "SOS", "conf": int(conf_val*100),
                                "time": time.strftime("%H:%M:%S")
                            })
                else:
                    sos_hold_start = None
                    alert_sent     = False

                    # ── TTS for normal signs ──────────────────────────
                    if (sign and sign != last_spoken
                            and now - last_spoken_ts > 2.5):
                        speak_async(sign)
                        last_spoken    = sign
                        last_spoken_ts = now
                        recent.append({
                            "sign": sign, "conf": int(conf_val*100),
                            "time": time.strftime("%H:%M:%S")
                        })
                        print(f"  🗣️  {sign} ({int(conf_val*100)}%)")

            else:
                sos_hold_start = None
                alert_sent     = False
                sign           = None
                last_spoken    = ""
                cv2.putText(frame, "No hand detected",
                            (20, frame.shape[0]-30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40,44,70), 1)

            draw_hud(frame, sign, conf_val, hold_pct,
                     last_alert_ts, alert_count, recent, fps, location_str)

            cv2.imshow("SignLang AI — Safety Monitor  |  Q=quit", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                alert_sent = False
                print("  [RESET] Alert reset — SOS can trigger again.")

    cap.release()
    cv2.destroyAllWindows()
    print("\n✅ Safety Monitor closed.")

if __name__ == "__main__":
    main()
