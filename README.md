# SignLang AI

Real-time hand-sign recognition with a built-in **SOS safety alert**, running in your browser.

A webcam reads your hand, a **MediaPipe + Random Forest** pipeline recognises the sign, and the app builds a sentence and speaks it aloud. If you hold the **SOS** sign for 2 seconds, it sounds an alarm and emails your emergency contact a **Google Maps link** to your location.

Recognition runs entirely on your computer. Only the SOS email needs internet.

<p align="center">
  <img src="Screenshot 2026-05-14 093358.png" width="700" alt="Project Screenshot">
</p>

---

## Features

- **Live camera view** with a hand skeleton and a bounding frame that fills as you hold a sign
- **Sentence builder** that adds each confirmed sign and speaks it (offline text-to-speech)
- **SOS safety monitor**
  - hold the SOS sign for 2 seconds to trigger it
  - buzzer alarm
  - email with a Google Maps link, sent in the background so the camera never freezes
  - 30-second cooldown so one hold sends one alert
- **Precise location**: uses the browser's GPS when you allow it, and falls back to IP location (city level)
- **Test buttons** to check your email setup and alarm without faking an emergency
- **Hold-to-confirm** (1.5 s normal, 2 s SOS) and a confidence threshold to avoid false triggers
- **Position and scale independent**: landmarks are centred on the wrist and scaled by hand size
- Your own gestures: you record the signs, so you choose the vocabulary

---

## How it works

```
Webcam frame
  -> MediaPipe HandLandmarker      21 landmarks x (x, y, z) = 63 numbers
  -> Normalise                     centre on wrist, scale by hand size
  -> Random Forest (300 trees)     sign + confidence
  -> Confidence >= 0.55 and hold timer
  -> Normal sign: add to sentence + speak
     SOS sign:    alarm + location + email
```

MediaPipe already does the computer-vision work, so the classifier only has to separate 63 numbers per sample. Tree ensembles handle that well on a small dataset, train in seconds and need no GPU.

---

## Project structure

```
.
├── 1_collect_data.py        record training samples from the webcam
├── 2_train_model.py         train the Random Forest, save model.pkl
├── 3_realtime.py            standalone OpenCV translator (no browser)
├── 4_safety_monitor.py      standalone OpenCV translator with SOS alert
├── requirements.txt
├── LICENSE
└── README.md
```

Created on your machine and **not** committed: `dataset/`, `model.pkl`, `hand_landmarker.task`.

---

## Setup

Python 3.10 to 3.12 is recommended (developed on 3.12). A webcam is required.

```bash
git clone https://github.com/danishnehru/SignLang-AI.git

python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
```

The MediaPipe hand model (about 30 MB) downloads automatically on first run.

---

## Usage

### 1. Record your signs

```bash
python 1_collect_data.py
```

For each sign, hold the gesture in front of the camera. Recording starts after 2 seconds (or press `SPACE`) with a 3-second countdown, and saves 100 samples per sign into `dataset/`. Press `Q` to quit. Edit the `LETTERS` list at the top of the file to change the signs. Include a sign named exactly `SOS`.

Make every gesture clearly different from the others, and vary your hand position and distance a little while recording.

### 2. Train

```bash
python 2_train_model.py
```

Prints the accuracy, a per-sign report and a confusion matrix, then saves `model.pkl`.

### 3. Run the web app

```bash
cd webapp
python app.py
```

Open <http://localhost:5000> and allow camera and location access when the browser asks.

| Control | Action |
|---|---|
| `S` | speak the sentence |
| `Space` | add a space |
| `Backspace` | delete the last word |
| `C` | clear |

### Optional: standalone windows (no browser)

```bash
python 3_realtime.py          # translator
python 4_safety_monitor.py    # translator + SOS alert
```

---

## Email alerts

Settings are read from **environment variables**, so no password ever goes into the code.

1. Turn on 2-Step Verification for your Google account.
2. Create an App Password at <https://myaccount.google.com/apppasswords>.
3. Set the variables in the same terminal, then start the app.

Windows (PowerShell):

```powershell
$env:SIGNLANG_EMAIL_SENDER   = "you@gmail.com"
$env:SIGNLANG_EMAIL_PASSWORD = "your 16 character app password"
$env:SIGNLANG_EMAIL_RECEIVER = "contact@gmail.com"
```

macOS / Linux:

```bash
export SIGNLANG_EMAIL_SENDER="you@gmail.com"
export SIGNLANG_EMAIL_PASSWORD="your 16 character app password"
export SIGNLANG_EMAIL_RECEIVER="contact@gmail.com"
python app.py
```

Use **Send test email** in the Safety panel to confirm it works before you rely on it.

> Never commit your App Password. If it was ever pushed to GitHub, delete it in your Google account and create a new one.

---

## Settings

| Setting | File | Default | Meaning |
|---|---|---|---|
| `HOLD_SEC` | `webapp/app.py` | 1.5 | hold time to confirm a sign |
| `SOS_HOLD_SEC` | `webapp/app.py` | 2.0 | hold time to trigger SOS |
| `MIN_CONF` | `webapp/app.py` | 0.55 | minimum confidence to accept a prediction |
| `SOS_COOLDOWN` | `webapp/app.py` | 30 | seconds between SOS alerts |
| `NORMALIZE` | `webapp/app.py` | `True` | must match how the model was trained |
| `CAMERA_INDEX` | `webapp/app.py` | 0 | try 1 if the camera does not open |
| `SAMPLES_PER_CLASS` | `1_collect_data.py` | 100 | samples recorded per sign |
| `n_estimators` | `2_train_model.py` | 300 | number of trees |

The web server listens on `127.0.0.1` (your computer only) by default. Do not expose it to a network: it streams your camera and can trigger alerts. Change it with `SIGNLANG_HOST` and `SIGNLANG_PORT` only if you understand that.

---

## Limitations

- **Not a replacement for emergency services.** This is a prototype. Do not rely on it as the only way to call for help.
- **Location accuracy.** Browser GPS is far better than IP lookup, but indoors or on a desktop it can still be off by tens or hundreds of metres. If GPS is blocked, the app uses IP location, which is usually only city level. The email states which source was used.
- **Email needs internet** and a working Gmail App Password.
- **Static poses only.** Each prediction uses one frame, so signs that depend on movement are not supported.
- **One hand** is tracked at a time.
- **Lighting.** Hand detection gets worse in dark or strongly backlit scenes.
- **Accuracy depends on your data.** The signs are the ones you record. Collect samples from different people, distances and angles, and read the accuracy printed by `2_train_model.py`. A high score on your own recordings does not guarantee the same result for other people.
- **Alarm sound.** On Windows the server plays beeps. On macOS and Linux the browser plays a siren, and only after you click once on the page.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Recognition is poor after updating | An old `dataset/` recorded with raw landmarks does not match the normalised format. Delete `dataset/` and `model.pkl`, then re-run steps 1 and 2. If you must keep an old raw model, set `NORMALIZE = False` in `webapp/app.py`. |
| "No model.pkl" in the page | Run `python 2_train_model.py` from the project folder first. |
| Camera does not open | Close other apps using it, or set `CAMERA_INDEX = 1`. |
| "Email not set up" | Set the three `SIGNLANG_EMAIL_*` variables in the same terminal and restart. |
| "Gmail rejected the login" | Use a 16-character App Password, not your normal password. |
| No alarm sound in the browser | Click anywhere on the page once, then use **Test alarm**. |
| Location shows IP | Allow location access in the browser. It only works on `localhost` or HTTPS. |

---

## Security note

`model.pkl` is a Python pickle file. Only load model files that you trained yourself, because opening a pickle from an untrusted source can run code.

---

## Future work

- Full alphabet and other sign languages (for example Indian Sign Language)
- Moving signs using a sequence model (LSTM) over landmark frames
- Two-hand signs
- SMS or WhatsApp alerts
- Mobile app

---

## Author

Your Name · https://github.com/danishnehru
