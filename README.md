# Computer Vision Workshop Projects (Python + VS Code)

![Status](https://img.shields.io/badge/Status-Completed%20Workshop%20Builds-brightgreen)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Stack](https://img.shields.io/badge/Stack-OpenCV%20%7C%20MediaPipe%20%7C%20NumPy-5C3EE8)
![Workspace](https://img.shields.io/badge/IDE-VS%20Code-007ACC?logo=visualstudiocode&logoColor=white)

> A standalone suite of real-time, webcam-based Python computer vision scripts built solo in VS Code using OpenCV, MediaPipe, NumPy, and PyAutoGUI for eye-blink tracking, ASL gesture recognition, and virtual mouse control.

## Included Projects

| Project | Script | Core Vision / Control Mechanism | Controls |
| :--- | :--- | :--- | :--- |
| **Eye-Blink & EAR Tracker** | `src/eye_blink_tracker.py` | MediaPipe FaceMesh 6-point eye landmarks + Eye Aspect Ratio (EAR) with consecutive-frame debouncing | `q` to quit |
| **ASL Gesture Detector** | `src/ASL.py` | MediaPipe Hands 21-landmark finger-state & Euclidean distance rules for static ASL letters and numbers | `--cam <id>`, `q` to quit |
| **AI Virtual Mouse** | `src/virtual_mouse.py` | Index-fingertip screen coordinate mapping with exponential smoothing + thumb-index pinch click (`300 ms` debounce) | `q` to quit |

## Project Descriptions & Output Captures

### 1. Eye-Blink & EAR Tracker (`src/eye_blink_tracker.py`)
Detects facial landmarks in real time, computes the average Eye Aspect Ratio (EAR) across both eyes from vertical and horizontal landmark distances, and counts blinks only when `EAR < 0.21` persists for at least `2` consecutive frames—overlaying live blink count, EAR score, and rolling FPS on the mirrored webcam stream.

![Eye-Blink & EAR Tracker Capture](1.png)

### 2. ASL Gesture Detector (`src/ASL.py`)
Tracks single-hand landmarks via MediaPipe Hands, evaluates extension states for all five digits (`T`, `I`, `M`, `R`, `P`), and classifies static ASL signs and numbers (`A`, `Fist / S`, `B`, `F (or OK)`, `D / 1`, `L`, `U`, `V / 2`, `W / 3`, `I`, `Y`, and `C`) with live on-screen telemetry.

![ASL Gesture Detector Capture](2.png)

### 3. AI Virtual Mouse (`src/virtual_mouse.py`)
Maps index-fingertip coordinates (`landmark 8`) inside a padded active camera region (`FRAME_REDUCTION = 100`) to full screen resolution with smoothing (`SMOOTHING = 5`) when the index finger is raised and the middle finger is lowered, and triggers a left click (`pyautogui.click()`) with a `300 ms` debounce when the thumb and index tips (`landmarks 4` and `8`) pinch within `35 px`.

![AI Virtual Mouse Capture](3.png)

## Setup & Usage

1. Clone the repository and open the folder in **VS Code**:

       git clone https://github.com/Sri-Vaishnavi-G/Computer-Vision-Workshop-Projects.git
       cd Computer-Vision-Workshop-Projects

2. Install the required packages:

       pip install opencv-python mediapipe numpy pyautogui

3. Run any script from the repository root:

       python src/eye_blink_tracker.py
       python src/ASL.py
       python src/virtual_mouse.py

## Notes & Limitations
- **Lighting & Hand Orientation:** MediaPipe landmark accuracy depends on even lighting and clear camera framing; finger and ASL rules assume a mirrored front-facing hand orientation.
- **Screen Control Safety:** `src/virtual_mouse.py` disables `pyautogui.FAILSAFE` for uninterrupted cursor motion—keep a quick way to focus the OpenCV window and press `q` during testing.

## Repository Structure

    Computer-Vision-Workshop-Projects/
    ├── src/
    │   ├── ASL.py                 # MediaPipe Hands static ASL & number classifier
    │   ├── eye_blink_tracker.py   # MediaPipe FaceMesh EAR blink counter
    │   └── virtual_mouse.py       # Hand-tracked cursor control & pinch click via PyAutoGUI
    ├── 1.png                      # Eye-Blink & EAR Tracker capture
    ├── 2.png                      # ASL Gesture Detector capture
    ├── 3.png                      # AI Virtual Mouse capture
    └── README.md                  # Project overview, captures, and setup instructions

## Author
- **Gottumukkala Sri Vaishnavi** ([@Sri-Vaishnavi-G](https://github.com/Sri-Vaishnavi-G)) — Solo developer
