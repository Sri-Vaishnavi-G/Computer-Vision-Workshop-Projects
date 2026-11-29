import argparse
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np


def count_fingers_and_state(landmarks):
    """
    Analyzes finger extension states relative to knuckle (PIP) joints.
    Returns:
      fingers_up: [thumb, index, middle, ring, pinky] as booleans
      landmarks array: list of normalized (x, y, z)
    """
    # Landmark indices for tips and PIP (lower knuckle) joints
    tips = [4, 8, 12, 16, 20]
    pips = [2, 6, 10, 14, 18]

    fingers_up = []

    # Thumb: Horizontal comparison (assumes right hand facing camera / mirrored view)
    # Checks if tip is extended outward compared to IP joint (3)
    is_thumb_open = landmarks[4].x < landmarks[3].x
    fingers_up.append(is_thumb_open)

    # 4 Fingers: Vertical comparison (y decreases toward the top of the frame)
    for tip, pip in zip(tips[1:], pips[1:]):
        fingers_up.append(landmarks[tip].y < landmarks[pip].y)

    return fingers_up


def classify_asl_gesture(lm, fingers):
    """
    Classifies static ASL alphabets & numbers using landmark geometries.
    """
    thumb, index, middle, ring, pinky = fingers

    # Distances between key points for pinch/fist detection
    index_thumb_dist = np.hypot(lm[8].x - lm[4].x, lm[8].y - lm[4].y)
    middle_thumb_dist = np.hypot(lm[12].x - lm[4].x, lm[12].y - lm[4].y)

    # 1. Closed Fist / Thumb tucked -> 'A' or 'S'
    if not any(fingers[1:]):
        if lm[4].y < lm[6].y and lm[4].x < lm[6].x:
            return "A"
        return "Fist / S"

    # 2. All 4 fingers up, thumb across palm -> 'B'
    if not thumb and all(fingers[1:]):
        return "B"

    # 3. 'OK' Sign or ASL letter 'F' (Thumb & index touching, 3 fingers up)
    if index_thumb_dist < 0.05 and middle and ring and pinky:
        return "F (or OK)"

    # 4. Pointing Index -> '1' / 'D'
    if index and not any([middle, ring, pinky]):
        if not thumb:
            return "D / 1"
        return "L"  # Index + Thumb up

    # 5. Peace sign / 'V' / '2' vs 'U' (together)
    if index and middle and not ring and not pinky:
        dist_index_middle = np.hypot(lm[8].x - lm[12].x, lm[8].y - lm[12].y)
        if dist_index_middle < 0.04:
            return "U"
        return "V / 2"

    # 6. 'W' / '3' (Index, Middle, Ring up)
    if index and middle and ring and not pinky:
        return "W / 3"

    # 7. '4' (All except thumb)
    if not thumb and all(fingers[1:]):
        return "4"

    # 8. Open Palm / '5'
    if all(fingers):
        return "Open Palm / 5"

    # 9. Pinky up only -> 'I'
    if pinky and not any([thumb, index, middle, ring]):
        return "I"

    # 10. 'Y' (Hang Loose / Thumb and Pinky up)
    if thumb and pinky and not any([index, middle, ring]):
        return "Y"

    # 11. 'C' (Curved hand shape)
    if index_thumb_dist > 0.08 and not any(fingers[1:]):
        return "C"

    return "Analyzing..."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0, help="Webcam index")
    args = ap.parse_args()

    # MediaPipe Hands
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.cam}")

    times = deque(maxlen=30)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)  # Mirror display
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)

        gesture_text = "No Hand Detected"
        fingers_display = "---"

        if res.multi_hand_landmarks:
            for hand_landmarks in res.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )

                lm = hand_landmarks.landmark
                fingers = count_fingers_and_state(lm)
                gesture_text = classify_asl_gesture(lm, fingers)

                fingers_display = f"T:{int(fingers[0])} I:{int(fingers[1])} M:{int(fingers[2])} R:{int(fingers[3])} P:{int(fingers[4])}"

        # FPS calculation
        times.append(time.time())
        fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0

        # UI Overlay
        cv2.rectangle(frame, (10, 10), (360, 140), (0, 0, 0), -1)
        cv2.putText(
            frame,
            f"Sign: {gesture_text}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"Fingers: {fingers_display}",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
        )
        cv2.putText(
            frame,
            f"FPS: {fps:.0f}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (180, 180, 180),
            1,
        )

        cv2.imshow("ASL Sign Language Detector (Press 'q' to quit)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
