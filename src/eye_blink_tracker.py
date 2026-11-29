import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np

# ---------------- CONFIG ----------------
EAR_THRESHOLD = 0.21   # Lower = eye more closed; tune with on-screen EAR value
CONSEC_FRAMES = 2      # Consecutive frames below threshold to count as a blink
CAM_INDEX     = 0      # Webcam index (0 = default built-in/USB camera)
# ----------------------------------------

# MediaPipe FaceMesh landmark indices: [outer, top1, top2, inner, bottom2, bottom1]
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]


def eye_aspect_ratio(landmarks, idx, w, h):
    p = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in idx])
    vert = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    horiz = np.linalg.norm(p[0] - p[3])
    return vert / (2.0 * horiz) if horiz else 0.0


def main():
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {CAM_INDEX}")

    closed_frames = 0
    blinks = 0
    times = deque(maxlen=30)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        res = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        ear = None
        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            ear = (
                eye_aspect_ratio(lm, LEFT_EYE, w, h)
                + eye_aspect_ratio(lm, RIGHT_EYE, w, h)
            ) / 2.0

            for idx in (LEFT_EYE, RIGHT_EYE):
                pts = np.array([(int(lm[i].x * w), int(lm[i].y * h)) for i in idx])
                cv2.polylines(frame, [pts], True, (0, 255, 0), 1)

            if ear < EAR_THRESHOLD:
                closed_frames += 1
            else:
                if closed_frames >= CONSEC_FRAMES:
                    blinks += 1
                closed_frames = 0
        else:
            closed_frames = 0

        times.append(time.time())
        fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0

        cv2.putText(
            frame,
            f"Blinks: {blinks}",
            (12, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            f"EAR: {ear:.3f}" if ear is not None else "No face",
            (12, 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            f"FPS: {fps:.0f}",
            (12, 94),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            2,
        )

        cv2.imshow("Eye Blink & EAR Tracker (q to quit)", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
