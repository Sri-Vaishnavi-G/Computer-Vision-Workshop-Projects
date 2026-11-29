import time
import cv2
import mediapipe as mp
import numpy as np
import pyautogui

# Disable PyAutoGUI fail-safe pause for smooth movement
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0.0

# Screen and smoothing configuration
CAM_W, CAM_H = 640, 480
SCREEN_W, SCREEN_H = pyautogui.size()
FRAME_REDUCTION = 100  # Frame padding for easier edge-to-edge reaching
SMOOTHING = 5          # Higher = smoother, lower = faster response

prev_x, prev_y = 0, 0
curr_x, curr_y = 0, 0
last_click_time = 0

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cap.set(3, CAM_W)
cap.set(4, CAM_H)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Flip horizontally for natural mirroring
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    # Draw active bounding box zone
    cv2.rectangle(
        frame,
        (FRAME_REDUCTION, FRAME_REDUCTION),
        (CAM_W - FRAME_REDUCTION, CAM_H - FRAME_REDUCTION),
        (255, 0, 255),
        2
    )

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            lm = hand_landmarks.landmark

            # Index fingertip (8) and Thumb tip (4) coordinates
            x1, y1 = int(lm[8].x * CAM_W), int(lm[8].y * CAM_H)
            x2, y2 = int(lm[4].x * CAM_W), int(lm[4].y * CAM_H)

            # Check if index finger is up
            index_up = lm[8].y < lm[6].y
            middle_up = lm[12].y < lm[10].y

            # 1. Moving Mode: Only Index Finger is Up
            if index_up and not middle_up:
                # Map coordinates from camera space to screen space
                mapped_x = np.interp(x1, (FRAME_REDUCTION, CAM_W - FRAME_REDUCTION), (0, SCREEN_W))
                mapped_y = np.interp(y1, (FRAME_REDUCTION, CAM_H - FRAME_REDUCTION), (0, SCREEN_H))

                # Smooth values
                curr_x = prev_x + (mapped_x - prev_x) / SMOOTHING
                curr_y = prev_y + (mapped_y - prev_y) / SMOOTHING

                pyautogui.moveTo(curr_x, curr_y)
                prev_x, prev_y = curr_x, curr_y

                cv2.circle(frame, (x1, y1), 12, (255, 0, 255), cv2.FILLED)

            # 2. Clicking Mode: Index and Thumb Pinch
            distance = np.hypot(x2 - x1, y2 - y1)
            if distance < 35:
                now = time.time()
                if now - last_click_time > 0.3:  # 300ms debounce
                    pyautogui.click()
                    last_click_time = now
                    cv2.circle(frame, (x1, y1), 15, (0, 255, 0), cv2.FILLED)

    cv2.imshow("AI Virtual Mouse (Press 'q' to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
