import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time

model_path = "hand_landmarker.task"
latest_landmarks = []
latest_handedness = []
right_hand_x_history = []

def on_result(result, output_image, timestamp_ms):
    global latest_landmarks, latest_handedness
    latest_landmarks = result.hand_landmarks
    latest_handedness = result.handedness

base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.LIVE_STREAM,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    result_callback=on_result
)
detector = vision.HandLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)
timestamp = 0

print("Move your RIGHT hand slowly left across screen. Watch the numbers.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    detector.detect_async(mp_image, timestamp)
    timestamp += 1

    for landmarks, handedness in zip(latest_landmarks, latest_handedness):
        label = handedness[0].category_name
        if label == 'Right':
            wrist_x = landmarks[0].x
            right_hand_x_history.append(wrist_x)
            if len(right_hand_x_history) > 15:
                right_hand_x_history.pop(0)
            if len(right_hand_x_history) >= 2:
                movement = right_hand_x_history[0] - right_hand_x_history[-1]
                print(f"Right hand X: {wrist_x:.2f} | Movement: {movement:.3f} | History len: {len(right_hand_x_history)}")

    cv2.imshow('Swipe Test', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
detector.close()
