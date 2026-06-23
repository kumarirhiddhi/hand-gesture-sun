import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time

model_path = "hand_landmarker.task"
latest_landmarks = []
latest_handedness = []
swipe_start_x = None
swipe_start_time = None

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

print("Hold right hand on RIGHT side of screen, then swipe LEFT quickly.")
print("Press Q to quit.\n")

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

    right_found = False
    for landmarks, handedness in zip(latest_landmarks, latest_handedness):
        label = handedness[0].category_name
        if label == 'Right':
            right_found = True
            wrist_x = landmarks[0].x
            now = time.time()

            if swipe_start_x is None:
                swipe_start_x = wrist_x
                swipe_start_time = now

            movement = swipe_start_x - wrist_x
            elapsed = now - swipe_start_time
            print(f"X: {wrist_x:.3f} | Start: {swipe_start_x:.3f} | Movement: {movement:.3f} | Time: {elapsed:.2f}s")

    if not right_found:
        swipe_start_x = None
        swipe_start_time = None

    cv2.imshow('Swipe Test 2', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
detector.close()
