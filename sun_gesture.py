import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import math
import time

model_path = "hand_landmarker.task"

sun_radius = 80
sun_brightness = 180
latest_landmarks = []
latest_handedness = []
mode = "sun"

swipe_start_x = None
swipe_start_time = None
last_switch_time = 0
SWIPE_COOLDOWN = 1.5
SWIPE_THRESHOLD = 0.25  # movement needed to trigger
SWIPE_MAX_TIME = 1.5    # must complete within this time

def get_distance(p1, p2):
    return np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

def get_sun_color(brightness):
    if brightness < 100:
        r, g, b = 255, int(np.interp(brightness, [50, 100], [80, 160])), 0
    elif brightness < 200:
        r, g, b = 255, int(np.interp(brightness, [100, 200], [160, 220])), int(np.interp(brightness, [100, 200], [0, 80]))
    else:
        r, g, b = 255, int(np.interp(brightness, [200, 255], [220, 255])), int(np.interp(brightness, [200, 255], [80, 255]))
    return (b, g, r)

def draw_sun(canvas, cx, cy, radius, brightness):
    color = get_sun_color(brightness)
    for i in range(8, 0, -1):
        glow_r = radius + i * 15
        overlay = canvas.copy()
        glow_color = tuple(int(c * 0.5) for c in color)
        cv2.circle(overlay, (cx, cy), glow_r, glow_color, -1)
        cv2.addWeighted(overlay, 0.06, canvas, 0.94, 0, canvas)
    num_rays = 16
    for i in range(num_rays):
        angle = (2 * math.pi / num_rays) * i
        ray_len = radius * 1.6 if i % 2 == 0 else radius * 1.2
        ray_width = 3 if i % 2 == 0 else 2
        x1 = int(cx + math.cos(angle) * (radius + 5))
        y1 = int(cy + math.sin(angle) * (radius + 5))
        x2 = int(cx + math.cos(angle) * ray_len)
        y2 = int(cy + math.sin(angle) * ray_len)
        cv2.line(canvas, (x1, y1), (x2, y2), color, ray_width, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), radius, color, -1, cv2.LINE_AA)
    inner = tuple(min(255, int(c * 1.3)) for c in color)
    cv2.circle(canvas, (cx, cy), radius // 3, inner, -1, cv2.LINE_AA)

def draw_moon(canvas, cx, cy, radius, brightness):
    phase = np.interp(brightness, [50, 255], [0.05, 1.0])
    base_val = int(np.interp(brightness, [50, 255], [140, 230]))
    moon_color = (base_val, base_val + 10, base_val + 20)
    for i in range(6, 0, -1):
        glow_r = radius + i * 10
        overlay = canvas.copy()
        cv2.circle(overlay, (cx, cy), glow_r, (40, 40, 60), -1)
        cv2.addWeighted(overlay, 0.05, canvas, 0.95, 0, canvas)
    cv2.circle(canvas, (cx, cy), radius, moon_color, -1, cv2.LINE_AA)
    craters = [(0.3, -0.25, 0.12), (-0.2, 0.3, 0.09),
               (0.1, 0.4, 0.07), (-0.35, -0.1, 0.08), (0.4, 0.15, 0.06)]
    for (dx, dy, dr) in craters:
        ccx = int(cx + dx * radius)
        ccy = int(cy + dy * radius)
        cr = int(dr * radius)
        crater_color = tuple(max(0, c - 30) for c in moon_color)
        cv2.circle(canvas, (ccx, ccy), cr, crater_color, -1, cv2.LINE_AA)
        rim_color = tuple(min(255, c + 20) for c in moon_color)
        cv2.circle(canvas, (ccx, ccy), cr, rim_color, 1, cv2.LINE_AA)
    if phase < 1.0:
        cover_offset = int(radius * 2 * (1.0 - phase))
        cover_cx = cx + cover_offset - radius // 2
        cover_radius = int(radius * np.interp(phase, [0.05, 0.5], [1.3, 0.95]))
        cv2.circle(canvas, (cover_cx, cy), cover_radius, (0, 0, 0), -1, cv2.LINE_AA)
    highlight_color = tuple(min(255, c + 40) for c in moon_color)
    cv2.ellipse(canvas, (cx - radius // 6, cy), (radius // 8, radius // 2),
                0, 200, 340, highlight_color, -1, cv2.LINE_AA)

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

print("Starting... Swipe right hand from RIGHT to LEFT to switch. Press Q to quit.")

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
    now = time.time()

    for landmarks, handedness in zip(latest_landmarks, latest_handedness):
        label = handedness[0].category_name

        thumb = landmarks[4]
        index = landmarks[8]
        dist = get_distance(thumb, index)

        if label == 'Right':
            right_found = True
            sun_radius = int(np.interp(dist, [0.03, 0.35], [30, 180]))
            wrist_x = landmarks[0].x

            # Lock start position when hand first appears
            if swipe_start_x is None:
                swipe_start_x = wrist_x
                swipe_start_time = now

            elapsed = now - swipe_start_time
            movement = swipe_start_x - wrist_x

            # Reset if too much time passed without completing swipe
            if elapsed > SWIPE_MAX_TIME:
                swipe_start_x = wrist_x
                swipe_start_time = now

            # Trigger switch
            if (movement > SWIPE_THRESHOLD and
                    (now - last_switch_time) > SWIPE_COOLDOWN):
                mode = "moon" if mode == "sun" else "sun"
                last_switch_time = now
                swipe_start_x = wrist_x
                swipe_start_time = now
                print(f">>> Switched to {mode.upper()}")

        elif label == 'Left':
            sun_brightness = int(np.interp(dist, [0.03, 0.35], [50, 255]))

        for lm in landmarks:
            lx, ly = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (lx, ly), 4, (0, 255, 0), -1)

    if not right_found:
        swipe_start_x = None
        swipe_start_time = None

    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    if mode == "sun":
        draw_sun(canvas, w // 2, h // 2, sun_radius, sun_brightness)
    else:
        draw_moon(canvas, w // 2, h // 2, sun_radius, sun_brightness)

    combined = cv2.addWeighted(frame, 0.6, canvas, 0.9, 0)

    if mode == "sun":
        if sun_brightness < 100:
            temp_label = "Deep Orange"
        elif sun_brightness < 200:
            temp_label = "Golden Yellow"
        else:
            temp_label = "White Hot"
        hud_color = (0, 200, 255)
        mode_label = "SUN"
    else:
        phase_val = np.interp(sun_brightness, [50, 255], [0.05, 1.0])
        if phase_val < 0.3:
            temp_label = "Crescent"
        elif phase_val < 0.7:
            temp_label = "Half Moon"
        else:
            temp_label = "Full Moon"
        hud_color = (200, 200, 255)
        mode_label = "MOON"

    # Swipe progress bar
    if swipe_start_x is not None:
        for landmarks, handedness in zip(latest_landmarks, latest_handedness):
            if handedness[0].category_name == 'Right':
                current_movement = swipe_start_x - landmarks[0].x
                progress = int(np.interp(current_movement, [0, SWIPE_THRESHOLD], [0, 250]))
                progress = max(0, min(250, progress))
                cv2.rectangle(combined, (10, h - 30), (260, h - 15), (60, 60, 60), -1)
                cv2.rectangle(combined, (10, h - 30), (10 + progress, h - 15), hud_color, -1)
                cv2.putText(combined, 'Swipe progress', (10, h - 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, hud_color, 1)

    cv2.putText(combined, f'Mode: {mode_label}  |  Swipe right hand LEFT to switch', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, hud_color, 2)
    cv2.putText(combined, f'Size (Right Hand): {sun_radius}', (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(combined, f'Brightness (Left Hand): {sun_brightness}  [{temp_label}]', (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow('Hand Gesture Sun & Moon', combined)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
detector.close()
