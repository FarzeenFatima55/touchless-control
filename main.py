import cv2
import mediapipe as mp
import math
import time
import threading
import numpy as np
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
import screen_brightness_control as sbc

# solution APIs
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_hands = mp.solutions.hands

# ---------------- Volume setup ----------------
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
volume = cast(interface, POINTER(IAudioEndpointVolume))
volRange = volume.GetVolumeRange()
minVol, maxVol = volRange[0], volRange[1]

# ---------------- Brightness setup ----------------
# Brightness set karna slow hota hai (WMI call), is liye alag thread mein
# karte hain taake camera feed hang na ho.
target_brightness = None      # latest requested brightness (0-100)
last_set_brightness = None
brightness_lock = threading.Lock()
running = True

def brightness_worker():
    global last_set_brightness
    while running:
        with brightness_lock:
            target = target_brightness
        if target is not None and (last_set_brightness is None or abs(target - last_set_brightness) >= 2):
            try:
                sbc.set_brightness(int(target))
                last_set_brightness = target
            except Exception as e:
                print("Brightness error:", e)
        time.sleep(0.1)

threading.Thread(target=brightness_worker, daemon=True).start()

# Smoothing (jitter kam karne ke liye)
SMOOTH = 0.3
volPer, briPer = 0.0, 50.0

# Webcam Setup
wCam, hCam = 640, 480
cam = cv2.VideoCapture(0)
cam.set(3, wCam)
cam.set(4, hCam)

# UI Constants
BAR_WIDTH = 40
BAR_HEIGHT = 300
BAR_Y = 100
VOL_BAR_X = 50
BRI_BAR_X = wCam - 90
VOL_COLOR = (0, 255, 0)       # Green
BRI_COLOR = (0, 200, 255)     # Orange/Yellow
TEXT_COLOR = (255, 255, 255)
HAND_COLOR = (0, 255, 255)
LINE_COLOR = (0, 255, 0)
LINE_COLOR_CLOSE = (0, 0, 255)
OVERLAY_COLOR = (0, 0, 0)
OVERLAY_ALPHA = 0.3

# Pinch distance range (pixels)
MIN_DIST, MAX_DIST = 50, 220


def draw_rounded_rect(img, x, y, w, h, color, radius=20):
    """Draw a rounded rectangle"""
    radius = max(0, min(radius, w // 2, h // 2))
    cv2.rectangle(img, (x + radius, y), (x + w - radius, y + h), color, -1)
    cv2.rectangle(img, (x, y + radius), (x + w, y + h - radius), color, -1)
    cv2.circle(img, (x + radius, y + radius), radius, color, -1)
    cv2.circle(img, (x + w - radius, y + radius), radius, color, -1)
    cv2.circle(img, (x + radius, y + h - radius), radius, color, -1)
    cv2.circle(img, (x + w - radius, y + h - radius), radius, color, -1)


def create_gradient_bar(img, x, y, w, h, start_color, end_color):
    """Gradient background for the bar"""
    for i in range(h):
        alpha = i / h
        color = tuple(int(start_color[j] * (1 - alpha) + end_color[j] * alpha) for j in range(3))
        cv2.line(img, (x, y + i), (x + w, y + i), color, 1)


def draw_bar(img, x, per, color, label):
    """Draw a vertical level bar with percentage and label"""
    create_gradient_bar(img, x, BAR_Y, BAR_WIDTH, BAR_HEIGHT, (30, 30, 30), (50, 50, 50))
    fill_h = int(np.interp(per, [0, 100], [0, BAR_HEIGHT]))
    if fill_h > 0:
        draw_rounded_rect(img, x, BAR_Y + BAR_HEIGHT - fill_h, BAR_WIDTH, fill_h, color)

    text = f'{int(per)}%'
    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
    text_x, text_y = x - 10, BAR_Y + BAR_HEIGHT + 40
    cv2.rectangle(img, (text_x - 5, text_y - text_size[1] - 5),
                  (text_x + text_size[0] + 5, text_y + 5), (0, 0, 0), -1)
    cv2.putText(img, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 1, TEXT_COLOR, 2)

    cv2.putText(img, label, (x - 15, BAR_Y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def draw_pinch(img, p1, p2, length):
    """Glow on fingertips + line between them"""
    x1, y1 = p1
    x2, y2 = p2
    for radius in range(15, 0, -3):
        alpha = radius / 15
        c = tuple(int(HAND_COLOR[i] * alpha) for i in range(3))
        cv2.circle(img, (x1, y1), radius, c, -1)
        cv2.circle(img, (x2, y2), radius, c, -1)
    line_color = LINE_COLOR_CLOSE if length < MIN_DIST else LINE_COLOR
    for i in range(3):
        cv2.line(img, (x1, y1), (x2, y2), line_color, 3 - i)


# Mediapipe Hand Landmark Model
with mp_hands.Hands(
        model_complexity=0,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as hands:

    while cam.isOpened():
        success, image = cam.read()
        if not success:
            continue

        # Mirror image: is se handedness sahi aati hai (Left = aap ka left hand)
        image = cv2.flip(image, 1)

        display_image = image.copy()
        overlay = display_image.copy()
        cv2.rectangle(overlay, (0, 0), (wCam, hCam), OVERLAY_COLOR, -1)
        cv2.addWeighted(overlay, OVERLAY_ALPHA, display_image, 1 - OVERLAY_ALPHA, 0, display_image)

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)

        if results.multi_hand_landmarks and results.multi_handedness:
            h, w, _ = image.shape
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks,
                                                  results.multi_handedness):
                label = handedness.classification[0].label  # 'Left' or 'Right'

                mp_drawing.draw_landmarks(
                    display_image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )

                thumb = hand_landmarks.landmark[4]
                index = hand_landmarks.landmark[8]
                p1 = (int(thumb.x * w), int(thumb.y * h))
                p2 = (int(index.x * w), int(index.y * h))
                length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                level = float(np.interp(length, [MIN_DIST, MAX_DIST], [0, 100]))

                draw_pinch(display_image, p1, p2, length)

                if label == 'Left':
                    # LEFT hand -> VOLUME
                    volPer += (level - volPer) * SMOOTH
                    vol = np.interp(volPer, [0, 100], [minVol, maxVol])
                    volume.SetMasterVolumeLevel(vol, None)
                else:
                    # RIGHT hand -> BRIGHTNESS
                    briPer += (level - briPer) * SMOOTH
                    with brightness_lock:
                        target_brightness = int(briPer)

        # Bars hamesha dikhao
        draw_bar(display_image, VOL_BAR_X, volPer, VOL_COLOR, "VOLUME")
        draw_bar(display_image, BRI_BAR_X, briPer, BRI_COLOR, "BRIGHT")

        # Instructions
        instructions = [
            ("Left hand pinch: Volume", (10, 30)),
            ("Right hand pinch: Brightness", (10, 60)),
            ("Press 'q' to quit", (wCam - 170, 30)),
        ]
        for text, pos in instructions:
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(display_image,
                          (pos[0] - 5, pos[1] - text_size[1] - 5),
                          (pos[0] + text_size[0] + 5, pos[1] + 5),
                          (0, 0, 0), -1)
            cv2.putText(display_image, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 2)

        cv2.imshow('Gesture Volume & Brightness Control', display_image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

running = False
cam.release()
cv2.destroyAllWindows()