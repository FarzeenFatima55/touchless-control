"""Touchless Control - one hand, gesture classifier decides the mode.

peace      -> VOLUME mode
thumbs_up  -> BRIGHTNESS mode
pinch      -> grab: move hand UP / DOWN to change the value of the current mode
fist       -> LOCK (nothing changes)
open_palm  -> idle
"""
import os
import time
import threading
from collections import deque, Counter
from ctypes import cast, POINTER

import cv2
import joblib
import numpy as np
import mediapipe as mp
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
import screen_brightness_control as sbc

from utils import normalize, extract_features
from controller import ModeController

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, 'gesture_model.pkl')
CONF_THRESHOLD = 0.60     # below this the frame counts as "unknown"
SMOOTH_FRAMES = 5


class SystemControls:
    """Volume (pycaw) and brightness (screen_brightness_control)."""

    def __init__(self):
        speakers = AudioUtilities.GetSpeakers()
        iface = speakers.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        self._vol = cast(iface, POINTER(IAudioEndpointVolume))
        self._last_vol = None
        self._bri_target = None
        self._bri_last = None
        self._lock = threading.Lock()
        self._running = True
        threading.Thread(target=self._brightness_worker, daemon=True).start()

    def get_volume(self):
        return float(self._vol.GetMasterVolumeLevelScalar()) * 100

    def set_volume(self, percent):
        percent = int(round(percent))
        if percent != self._last_vol:
            self._vol.SetMasterVolumeLevelScalar(percent / 100, None)
            self._last_vol = percent

    def get_brightness(self):
        try:
            return float(sbc.get_brightness()[0])
        except Exception:
            return 50.0

    def set_brightness(self, percent):
        with self._lock:
            self._bri_target = int(round(percent))

    # setting brightness is slow, so it runs in its own thread
    def _brightness_worker(self):
        while self._running:
            with self._lock:
                target = self._bri_target
            if target is not None and (self._bri_last is None or abs(target - self._bri_last) >= 2):
                try:
                    sbc.set_brightness(target)
                    self._bri_last = target
                except Exception as e:
                    print('Brightness error:', e)
            time.sleep(0.1)

    def close(self):
        self._running = False


def put_text(img, text, org, scale=0.6, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_level(img, x, y, w, label, value, active):
    """Horizontal level bar."""
    h = 16
    color = (0, 200, 255) if active else (150, 150, 150)
    cv2.rectangle(img, (x, y), (x + w, y + h), (40, 40, 40), -1)
    cv2.rectangle(img, (x, y), (x + int(w * value / 100), y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), color, 2 if active else 1)
    put_text(img, f'{label} {int(value)}%', (x, y - 6), 0.55, color)


def draw_ui(img, ctrl, gesture, conf, hand_present):
    h, w = img.shape[:2]
    mode_text = 'LOCKED' if ctrl.mode is None else ctrl.mode.upper()
    mode_color = (0, 0, 255) if ctrl.mode is None else (0, 255, 0)
    put_text(img, f'MODE: {mode_text}', (12, 28), 0.8, mode_color, 2)

    if not hand_present:
        put_text(img, 'no hand', (12, 56), 0.6, (180, 180, 180))
    else:
        g = gesture if gesture else 'unknown'
        put_text(img, f'{g}  ({conf * 100:.0f}%)', (12, 56), 0.6)
        if ctrl.progress > 0 and ctrl.progress < 1:      # hold-to-switch progress
            cv2.rectangle(img, (12, 64), (12 + int(120 * ctrl.progress), 70), (0, 255, 255), -1)

    bar_w = w - 24
    draw_level(img, 12, h - 70, bar_w, 'VOLUME', ctrl.values['volume'], ctrl.mode == 'volume')
    draw_level(img, 12, h - 30, bar_w, 'BRIGHTNESS', ctrl.values['brightness'], ctrl.mode == 'brightness')
    put_text(img, 'peace=volume  thumbs_up=brightness  pinch+move up/down=change  fist=lock  q=quit',
             (12, h - 90), 0.4, (200, 200, 200))


def main():
    model = joblib.load(MODEL_PATH)
    system = SystemControls()
    ctrl = ModeController(volume=system.get_volume(), brightness=system.get_brightness())

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    history = deque(maxlen=SMOOTH_FRAMES)

    cam = cv2.VideoCapture(0)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    with mp_hands.Hands(max_num_hands=1, model_complexity=0,
                        min_detection_confidence=0.6, min_tracking_confidence=0.5) as hands:
        while cam.isOpened():
            ok, frame = cam.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            gesture, conf, y, hand_present = None, 0.0, None, False
            if result.multi_hand_landmarks:
                hand_present = True
                lm = result.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

                feats = extract_features(normalize(lm.landmark))
                probs = model.predict_proba([feats])[0]
                best = int(np.argmax(probs))
                conf = float(probs[best])
                history.append(model.classes_[best] if conf >= CONF_THRESHOLD else 'unknown')
                stable = Counter(history).most_common(1)[0][0]
                gesture = None if stable == 'unknown' else stable
                y = (lm.landmark[4].y + lm.landmark[8].y) / 2     # thumb/index midpoint height
            else:
                history.clear()

            changed = ctrl.update(gesture, y)
            if changed:
                if ctrl.mode == 'volume':
                    system.set_volume(ctrl.values['volume'])
                elif ctrl.mode == 'brightness':
                    system.set_brightness(ctrl.values['brightness'])

            draw_ui(frame, ctrl, gesture, conf, hand_present)
            cv2.imshow('Touchless Control', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    system.close()
    cam.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
