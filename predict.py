import cv2, joblib
import numpy as np
from collections import deque, Counter
import mediapipe as mp
from utils import normalize, extract_features

THRESHOLD = 0.60   # isse kam confidence par "unknown" dikhao

model = joblib.load('gesture_model.pkl')
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
cam = cv2.VideoCapture(0)
history = deque(maxlen=5)

with mp_hands.Hands(max_num_hands=1) as hands:
    while True:
        ok, img = cam.read()
        if not ok:
            continue
        img = cv2.flip(img, 1)
        res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        text, color = 'no hand', (128, 128, 128)

        if res.multi_hand_landmarks:
            hl = res.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(img, hl, mp_hands.HAND_CONNECTIONS)
            probs = model.predict_proba([extract_features(normalize(hl.landmark))])[0]
            best = int(np.argmax(probs))
            label, conf = model.classes_[best], probs[best]
            history.append(label if conf >= THRESHOLD else 'unknown')
            stable = Counter(history).most_common(1)[0][0]
            text = f"{stable} ({conf*100:.0f}%)"
            color = (0, 255, 0) if stable != 'unknown' else (0, 0, 255)
        else:
            history.clear()

        cv2.putText(img, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
        cv2.imshow('Predict', img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cam.release()
cv2.destroyAllWindows()