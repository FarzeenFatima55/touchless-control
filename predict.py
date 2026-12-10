import cv2, joblib
from collections import deque, Counter
import mediapipe as mp
from utils import normalize

model = joblib.load('gesture_model.pkl')
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
cam = cv2.VideoCapture(0)
history = deque(maxlen=10)

with mp_hands.Hands(max_num_hands=1) as hands:
    while True:
        ok, img = cam.read()
        if not ok:
            continue
        img = cv2.flip(img, 1)
        res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        gesture = '-'
        if res.multi_hand_landmarks:
            hl = res.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(img, hl, mp_hands.HAND_CONNECTIONS)
            history.append(model.predict([normalize(hl.landmark)])[0])
            gesture = Counter(history).most_common(1)[0][0]
        cv2.putText(img, gesture, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        cv2.imshow('Predict', img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cam.release()
cv2.destroyAllWindows()
