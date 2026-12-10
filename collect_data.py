import cv2, csv
import sys
import mediapipe as mp
from utils import normalize

# Number key dabao -> gesture select. SPACE -> recording on/off. q -> quit
GESTURES = {'1': 'fist', '2': 'open_palm', '3': 'peace', '4': 'thumbs_up', '5': 'pinch'}
FILE = sys.argv[1] if len(sys.argv) > 1 else 'data.csv'

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
cam = cv2.VideoCapture(0)
label, recording = None, False
counts = {g: 0 for g in GESTURES.values()}

with open(FILE, 'a', newline='') as f, mp_hands.Hands(max_num_hands=1) as hands:
    writer = csv.writer(f)
    while True:
        ok, img = cam.read()
        if not ok:
            continue
        img = cv2.flip(img, 1)
        res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        if res.multi_hand_landmarks:
            hl = res.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(img, hl, mp_hands.HAND_CONNECTIONS)
            if recording and label:
                writer.writerow(list(normalize(hl.landmark)) + [label])
                counts[label] += 1

        cv2.putText(img, f"Label: {label} | REC: {recording}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(img, str(counts), (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.imshow('Collect Data', img)

        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        elif k == ord(' '):
            recording = not recording
        elif k != 255 and chr(k) in GESTURES:
            label, recording = GESTURES[chr(k)], False

cam.release()
cv2.destroyAllWindows()
