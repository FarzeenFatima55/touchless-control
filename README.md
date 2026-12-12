# Touchless Control

Control your computer with hand gestures, no mouse or keyboard needed. A webcam tracks one hand, a **custom-trained gesture classifier** recognizes what the hand is doing, and the gesture is turned into a system action (volume and brightness).

Built with Python, OpenCV, MediaPipe and scikit-learn.


## How to use it

Everything is done with **one hand**.

| Gesture | What it does |
|---|---|
| ✌️ **Peace** (hold for ~0.2 s) | Select **volume** mode |
| 👍 **Thumbs up** (hold for ~0.2 s) | Select **brightness** mode |
| 🤏 **Pinch**, then move your hand **up / down** | Change the value of the selected mode |
| ✊ **Fist** (hold for ~0.2 s) | **Lock**: nothing changes |
| ✋ **Open palm** | Idle |

The screen shows the current mode, the detected gesture with its confidence, and both level bars. Gestures below 60% confidence are ignored, and a gesture must be held briefly before it switches the mode, so accidental movements do not trigger anything.

---

## How it works

```
Webcam → MediaPipe (21 hand landmarks) → normalization → feature extraction
       → Random Forest classifier → gesture → mode logic → volume / brightness
```

1. **Landmarks:** MediaPipe finds 21 points on the hand in every frame.
2. **Normalization:** points are shifted so the wrist is the origin and scaled by hand size, so the distance to the camera does not matter.
3. **Features:** from the landmarks I compute hand-shape features: how far each finger is extended, the bend angle of each finger joint, the thumb position relative to the other fingers, and the spacing between fingertips.
4. **Classifier:** a Random Forest trained on my own recorded dataset predicts one of 5 gestures.
5. **Training tricks:** augmentation (rotation, scaling, noise, left/right mirroring), balanced classes, and a test split that keeps neighbouring video frames apart.
6. **Control logic:** `controller.py` handles mode switching and the pinch-and-slide value change (kept separate from the camera and OS code so it can be tested on its own).

---

## Results

The classifier was tested on a **different person's hand that was never used for training**.

| Feature set | Accuracy on unseen hand |
|---|---|
| Raw landmark coordinates + hand-shape features | 75.3% |
| **Hand-shape features only (final)** | **93.7%** |

Using only hand-shape features made the model work much better on a new hand, because raw coordinates depend on the shape of one specific person's hand.

Per-gesture results on the unseen hand (final model):

| Gesture | Precision | Recall |
|---|---|---|
| fist | 0.97 | 0.68 |
| open_palm | 1.00 | 1.00 |
| peace | 1.00 | 1.00 |
| pinch | 0.91 | 1.00 |
| thumbs_up | 0.86 | 0.99 |

**Dataset:** about 3,600 samples recorded by me (5 gestures, different distances, tilts and lighting). A second person's recording (847 samples) was used only for testing.

### Limitations

- `fist` is sometimes confused with `thumbs_up` and `pinch`, because the three hand shapes are similar.
- The model was trained on one person's hand, tested on one other person. More people would give a more reliable accuracy number.
- Only one hand is supported at a time.
- Volume and brightness control work on **Windows** only. Brightness control usually works on laptop screens but not on external monitors.

---

## Setup

Requirements: **Windows**, **Python 3.12** (MediaPipe does not support the newest Python versions) and a webcam.

```bash
git clone https://github.com/FarzeenFatima55/touchless-control.git
cd touchless-control

py -3.12 -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
python main.py
```

Press `q` in the camera window to quit.

> Do not upgrade `numpy` to 2.x: MediaPipe 0.10.21 needs `numpy<2`.

---

## Train your own classifier

```bash
python collect_data.py                # keys 1-5 choose a gesture, SPACE starts/stops recording, q quits
python train.py                       # trains, prints accuracy + confusion matrix, saves gesture_model.pkl
python predict.py                     # live test with confidence %
python check_errors.py                # shows where in the recording the mistakes happen
python collect_data.py friend1.csv    # record another person's hand into a separate file
python test_friend.py friend1.csv     # test the model on data it has never seen
python train.py data.csv friend1.csv  # (optional) train on several recordings together
```

Tips for good data: record each gesture at different distances, tilts and lighting, and keep the gesture shape clear (for example, thumb fully up for `thumbs_up`, thumb wrapped over the fingers for `fist`).

---

## Project structure

| File | Purpose |
|---|---|
| `main.py` | Main app: camera, classifier, system volume and brightness |
| `controller.py` | Mode switching and pinch-slide logic |
| `utils.py` | Landmark normalization and feature extraction |
| `collect_data.py` | Record gesture samples |
| `train.py` | Train and evaluate the classifier |
| `predict.py` | Live gesture prediction with confidence |
| `check_errors.py` | Show where misclassifications happen in the test split |
| `test_friend.py` | Test the model on another person's recording |
| `data.csv` | My recorded gesture dataset |
| `gesture_model.pkl` | Trained model |
| `requirements.txt` | Python dependencies |

---

## Future work

- Train on more people to improve accuracy on new hands
- More gestures and actions (mute, play/pause, slide control)
- An "idle" class for hands that are not making any gesture
- Two-hand gestures

---

## Acknowledgements

- [MediaPipe](https://developers.google.com/mediapipe), [OpenCV](https://opencv.org/) and [scikit-learn](https://scikit-learn.org/)

## Author

Farzeen Fatima
