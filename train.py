import sys
import numpy as np
import pandas as pd
import joblib
from utils import extract_features
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

FILES = sys.argv[1:] if len(sys.argv) > 1 else ['data.csv']
rng = np.random.default_rng(42)

df = pd.concat([pd.read_csv(f, header=None) for f in FILES], ignore_index=True)
X = df.iloc[:, :-1].values.astype(float)
y = df.iloc[:, -1].values

print("Samples per class (original):")
print(pd.Series(y).value_counts().to_string(), "\n")

# --- Honest split: har gesture ka pehla 80% train, aakhri 20% test ---
train_idx, test_idx = [], []
for label in np.unique(y):
    idx = np.where(y == label)[0]
    cut = int(len(idx) * 0.8)
    train_idx += list(idx[:cut])
    test_idx += list(idx[cut:])
Xtr, ytr = X[train_idx], y[train_idx]
Xte, yte = X[test_idx], y[test_idx]

# --- Balance: har class se barabar training samples ---
# Bari classes se random samples (poore data mein se spread out) liye jate hain.
n_min = min(np.sum(ytr == c) for c in np.unique(ytr))
bal_idx = []
for c in np.unique(ytr):
    idx = np.where(ytr == c)[0]
    if len(idx) > n_min:
        idx = np.sort(rng.choice(idx, n_min, replace=False))
    bal_idx += list(idx)
Xtr, ytr = Xtr[bal_idx], ytr[bal_idx]
print(f"Balanced: {n_min} training samples per class\n")


# --- Augmentation (sirf training data par) ---
def augment(x):
    pts = x.reshape(21, 2)
    a = np.deg2rad(rng.uniform(-20, 20))          # rotation
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = pts @ R.T
    if rng.random() < 0.5:                        # left/right mirror
        pts[:, 0] = -pts[:, 0]
    pts = pts * rng.uniform(0.9, 1.1, size=2)     # thora stretch
    pts = pts + rng.normal(0, 0.01, pts.shape)    # noise
    return pts.flatten()

COPIES = 5
Xaug, yaug = [Xtr], [ytr]
for _ in range(COPIES):
    Xaug.append(np.array([augment(r) for r in Xtr]))
    yaug.append(ytr)
Xtr_aug, ytr_aug = np.vstack(Xaug), np.concatenate(yaug)

model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1,
                               class_weight='balanced')
Ftr = np.array([extract_features(r) for r in Xtr_aug])
Fte = np.array([extract_features(r) for r in Xte])
print(f"Features per sample: {Ftr.shape[1]}")
model.fit(Ftr, ytr_aug)
pred = model.predict(Fte)

print(f"Train samples (augmented): {len(Xtr_aug)} | Test samples: {len(Xte)}")
print(classification_report(yte, pred))
print(confusion_matrix(yte, pred, labels=model.classes_))
print("Classes:", list(model.classes_))
joblib.dump(model, 'gesture_model.pkl')
print("Model saved: gesture_model.pkl")