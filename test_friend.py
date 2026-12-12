import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from utils import extract_features

if len(sys.argv) < 2:
    sys.exit("Use: python test_friend.py friend1.csv")

df = pd.read_csv(sys.argv[1], header=None)
X = df.iloc[:, :-1].values.astype(float)
y = df.iloc[:, -1].values

model = joblib.load('gesture_model.pkl')
F = np.array([extract_features(r) for r in X])
pred = model.predict(F)

print(f"Samples: {len(y)}")
print(f"Accuracy on unseen hand: {accuracy_score(y, pred) * 100:.1f}%\n")
print(classification_report(y, pred, zero_division=0))
print("Confusion matrix (rows = real, cols = predicted):")
print(list(model.classes_))
print(confusion_matrix(y, pred, labels=model.classes_))
