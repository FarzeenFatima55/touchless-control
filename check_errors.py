import numpy as np, pandas as pd, joblib
from utils import extract_features

# Same split as train.py: har gesture ka aakhri 20% = test
df = pd.read_csv('data.csv', header=None)
X = df.iloc[:, :-1].values.astype(float)
y = df.iloc[:, -1].values
model = joblib.load('gesture_model.pkl')

for label in np.unique(y):
    idx = np.where(y == label)[0]
    cut = int(len(idx) * 0.8)
    test = idx[cut:]
    pred = model.predict(np.array([extract_features(x) for x in X[test]]))
    marks = ''.join('.' if p == label else 'X' for p in pred)
    wrong = marks.count('X')
    print(f"\n{label}: {wrong}/{len(test)} galat")
    # 60-60 characters ki lines mein dikhao
    for i in range(0, len(marks), 60):
        print("  " + marks[i:i+60])
print("\n'.' = sahi, 'X' = galat (recording ke order mein, shuru se aakhir tak)")
