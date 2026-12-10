import numpy as np

def normalize(landmarks):
    """21 landmarks -> 42 normalized features (wrist = origin, size-independent)."""
    pts = np.array([[lm.x, lm.y] for lm in landmarks])
    pts = pts - pts[0]
    scale = np.max(np.linalg.norm(pts, axis=1))
    if scale == 0:
        scale = 1
    return (pts / scale).flatten()
