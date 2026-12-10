import numpy as np

def normalize(landmarks):
    """21 landmarks -> 42 normalized features (wrist = origin, size-independent)."""
    pts = np.array([[lm.x, lm.y] for lm in landmarks])
    pts = pts - pts[0]
    scale = np.max(np.linalg.norm(pts, axis=1))
    if scale == 0:
        scale = 1
    return (pts / scale).flatten()


def _cos_angle(a, b, c):
    """cos of angle at point b between a-b and c-b."""
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float(np.dot(v1, v2) / n) if n > 1e-9 else 0.0


def extract_features(vec42):
    """42 normalized values -> raw 42 + hand-crafted features (finger open/closed etc)."""
    p = np.asarray(vec42, dtype=float).reshape(21, 2)
    palm = np.linalg.norm(p[9] - p[0]) or 1.0     # wrist -> middle MCP
    feats = []

    # 4 fingers (index, middle, ring, pinky): MCP, PIP, DIP, TIP indices
    for mcp, pip, dip, tip in [(5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]:
        feats.append(np.linalg.norm(p[tip] - p[0]) / palm)          # tip distance from wrist
        feats.append(np.linalg.norm(p[tip] - p[mcp]) / palm)        # tip distance from knuckle
        feats.append(_cos_angle(p[mcp], p[pip], p[tip]))            # bend at PIP joint
        feats.append(_cos_angle(p[pip], p[dip], p[tip]))            # bend at DIP joint

    # Thumb
    feats.append(np.linalg.norm(p[4] - p[0]) / palm)                # thumb tip from wrist
    feats.append(_cos_angle(p[2], p[3], p[4]))                      # thumb bend
    feats.append(np.linalg.norm(p[4] - p[5]) / palm)                # thumb tip to index knuckle
    feats.append(np.linalg.norm(p[4] - p[8]) / palm)                # thumb tip to index tip (pinch)
    feats.append(np.linalg.norm(p[4] - p[17]) / palm)               # thumb tip to pinky knuckle
    feats.append(np.linalg.norm(p[4] - p[12]) / palm)               # thumb tip to middle tip
    d = p[4] - p[2]
    feats.extend(d / (np.linalg.norm(d) or 1.0))                    # thumb direction (x, y)
    feats.append((p[5][1] - p[4][1]) / palm)                        # thumb tip above index knuckle?

    # Spread between neighbouring fingertips
    for a, b in [(8, 12), (12, 16), (16, 20)]:
        feats.append(np.linalg.norm(p[a] - p[b]) / palm)

    return np.concatenate([p.flatten(), np.array(feats)])