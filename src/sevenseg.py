# -*- coding: utf-8 -*-
from __future__ import print_function

import cv2
import numpy as np

# A, B, C, D, E, F, G
DIGIT_PATTERNS = {
    "blank": (0, 0, 0, 0, 0, 0, 0),
    0: (1, 1, 1, 1, 1, 1, 0),
    1: (0, 1, 1, 0, 0, 0, 0),
    2: (1, 1, 0, 1, 1, 0, 1),
    3: (1, 1, 1, 1, 0, 0, 1),
    4: (0, 1, 1, 0, 0, 1, 1),
    5: (1, 0, 1, 1, 0, 1, 1),
    6: (1, 0, 1, 1, 1, 1, 1),
    7: (1, 1, 1, 0, 0, 0, 0),
    8: (1, 1, 1, 1, 1, 1, 1),
    9: (1, 1, 1, 1, 0, 1, 1),
}

# Narrow inner sampling zones. They deliberately avoid the crop borders and
# segment intersections, where LCD ghosting and perspective errors are worst.
SEGMENT_RECTS = (
    (0.25, 0.06, 0.75, 0.145),  # A
    (0.70, 0.20, 0.84, 0.405),  # B
    (0.70, 0.595, 0.84, 0.80),  # C
    (0.25, 0.855, 0.75, 0.94),  # D
    (0.16, 0.595, 0.30, 0.80),  # E
    (0.16, 0.20, 0.30, 0.405),  # F
    (0.25, 0.455, 0.75, 0.545), # G
)


def _gray_scores(gray):
    gray = cv2.resize(gray, (120, 200), interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # Percentile normalization is much less sensitive to the pale inactive
    # LCD segments than adaptive thresholding.
    low = float(np.percentile(gray, 4))
    high = float(np.percentile(gray, 94))
    if high - low < 8.0:
        high = low + 8.0
    darkness = (high - gray.astype(np.float32)) / (high - low)
    darkness = np.clip(darkness, 0.0, 1.0)

    h, w = darkness.shape[:2]
    scores = []
    for x1, y1, x2, y2 in SEGMENT_RECTS:
        xa, ya = int(round(x1 * w)), int(round(y1 * h))
        xb, yb = int(round(x2 * w)), int(round(y2 * h))
        roi = darkness[ya:yb, xa:xb]
        if roi.size == 0:
            scores.append(0.0)
        else:
            # Median of the darker half reduces influence from reflections.
            values = np.sort(roi.reshape(-1))
            start = int(len(values) * 0.50)
            scores.append(float(np.mean(values[start:])))
    return gray, scores


def _pattern_cost(scores, pattern):
    values = np.asarray(scores, dtype=np.float32)
    active = values[np.asarray(pattern, dtype=bool)]
    inactive = values[~np.asarray(pattern, dtype=bool)]

    if len(active) == 0:
        active_mean = 0.0
    else:
        active_mean = float(np.mean(active))
    inactive_mean = float(np.mean(inactive)) if len(inactive) else 0.0

    # Active segments must be darker than inactive ones. For 8 there are no
    # inactive segments, so use absolute darkness instead.
    if len(inactive) and active_mean <= inactive_mean:
        return 10.0 + (inactive_mean - active_mean), active_mean, inactive_mean

    active_var = float(np.mean((active - active_mean) ** 2)) if len(active) else 1.0
    inactive_var = (
        float(np.mean((inactive - inactive_mean) ** 2)) if len(inactive) else 0.0
    )

    if len(inactive):
        separation = max(0.001, active_mean - inactive_mean)
        cost = active_var + inactive_var + 0.06 / separation
    else:
        # Digit 8 should have all seven segments consistently dark.
        cost = active_var + max(0.0, 0.52 - active_mean) * 1.6 + 0.10

    return float(cost), active_mean, inactive_mean


def decode_digit(image, activation_threshold=0.15, polarity="dark_on_light"):
    del activation_threshold, polarity  # retained for API compatibility
    if image is None or image.size == 0:
        return {"digit": None, "confidence": 0.0, "error": "empty crop"}

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    normalized, scores = _gray_scores(gray)

    candidates = []
    for digit, pattern in DIGIT_PATTERNS.items():
        cost, active_mean, inactive_mean = _pattern_cost(scores, pattern)
        candidates.append((cost, digit, pattern, active_mean, inactive_mean))
    candidates.sort(key=lambda item: item[0])

    best = candidates[0]
    second = candidates[1]
    best_cost, digit, pattern, active_mean, inactive_mean = best
    gap = max(0.0, second[0] - best_cost)
    separation = max(0.0, active_mean - inactive_mean)

    # Confidence combines model separation and distance from the runner-up.
    confidence = 0.30 + 0.48 * min(1.0, gap / 0.45) + 0.22 * min(1.0, separation / 0.35)
    confidence = float(max(0.0, min(1.0, confidence)))
    bits = tuple(1 if v >= (inactive_mean + active_mean) / 2.0 else 0 for v in scores)

    return {
        "digit": digit,
        "confidence": confidence,
        "bits": bits,
        "scores": [float(v) for v in scores],
        "hamming": sum(int(a != b) for a, b in zip(bits, pattern)),
        "model_cost": float(best_cost),
        "runner_up": second[1],
        "runner_up_cost": float(second[0]),
        "active_mean": float(active_mean),
        "inactive_mean": float(inactive_mean),
        "gray": normalized,
        "binary": None,
    }
