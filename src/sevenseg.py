# -*- coding: utf-8 -*-
from __future__ import print_function

import cv2
import numpy as np

# 順序：A, B, C, D, E, F, G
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

# 此溫濕度計的線段較寬、呈梯形，左右直線比一般七段字更靠內。
# 取樣區刻意避開數字格邊緣，因此數字框可以互相稍微重疊，卻不會
# 讀到鄰近數字。
SEGMENT_RECTS = (
    (0.24, 0.05, 0.76, 0.17),  # A
    (0.57, 0.16, 0.79, 0.43),  # B
    (0.57, 0.57, 0.79, 0.84),  # C
    (0.24, 0.83, 0.76, 0.95),  # D
    (0.21, 0.57, 0.43, 0.84),  # E
    (0.21, 0.16, 0.43, 0.43),  # F
    (0.24, 0.44, 0.76, 0.56),  # G
)


def _binarize(gray, inverse=True):
    gray = cv2.resize(gray, (120, 200), interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(6, 6))
    gray = clahe.apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    method = cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        method,
        31,
        6,
    )
    # 不使用較強的 opening，避免把較淡或較細的 LCD 線段刪掉。
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        np.ones((3, 3), np.uint8),
        iterations=1,
    )
    return gray, binary


def _segment_scores(binary):
    height, width = binary.shape[:2]
    scores = []
    for x1, y1, x2, y2 in SEGMENT_RECTS:
        xa, ya = int(x1 * width), int(y1 * height)
        xb, yb = int(x2 * width), int(y2 * height)
        roi = binary[ya:yb, xa:xb]
        scores.append(float(np.mean(roi > 0)) if roi.size else 0.0)
    return scores


def _decode_scores(scores, activation_threshold):
    bits = tuple(1 if value >= activation_threshold else 0 for value in scores)
    best_digit = None
    best_hamming = 99
    best_distance = 1e9

    for digit, pattern in DIGIT_PATTERNS.items():
        hamming = sum(int(a != b) for a, b in zip(bits, pattern))
        distance = 0.0
        for value, expected in zip(scores, pattern):
            # 實際 LCD 中啟用線段通常約 0.25～0.60；未啟用線段接近 0。
            target = 0.38 if expected else 0.03
            distance += abs(value - target)
        distance /= 7.0
        if hamming < best_hamming or (
            hamming == best_hamming and distance < best_distance
        ):
            best_digit = digit
            best_hamming = hamming
            best_distance = distance

    margins = [abs(value - activation_threshold) for value in scores]
    margin_score = min(
        1.0,
        (sum(margins) / 7.0) / max(activation_threshold, 0.05),
    )
    confidence = max(
        0.0,
        1.0 - 0.26 * best_hamming - 0.85 * best_distance,
    )
    confidence = 0.70 * confidence + 0.30 * margin_score
    return best_digit, float(confidence), bits, int(best_hamming)


def decode_digit(
    image,
    activation_threshold=0.15,
    polarity="dark_on_light",
):
    if image is None or image.size == 0:
        return {"digit": None, "confidence": 0.0, "error": "empty crop"}

    gray = (
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.ndim == 3
        else image.copy()
    )

    polarity = str(polarity or "dark_on_light").lower()
    if polarity == "dark_on_light":
        inverse_options = (True,)
    elif polarity == "light_on_dark":
        inverse_options = (False,)
    else:
        inverse_options = (True, False)

    candidates = []
    for inverse in inverse_options:
        normalized, binary = _binarize(gray, inverse=inverse)
        scores = _segment_scores(binary)
        digit, confidence, bits, hamming = _decode_scores(
            scores,
            float(activation_threshold),
        )
        foreground_ratio = float(np.mean(binary > 0))
        candidates.append({
            "digit": digit,
            "confidence": confidence,
            "bits": bits,
            "scores": scores,
            "hamming": hamming,
            "inverse": inverse,
            "foreground_ratio": foreground_ratio,
            "gray": normalized,
            "binary": binary,
        })

    def candidate_key(item):
        # 正常七段數字的前景通常不會超過整格的一半。
        occupancy_penalty = max(
            0.0,
            item["foreground_ratio"] - 0.42,
        ) * 12.0
        return (
            item["hamming"] + occupancy_penalty,
            -item["confidence"],
        )

    candidates.sort(key=candidate_key)
    return candidates[0]
