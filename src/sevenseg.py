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

# 以標準化後的寬、高比例表示七個線段的取樣區域。
SEGMENT_RECTS = (
    (0.22, 0.05, 0.78, 0.16),  # A
    (0.76, 0.14, 0.92, 0.43),  # B
    (0.76, 0.57, 0.92, 0.86),  # C
    (0.22, 0.84, 0.78, 0.95),  # D
    (0.08, 0.57, 0.24, 0.86),  # E
    (0.08, 0.14, 0.24, 0.43),  # F
    (0.22, 0.45, 0.78, 0.55),  # G
)


def _binarize(gray, inverse=True):
    gray = cv2.resize(gray, (120, 200), interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6))
    gray = clahe.apply(gray)
    method = cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, method, 31, 7)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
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
        # 連續距離：啟用線段希望高，未啟用希望低。
        distance = 0.0
        for value, expected in zip(scores, pattern):
            target = 0.55 if expected else 0.03
            distance += abs(value - target)
        distance /= 7.0
        if hamming < best_hamming or (hamming == best_hamming and distance < best_distance):
            best_digit = digit
            best_hamming = hamming
            best_distance = distance

    margins = [abs(value - activation_threshold) for value in scores]
    margin_score = min(1.0, (sum(margins) / 7.0) / max(activation_threshold, 0.05))
    confidence = max(0.0, 1.0 - 0.28 * best_hamming - 0.75 * best_distance)
    confidence = 0.65 * confidence + 0.35 * margin_score
    return best_digit, float(confidence), bits, int(best_hamming)


def decode_digit(image, activation_threshold=0.20):
    if image is None or image.size == 0:
        return {"digit": None, "confidence": 0.0, "error": "empty crop"}
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()

    candidates = []
    for inverse in (True, False):
        normalized, binary = _binarize(gray, inverse=inverse)
        scores = _segment_scores(binary)
        digit, confidence, bits, hamming = _decode_scores(scores, float(activation_threshold))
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

    # 七段線段通常只占數字格的一小部分。錯誤極性的二值圖往往會把
    # 整個背景當作前景，導致「8」被誤選為 blank。對前景比例大於
    # 50% 的候選加入懲罰，再綜合 Hamming 距離與信心排序。
    def candidate_key(item):
        occupancy_penalty = max(0.0, item["foreground_ratio"] - 0.50) * 10.0
        return (item["hamming"] + occupancy_penalty, -item["confidence"])

    candidates.sort(key=candidate_key)
    return candidates[0]
