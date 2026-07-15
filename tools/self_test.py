#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import print_function

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import sys
import cv2
import numpy as np

from src.sevenseg import DIGIT_PATTERNS, SEGMENT_RECTS, decode_digit
from src.reader import classify_lower_display


def render_digit(pattern):
    image = np.full((200, 120, 3), 230, dtype=np.uint8)
    height, width = image.shape[:2]
    for enabled, rect in zip(pattern, SEGMENT_RECTS):
        if not enabled:
            continue
        x1, y1, x2, y2 = rect
        xa, ya = int(x1 * width), int(y1 * height)
        xb, yb = int(x2 * width), int(y2 * height)
        cv2.rectangle(image, (xa, ya), (xb, yb), (25, 25, 25), -1)
    return image


def main():
    print("Python:", sys.version)
    print("OpenCV:", cv2.__version__)
    print("NumPy:", np.__version__)

    failures = []
    for digit in range(10):
        image = render_digit(DIGIT_PATTERNS[digit])
        result = decode_digit(image, activation_threshold=0.20)
        print("digit {} -> {} confidence={:.3f}".format(
            digit, result.get("digit"), float(result.get("confidence", 0.0))))
        if result.get("digit") != digit:
            failures.append((digit, result.get("digit")))

    lower_tests = [
        ("0759", True, "time"),
        ("0715", False, "ambiguous"),
        ("2460", False, "transition"),
    ]
    for raw, colon_on, expected_mode in lower_tests:
        result = classify_lower_display(raw, colon_on, date_order="MD")
        print("lower {} colon={} -> {}".format(raw, colon_on, result.get("mode")))
        if result.get("mode") != expected_mode:
            failures.append((raw, result.get("mode")))

    if failures:
        print("SELF TEST FAILED:", failures)
        return 1
    print("SELF TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
