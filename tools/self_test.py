#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import print_function

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import numpy as np

from src.sevenseg import DIGIT_PATTERNS, SEGMENT_RECTS, decode_digit
from src.reader import classify_lower_display


def render_digit(pattern, ghost_value=165, active_value=28):
    image = np.full((200, 120, 3), 228, dtype=np.uint8)
    height, width = image.shape[:2]
    # Draw pale inactive LCD segments first. This specifically tests the
    # real-world ghost-segment problem that causes 4->8 and 5<->6 errors.
    for rect in SEGMENT_RECTS:
        x1, y1, x2, y2 = rect
        xa, ya = int(x1 * width), int(y1 * height)
        xb, yb = int(x2 * width), int(y2 * height)
        cv2.rectangle(image, (xa, ya), (xb, yb),
                      (ghost_value, ghost_value, ghost_value), -1)
    for enabled, rect in zip(pattern, SEGMENT_RECTS):
        if not enabled:
            continue
        x1, y1, x2, y2 = rect
        xa, ya = int(x1 * width), int(y1 * height)
        xb, yb = int(x2 * width), int(y2 * height)
        cv2.rectangle(image, (xa, ya), (xb, yb),
                      (active_value, active_value, active_value), -1)
    return cv2.GaussianBlur(image, (3, 3), 0)


def main():
    print("Python:", sys.version)
    print("OpenCV:", cv2.__version__)
    print("NumPy:", np.__version__)

    failures = []
    for ghost in (195, 170, 145, 130):
        for digit in range(10):
            image = render_digit(DIGIT_PATTERNS[digit], ghost_value=ghost)
            result = decode_digit(image, activation_threshold=0.20)
            print("ghost={} digit {} -> {} confidence={:.3f}".format(
                ghost, digit, result.get("digit"),
                float(result.get("confidence", 0.0))))
            if result.get("digit") != digit:
                failures.append((ghost, digit, result.get("digit")))

    lower_tests = [
        ("2056", True, "time", "20:56"),
        ("2056", False, "time", "20:56"),  # blinking colon OFF
        ("1014", False, "time", "10:14"),
        ("2460", False, "transition", None),
    ]
    for raw, colon_on, expected_mode, expected_time in lower_tests:
        result = classify_lower_display(
            raw, colon_on, display_mode="time_only"
        )
        print("lower {} colon={} -> {} {}".format(
            raw, colon_on, result.get("mode"), result.get("time")))
        if result.get("mode") != expected_mode or result.get("time") != expected_time:
            failures.append((raw, result.get("mode"), result.get("time")))

    if failures:
        print("SELF TEST FAILED:", failures)
        return 1
    print("SELF TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
