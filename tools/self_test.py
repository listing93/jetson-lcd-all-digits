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
from src.reader import classify_lower_display, _slot_allows_blank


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


def render_blank(ghost_value=165):
    return render_digit(DIGIT_PATTERNS["blank"], ghost_value=ghost_value)


def render_custom_segments(active_values, ghost_value=165, background=228):
    """Render segments with per-segment darkness for 1/7 regression tests."""
    image = np.full((200, 120, 3), background, dtype=np.uint8)
    height, width = image.shape[:2]
    for index, rect in enumerate(SEGMENT_RECTS):
        x1, y1, x2, y2 = rect
        xa, ya = int(x1 * width), int(y1 * height)
        xb, yb = int(x2 * width), int(y2 * height)
        value = int(active_values.get(index, ghost_value))
        cv2.rectangle(image, (xa, ya), (xb, yb),
                      (value, value, value), -1)
    return cv2.GaussianBlur(image, (3, 3), 0)


def main():
    print("Python:", sys.version)
    print("OpenCV:", cv2.__version__)
    print("NumPy:", np.__version__)

    failures = []
    for ghost in (195, 170, 145, 130):
        for digit in range(10):
            image = render_digit(DIGIT_PATTERNS[digit], ghost_value=ghost)
            result = decode_digit(
                image, activation_threshold=0.20, allow_blank=False
            )
            print("ghost={} digit {} -> {} confidence={:.3f}".format(
                ghost, digit, result.get("digit"),
                float(result.get("confidence", 0.0))))
            if result.get("digit") != digit:
                failures.append((ghost, digit, result.get("digit")))

    # Regression: a real 7 may have a weaker or partly clipped top segment.
    # It must not collapse to 1. Conversely, a pale inactive top ghost on a
    # true 1 must not be promoted to 7. Segment indexes are A=0, B=1, C=2.
    weak_seven = render_custom_segments({0: 110, 1: 28, 2: 28})
    result = decode_digit(weak_seven, allow_blank=False)
    print("weak-top 7 -> {} override={}".format(
        result.get("digit"), result.get("pairwise_override")))
    if result.get("digit") != 7:
        failures.append(("weak_top_7", result.get("digit")))

    ghost_one = render_custom_segments({0: 145, 1: 28, 2: 28})
    result = decode_digit(ghost_one, allow_blank=False)
    print("ghost-top 1 -> {} override={}".format(
        result.get("digit"), result.get("pairwise_override")))
    if result.get("digit") != 1:
        failures.append(("ghost_top_1", result.get("digit")))

    for ghost in (205, 185, 165, 145):
        image = render_blank(ghost_value=ghost)
        result = decode_digit(
            image,
            activation_threshold=0.20,
            allow_blank=True,
            blank_max_raw_contrast=0.38,
        )
        print("blank ghost={} -> {} confidence={:.3f} raw={:.3f}".format(
            ghost, result.get("digit"),
            float(result.get("confidence", 0.0)),
            float(result.get("blank_max_raw_contrast", 0.0) or 0.0)))
        if result.get("digit") != "blank":
            failures.append(("blank", ghost, result.get("digit")))

    blank_scope_tests = [
        ({"name": "temperature_c"}, {"allow_blank": True}, 0, False),
        ({"name": "humidity_pct"}, {"allow_blank": True}, 0, False),
        ({"name": "lower_display"}, {"allow_blank": True}, 0, True),
        ({"name": "lower_display"}, {"allow_blank": True}, 1, False),
        ({"name": "lower_display"}, {}, 0, False),
    ]
    for field, slot, index, expected in blank_scope_tests:
        actual = _slot_allows_blank(field, slot, index)
        print("blank scope field={} slot={} -> {}".format(
            field.get("name"), index, actual))
        if bool(actual) != bool(expected):
            failures.append(("blank_scope", field.get("name"), index, actual))

    lower_tests = [
        # raw, colon, digits, expected_mode, expected_time, coerced
        ("0358", False, ["blank", 3, 5, 8], 0.20, "time", "3:58", False),
        ("8358", False, [8, 3, 5, 8], 0.70, "time", "3:58", True),
        ("1358", True, [1, 3, 5, 8], 0.70, "time", "3:58", True),
        ("1058", False, [1, 0, 5, 8], 0.72, "time", "10:58", False),
        ("1158", True, [1, 1, 5, 8], 0.72, "time", "11:58", False),
        ("1258", False, [1, 2, 5, 8], 0.72, "time", "12:58", False),
        ("1258", False, [1, 2, 5, 8], 0.24, "time", "2:58", False),
        ("0060", False, ["blank", 0, 6, 0], 0.20, "transition", None, False),
    ]
    for raw, colon_on, digits, raw_contrast, expected_mode, expected_time, expected_coerced in lower_tests:
        result = classify_lower_display(
            raw,
            colon_on,
            display_mode="time_only",
            digits=digits,
            clock_format="12h",
            suppress_leading_zero=True,
            coerce_invalid_leading_digit_to_blank=True,
            leading_slot_raw_contrast=raw_contrast,
            leading_slot_active_min_raw_contrast=0.46,
        )
        print("lower {} digits={} colon={} -> {} {} coerced={}".format(
            raw, digits, colon_on, result.get("mode"),
            result.get("time"), result.get("leading_digit_coerced")))
        if (result.get("mode") != expected_mode
                or result.get("time") != expected_time
                or bool(result.get("leading_digit_coerced")) != expected_coerced):
            failures.append((
                raw, result.get("mode"), result.get("time"),
                result.get("leading_digit_coerced"),
            ))

    if failures:
        print("SELF TEST FAILED:", failures)
        return 1
    print("SELF TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
