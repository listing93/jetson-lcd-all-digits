#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import print_function

import os
import sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import json
import cv2
from src.sevenseg import decode_digit, SEGMENT_RECTS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--threshold", type=float, default=0.20)
    args = parser.parse_args()
    image = cv2.imread(args.image)
    if image is None:
        raise RuntimeError("無法讀取影像")
    result = decode_digit(image, args.threshold)
    printable = dict(result)
    printable.pop("gray", None)
    printable.pop("binary", None)
    print(json.dumps(printable, indent=2, ensure_ascii=False))

    gray = result.get("gray")
    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    height, width = gray.shape[:2]
    scores = result.get("scores", [])
    for index, (x1, y1, x2, y2) in enumerate(SEGMENT_RECTS):
        xa, ya = int(x1 * width), int(y1 * height)
        xb, yb = int(x2 * width), int(y2 * height)
        cv2.rectangle(canvas, (xa, ya), (xb, yb), (0, 0, 255), 2)
        if index < len(scores):
            cv2.putText(canvas, "{:.2f}".format(scores[index]),
                        (xa, max(12, ya - 3)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (0, 0, 255), 1)
    cv2.imshow("digit debug", canvas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
