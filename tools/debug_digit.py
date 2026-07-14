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
    print(json.dumps(printable, indent=2))
    binary = result["binary"].copy()
    h, w = binary.shape[:2]
    canvas = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    for x1, y1, x2, y2 in SEGMENT_RECTS:
        cv2.rectangle(canvas, (int(x1*w), int(y1*h)), (int(x2*w), int(y2*h)), (0, 0, 255), 2)
    cv2.imshow("digit debug", canvas)
    cv2.waitKey(0)


if __name__ == "__main__":
    main()
