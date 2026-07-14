#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import print_function

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import cv2
from src.camera import USBCamera


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=float, default=10)
    args = parser.parse_args()

    with USBCamera(args.device, args.width, args.height, args.fps) as camera:
        camera.warmup()
        print(camera.info())
        print("按 q 離開，按 s 儲存 preview.jpg")
        while True:
            frame = camera.read()
            cv2.imshow("USB Camera", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                cv2.imwrite("preview.jpg", frame)
                print("已儲存 preview.jpg")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
