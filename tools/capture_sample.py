#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import print_function

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import os
import cv2
from src.camera import USBCamera
from src.quality import quality_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--fps", type=float, default=5)
    parser.add_argument("--out", default="samples")
    args = parser.parse_args()
    if not os.path.isdir(args.out):
        os.makedirs(args.out)

    with USBCamera(args.device, 1280, 720, 10) as camera:
        camera.warmup()
        frames = camera.burst(args.count, args.fps)
    scored = []
    for index, frame in enumerate(frames):
        metrics = quality_metrics(frame)
        path = os.path.join(args.out, "frame_{:03d}.jpg".format(index))
        cv2.imwrite(path, frame)
        scored.append((metrics["score"], path))
    scored.sort(reverse=True)
    print("畫質分數最高：", scored[0][1])


if __name__ == "__main__":
    main()
