#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import print_function

import argparse
import datetime
import json
import os
import sys
import cv2

from src.camera import USBCamera
from src.reader import load_config
from src.pipeline import process_frame, aggregate_results
from src.storage import ensure_dir


def parse_args():
    parser = argparse.ArgumentParser(description="擷取一小段 burst 並辨識 LCD 面板")
    parser.add_argument("--config", default="config/layout.local.json")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--camera-fps", type=float, default=10)
    parser.add_argument("--burst", type=int, default=12)
    parser.add_argument("--burst-fps", type=float, default=3)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.config):
        print("找不到 {}。請先執行：python3 tools/calibrate_layout.py".format(args.config))
        return 2
    config = load_config(args.config)
    with USBCamera(args.device, args.width, args.height, args.camera_fps) as camera:
        camera.warmup()
        print("Camera:", camera.info())
        frames = camera.burst(args.burst, args.burst_fps)

    results = [process_frame(frame, config) for frame in frames]
    temporal = config.get("temporal", {})
    aggregate = aggregate_results(
        results,
        min_agreement_ratio=float(temporal.get("min_agreement_ratio", 0.60)),
        min_valid_frames=int(temporal.get("min_valid_frames", 3)),
        config=config,
    )
    best = aggregate.pop("best", None)
    timestamp = datetime.datetime.now().isoformat(timespec="seconds")
    output = {"timestamp": timestamp}
    output.update(aggregate)
    print(json.dumps(output, ensure_ascii=False, indent=2))

    folder = "output/evidence" if output["accepted"] else "output/rejects"
    ensure_dir(folder)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    if best is not None and best.get("annotated") is not None:
        path = os.path.join(folder, stamp + "_panel.jpg")
        cv2.imwrite(path, best["annotated"])
        print("已儲存：", path)
        if args.show:
            cv2.imshow("result", best["annotated"])
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    return 0 if output["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())
