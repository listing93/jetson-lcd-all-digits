#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import print_function

import argparse
import datetime
import json
import os
import sys
import cv2

from src.reader import load_config
from src.pipeline import process_frame
from src.storage import ensure_dir


def parse_args():
    parser = argparse.ArgumentParser(description="辨識一張已儲存的 LCD 照片")
    parser.add_argument("image")
    parser.add_argument("--config", default="config/layout.local.json")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.config):
        print("找不到 {}。請先完成版面校正。".format(args.config))
        return 2

    frame = cv2.imread(args.image)
    if frame is None:
        print("無法讀取影像：{}".format(args.image))
        return 2

    config = load_config(args.config)
    result = process_frame(frame, config)
    fields = {}
    agreement = {}
    if result.get("reading"):
        for name, item in result["reading"].get("fields", {}).items():
            fields[name] = item.get("value")
            agreement[name] = item.get("confidence")

    lower = result.get("reading", {}).get("lower_display", {})
    output = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "accepted": bool(result.get("valid")),
        "reason": result.get("error"),
        "fields": fields,
        "lower_mode": lower.get("mode"),
        "panel_time": lower.get("time") if lower.get("mode") in ("time", "time_no_colon") else None,
        "panel_date": lower.get("date") if lower.get("mode") == "date" else None,
        "colon_on": lower.get("colon_on"),
        "digit_confidence": agreement,
        "quality": result.get("quality"),
        "locator_mode": result.get("locator_mode"),
        "locator_details": result.get("locator_details"),
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))

    folder = "output/evidence" if output["accepted"] else "output/rejects"
    ensure_dir(folder)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    if result.get("annotated") is not None:
        path = os.path.join(folder, stamp + "_image.jpg")
        cv2.imwrite(path, result["annotated"])
        print("已儲存：", path)
        if args.show:
            cv2.imshow("result", result["annotated"])
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    return 0 if output["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())
