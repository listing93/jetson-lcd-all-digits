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
import os
import cv2
import numpy as np

from src.camera import USBCamera
from src.panel import find_panel_quad, warp_panel
from src.quality import quality_metrics


def manual_points(frame):
    points = []

    def callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.namedWindow("manual corners")
    cv2.setMouseCallback("manual corners", callback)
    while len(points) < 4:
        canvas = frame.copy()
        for index, point in enumerate(points):
            cv2.circle(canvas, point, 7, (0, 0, 255), -1)
            cv2.putText(canvas, str(index + 1), point,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(canvas, "Click 4 panel corners; ESC cancels",
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 255), 2)
        cv2.imshow("manual corners", canvas)
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            cv2.destroyWindow("manual corners")
            return None
    cv2.destroyWindow("manual corners")
    return np.asarray(points, dtype=np.float32)


def select_rect(image, title):
    print("請框選：{}；Enter/Space 確認，c/ESC 取消".format(title))
    rect = cv2.selectROI(title, image, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow(title)
    values = [int(v) for v in rect]
    if values[2] <= 0 or values[3] <= 0:
        return None
    return values


def choose_best_frame(frames):
    if not frames:
        raise RuntimeError("沒有可用畫面")
    scored = [(quality_metrics(frame)["score"], frame) for frame in frames]
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1]


def main():
    parser = argparse.ArgumentParser(description="建立本機九個數字格 ROI 設定")
    parser.add_argument("--template", default="config/layout.example.json")
    parser.add_argument("--output", default="config/layout.local.json")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--image", help="改用已儲存照片進行校正")
    parser.add_argument("--manual-corners", action="store_true")
    args = parser.parse_args()

    with open(args.template, "r") as handle:
        config = json.load(handle)

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise RuntimeError("無法讀取校正照片：{}".format(args.image))
    else:
        with USBCamera(args.device, 1280, 720, 10) as camera:
            camera.warmup()
            frames = camera.burst(12, 5)
        frame = choose_best_frame(frames)

    cv2.imwrite("calibration_frame.jpg", frame)
    panel_cfg = config["panel"]

    quad = None
    if not args.manual_corners:
        quad, score = find_panel_quad(
            frame,
            target_aspect=panel_cfg.get("target_aspect", 1.38),
            min_area_ratio=panel_cfg.get("min_area_ratio", 0.05),
            max_area_ratio=panel_cfg.get("max_area_ratio", 0.92),
        )
        print("自動面板分數：", score)

    if quad is None:
        print("自動偵測失敗，改為手動點四角。")
        quad = manual_points(frame)
    if quad is None:
        raise RuntimeError("未取得面板四角")

    panel, _ = warp_panel(frame, quad, panel_cfg["width"], panel_cfg["height"])
    cv2.imwrite("calibration_panel.jpg", panel)
    print("已儲存 calibration_frame.jpg 與 calibration_panel.jpg")

    for field in config.get("fields", []):
        for slot in field.get("slots", []):
            rect = select_rect(panel, "{} / {}".format(field["name"], slot["name"]))
            if rect is None:
                raise RuntimeError("已取消校正：{}".format(slot["name"]))
            slot["rect"] = rect

    for indicator in config.get("indicators", []):
        rect = select_rect(panel, "indicator / {}".format(indicator["name"]))
        if rect is None:
            raise RuntimeError("已取消校正：{}".format(indicator["name"]))
        indicator["rect"] = rect

    output_folder = os.path.dirname(args.output)
    if output_folder and not os.path.isdir(output_folder):
        os.makedirs(output_folder)
    with open(args.output, "w") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)
    print("校正完成：", args.output)


if __name__ == "__main__":
    main()
