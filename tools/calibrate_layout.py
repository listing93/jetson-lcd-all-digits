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
    """OpenCV 3.2-compatible ROI selector with mouse-only confirmation.

    Left-drag one digit. Releasing the left mouse button confirms
    automatically. No Enter, Space, or r key is required.
    ESC/c cancels the whole calibration.
    """
    print("請框選：{}".format(title))
    print("左鍵按住拖曳；放開左鍵後自動確認；c/ESC 取消")

    state = {
        "drawing": False,
        "start": None,
        "end": None,
        "done": False,
    }

    def callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["drawing"] = True
            state["start"] = (x, y)
            state["end"] = (x, y)
            state["done"] = False

        elif event == cv2.EVENT_MOUSEMOVE and state["drawing"]:
            state["end"] = (x, y)

        elif event == cv2.EVENT_LBUTTONUP and state["drawing"]:
            state["drawing"] = False
            state["end"] = (x, y)
            state["done"] = True

    def get_rect():
        if state["start"] is None or state["end"] is None:
            return None

        x1, y1 = state["start"]
        x2, y2 = state["end"]
        left, right = sorted((int(x1), int(x2)))
        top, bottom = sorted((int(y1), int(y2)))
        width = right - left
        height = bottom - top

        if width < 5 or height < 5:
            return None

        return [left, top, width, height]

    window_name = "select digit ROI"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, callback)

    try:
        while True:
            canvas = image.copy()
            cv2.putText(
                canvas,
                "Left drag one digit; release mouse to confirm | ESC: cancel",
                (15, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 0, 255),
                2,
            )

            if state["start"] is not None and state["end"] is not None:
                x1, y1 = state["start"]
                x2, y2 = state["end"]
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)

            cv2.imshow(window_name, canvas)

            if state["done"]:
                rect = get_rect()
                if rect is not None:
                    print("已確認 ROI：x={}, y={}, w={}, h={}".format(*rect))
                    return rect

                print("框選範圍太小，請重新按住左鍵拖曳。")
                state["drawing"] = False
                state["start"] = None
                state["end"] = None
                state["done"] = False

            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord("c"), ord("C")):
                return None
    finally:
        cv2.destroyWindow(window_name)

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

    # Save the calibrated panel corners as a normalized fallback.
    # This allows run_once.py to work when automatic panel detection fails,
    # as long as the camera and thermometer stay in approximately the same place.
    frame_height, frame_width = frame.shape[:2]
    panel_cfg["fallback_quad_norm"] = [
        [float(point[0]) / float(frame_width), float(point[1]) / float(frame_height)]
        for point in np.asarray(quad, dtype=np.float32).reshape(4, 2)
    ]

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
