#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import print_function

import argparse
import json
import os
import shutil
import sys

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.camera import USBCamera
from src.panel import find_panel_quad, warp_panel
from src.quality import quality_metrics


def manual_points(frame):
    points = []

    def callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    window_name = "manual corners"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, callback)
    try:
        while len(points) < 4:
            canvas = frame.copy()
            for index, point in enumerate(points):
                cv2.circle(canvas, point, 7, (0, 0, 255), -1)
                cv2.putText(
                    canvas,
                    str(index + 1),
                    point,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
            cv2.putText(
                canvas,
                "Click 4 LCD corners; ESC cancels",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )
            cv2.imshow(window_name, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord("c"), ord("C")):
                return None
    finally:
        cv2.destroyWindow(window_name)
    return np.asarray(points, dtype=np.float32)


def select_rect(image, title):
    """OpenCV 3.2 mouse-only two-click rectangle selector."""
    print("請選擇：{}".format(title))
    print("左鍵點左上角，再點右下角；第二次點擊後自動確認；右鍵重選")

    state = {
        "first": None,
        "second": None,
        "done": False,
        "mouse": None,
    }

    def callback(event, x, y, flags, param):
        state["mouse"] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            if state["first"] is None:
                state["first"] = (x, y)
                state["second"] = None
                state["done"] = False
                print("第一個角：({}, {})".format(x, y))
            else:
                state["second"] = (x, y)
                state["done"] = True
        elif event == cv2.EVENT_RBUTTONDOWN:
            state["first"] = None
            state["second"] = None
            state["done"] = False
            print("已重設。")

    def get_rect():
        if state["first"] is None or state["second"] is None:
            return None
        x1, y1 = state["first"]
        x2, y2 = state["second"]
        left, right = sorted((int(x1), int(x2)))
        top, bottom = sorted((int(y1), int(y2)))
        width = right - left
        height = bottom - top
        if width < 8 or height < 8:
            return None
        return [left, top, width, height]

    window_name = "select field ROI"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, callback)
    try:
        while True:
            canvas = image.copy()
            cv2.putText(
                canvas,
                "Click first corner, then opposite corner | Right click: reset",
                (15, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (0, 0, 255),
                2,
            )
            if state["first"] is not None:
                cv2.circle(canvas, state["first"], 5, (0, 255, 255), -1)
                preview_end = state["second"] or state["mouse"]
                if preview_end is not None:
                    cv2.rectangle(
                        canvas,
                        state["first"],
                        preview_end,
                        (0, 255, 0),
                        2,
                    )
            cv2.imshow(window_name, canvas)

            if state["done"]:
                rect = get_rect()
                if rect is not None:
                    print("已確認：x={}, y={}, w={}, h={}".format(*rect))
                    return rect
                print("範圍太小，請重新選兩個角。")
                state["first"] = None
                state["second"] = None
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


def slots_from_ratios(field_rect, ratios):
    x, y, w, h = [float(value) for value in field_rect]
    slots = []
    for ratio in ratios:
        x1, y1, x2, y2 = [float(value) for value in ratio]
        left = int(round(x + x1 * w))
        top = int(round(y + y1 * h))
        right = int(round(x + x2 * w))
        bottom = int(round(y + y2 * h))
        slots.append([
            left,
            top,
            max(1, right - left),
            max(1, bottom - top),
        ])
    return slots


def apply_field_slots(field):
    rect = field.get("rect")
    ratios = field.get("slot_ratios", [])
    slots = field.get("slots", [])
    if not rect or len(rect) != 4:
        raise RuntimeError("{} 沒有欄位範圍".format(field.get("name")))
    generated = slots_from_ratios(rect, ratios)
    if len(generated) != len(slots):
        raise RuntimeError(
            "{} 的 slot_ratios 與 slots 數量不一致".format(field.get("name"))
        )
    for slot, generated_rect in zip(slots, generated):
        slot["rect"] = generated_rect


def draw_preview(panel, config):
    output = panel.copy()
    colors = {
        "temperature_c": (0, 200, 0),
        "lower_display": (255, 140, 0),
        "humidity_pct": (200, 0, 200),
    }
    for field in config.get("fields", []):
        color = colors.get(field.get("name"), (0, 200, 0))
        rect = field.get("rect")
        if rect and len(rect) == 4:
            x, y, w, h = [int(value) for value in rect]
            cv2.rectangle(output, (x, y), (x + w, y + h), color, 3)
            cv2.putText(
                output,
                field.get("name", "field"),
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
            )
        for slot in field.get("slots", []):
            slot_rect = slot.get("rect")
            if not slot_rect or len(slot_rect) != 4:
                continue
            x, y, w, h = [int(value) for value in slot_rect]
            cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)

    for indicator in config.get("indicators", []):
        rect = indicator.get("rect")
        if not rect or len(rect) != 4:
            continue
        x, y, w, h = [int(value) for value in rect]
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.putText(
            output,
            indicator.get("name", "indicator"),
            (x, max(20, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
        )
    return output


def main():
    parser = argparse.ArgumentParser(
        description="校正 LCD 面板、三個完整欄位與時間冒號"
    )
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
        print("自動偵測失敗，請點 LCD 面板四角。")
        quad = manual_points(frame)
    if quad is None:
        raise RuntimeError("未取得面板四角")

    frame_height, frame_width = frame.shape[:2]
    normalized_quad = [
        [
            float(point[0]) / float(frame_width),
            float(point[1]) / float(frame_height),
        ]
        for point in np.asarray(quad, dtype=np.float32).reshape(4, 2)
    ]
    panel_cfg["fallback_quad_norm"] = normalized_quad
    panel_cfg["reference_quad_norm"] = normalized_quad

    reference_path = panel_cfg.get("reference_image", "config/reference_frame.jpg")
    reference_folder = os.path.dirname(reference_path)
    if reference_folder and not os.path.isdir(reference_folder):
        os.makedirs(reference_folder)
    cv2.imwrite(reference_path, frame)

    panel, _ = warp_panel(
        frame,
        quad,
        panel_cfg["width"],
        panel_cfg["height"],
    )
    cv2.imwrite("calibration_panel.jpg", panel)
    print("已儲存 calibration_frame.jpg、calibration_panel.jpg、{}".format(
        reference_path
    ))

    field_instructions = {
        "temperature_c": "完整溫度三位數區域，不包含 °C",
        "lower_display": "左下四位數完整區域，包含中間冒號間距",
        "humidity_pct": "完整濕度兩位數區域，不包含 %",
    }
    for field in config.get("fields", []):
        title = field_instructions.get(
            field.get("name"),
            field.get("display_name", field.get("name")),
        )
        rect = select_rect(panel, title)
        if rect is None:
            raise RuntimeError("已取消校正：{}".format(field.get("name")))
        field["rect"] = rect
        apply_field_slots(field)

    for indicator in config.get("indicators", []):
        title = "時間冒號的兩個點（只框冒號，不要框數字）"
        rect = select_rect(panel, title)
        if rect is None:
            raise RuntimeError("已取消校正：{}".format(indicator.get("name")))
        indicator["rect"] = rect

    preview = draw_preview(panel, config)
    cv2.imwrite("calibration_layout_preview.jpg", preview)

    output_folder = os.path.dirname(args.output)
    if output_folder and not os.path.isdir(output_folder):
        os.makedirs(output_folder)
    if os.path.exists(args.output):
        shutil.copy2(args.output, args.output + ".bak")
    with open(args.output, "w") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)

    print("校正完成：{}".format(args.output))
    print("請先查看 calibration_layout_preview.jpg，確認自動產生的數字格有對準。")
    print("Camera 或溫度計輕微移動時，程式會先嘗試 ORB 透視追蹤；失敗才使用固定四角。")


if __name__ == "__main__":
    main()
