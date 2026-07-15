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


COLORS = {
    "temperature_c": (0, 200, 0),
    "lower_display": (255, 140, 0),
    "humidity_pct": (200, 0, 200),
    "lower_colon": (0, 255, 255),
}


SLOT_TITLES = {
    "temp_tens": "溫度第 1 位（十位，可留白）",
    "temp_ones": "溫度第 2 位（個位）",
    "temp_tenths": "溫度第 3 位（小數位）",
    "lower_1": "左下顯示第 1 位",
    "lower_2": "左下顯示第 2 位",
    "lower_3": "左下顯示第 3 位",
    "lower_4": "左下顯示第 4 位",
    "humidity_tens": "濕度第 1 位（十位，可留白）",
    "humidity_ones": "濕度第 2 位（個位）",
    "lower_colon": "時間冒號（只框上下兩個點）",
}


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
                "Click 4 LCD corners | ESC/c: cancel",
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


def select_rect(image, title, existing_rect=None):
    """OpenCV 3.2 compatible, mouse-only two-click rectangle selector."""
    print("\n請選擇：{}".format(title))
    print("左鍵點第一個角，再點對角；第二次點擊後自動確認；右鍵重設。")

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
            print("已重設目前選取。")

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

    window_name = "select digit ROI"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, callback)
    try:
        while True:
            canvas = image.copy()
            if existing_rect and len(existing_rect) == 4:
                x, y, w, h = [int(v) for v in existing_rect]
                cv2.rectangle(canvas, (x, y), (x + w, y + h), (160, 160, 160), 2)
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
                    cv2.rectangle(canvas, state["first"], preview_end, (0, 255, 0), 2)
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


def valid_rect(rect):
    return (
        rect is not None
        and len(rect) == 4
        and int(rect[2]) > 0
        and int(rect[3]) > 0
    )


def union_rect(rects):
    rects = [rect for rect in rects if valid_rect(rect)]
    if not rects:
        return [0, 0, 0, 0]
    left = min(int(rect[0]) for rect in rects)
    top = min(int(rect[1]) for rect in rects)
    right = max(int(rect[0]) + int(rect[2]) for rect in rects)
    bottom = max(int(rect[1]) + int(rect[3]) for rect in rects)
    return [left, top, right - left, bottom - top]


def refresh_field_rects(config):
    for field in config.get("fields", []):
        field["rect"] = union_rect([
            slot.get("rect") for slot in field.get("slots", [])
        ])


def iter_targets(config):
    targets = []
    for field in config.get("fields", []):
        color = COLORS.get(field.get("name"), (0, 200, 0))
        for slot in field.get("slots", []):
            targets.append({
                "type": "slot",
                "field": field,
                "object": slot,
                "name": slot.get("name", "slot"),
                "title": SLOT_TITLES.get(slot.get("name"), slot.get("name", "slot")),
                "color": color,
            })
    for indicator in config.get("indicators", []):
        targets.append({
            "type": "indicator",
            "field": None,
            "object": indicator,
            "name": indicator.get("name", "indicator"),
            "title": SLOT_TITLES.get(
                indicator.get("name"),
                indicator.get("display_name", indicator.get("name", "indicator")),
            ),
            "color": COLORS.get(indicator.get("name"), (0, 255, 255)),
        })
    return targets


def draw_preview(panel, config, numbered=False, selected_index=None):
    output = panel.copy()
    targets = iter_targets(config)
    for index, target in enumerate(targets):
        rect = target["object"].get("rect")
        if not valid_rect(rect):
            continue
        x, y, w, h = [int(value) for value in rect]
        color = target["color"]
        thickness = 4 if selected_index == index else 2
        cv2.rectangle(output, (x, y), (x + w, y + h), color, thickness)
        label = target["name"]
        if numbered:
            label = "{}:{}".format(index + 1, label)
        cv2.putText(
            output,
            label,
            (x, max(18, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
        )
    return output


def point_in_rect(point, rect):
    if not valid_rect(rect):
        return False
    x, y = point
    left, top, width, height = [int(v) for v in rect]
    return left <= x <= left + width and top <= y <= top + height


def review_and_edit(panel, config):
    """Mouse-only final review.

    Left click inside a box -> choose that ROI.
    Then left click first corner and opposite corner -> replace it.
    Right click in review mode -> accept and save.
    Middle click -> cancel.
    """
    targets = iter_targets(config)
    state = {
        "mode": "review",
        "selected": None,
        "first": None,
        "mouse": None,
        "done": False,
        "cancel": False,
    }

    def callback(event, x, y, flags, param):
        state["mouse"] = (x, y)
        if event == cv2.EVENT_MBUTTONDOWN:
            state["cancel"] = True
            return

        if state["mode"] == "review":
            if event == cv2.EVENT_RBUTTONDOWN:
                state["done"] = True
                return
            if event == cv2.EVENT_LBUTTONDOWN:
                for index, target in enumerate(targets):
                    if point_in_rect((x, y), target["object"].get("rect")):
                        state["selected"] = index
                        state["first"] = None
                        state["mode"] = "wait_first"
                        print("重新選擇：{}".format(target["title"]))
                        print("請點新的第一個角，再點對角。")
                        return

        elif state["mode"] == "wait_first":
            if event == cv2.EVENT_RBUTTONDOWN:
                state["mode"] = "review"
                state["selected"] = None
                state["first"] = None
                print("已取消本次修改，回到檢查模式。")
                return
            if event == cv2.EVENT_LBUTTONDOWN:
                state["first"] = (x, y)
                state["mode"] = "wait_second"
                return

        elif state["mode"] == "wait_second":
            if event == cv2.EVENT_RBUTTONDOWN:
                state["mode"] = "review"
                state["selected"] = None
                state["first"] = None
                print("已取消本次修改，回到檢查模式。")
                return
            if event == cv2.EVENT_LBUTTONDOWN:
                x1, y1 = state["first"]
                left, right = sorted((int(x1), int(x)))
                top, bottom = sorted((int(y1), int(y)))
                width = right - left
                height = bottom - top
                if width < 8 or height < 8:
                    print("新框太小，請重新點第一個角。")
                    state["mode"] = "wait_first"
                    state["first"] = None
                    return
                target = targets[state["selected"]]
                target["object"]["rect"] = [left, top, width, height]
                refresh_field_rects(config)
                print("已更新：{} -> x={}, y={}, w={}, h={}".format(
                    target["title"], left, top, width, height
                ))
                state["mode"] = "review"
                state["selected"] = None
                state["first"] = None

    window_name = "review layout"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, callback)
    print("\n最後檢查模式：")
    print("左鍵點某個框：單獨重選該框")
    print("右鍵：接受全部框並儲存")
    print("中鍵：取消，不儲存")

    try:
        while True:
            selected = state["selected"]
            canvas = draw_preview(panel, config, numbered=True, selected_index=selected)
            if state["mode"] == "review":
                instruction = "Left: edit a box | Right: SAVE | Middle: cancel"
            elif state["mode"] == "wait_first":
                instruction = "Click NEW first corner | Right: back"
            else:
                instruction = "Click opposite corner | Right: back"
                if state["first"] is not None and state["mouse"] is not None:
                    cv2.rectangle(
                        canvas,
                        state["first"],
                        state["mouse"],
                        (0, 255, 255),
                        2,
                    )
            cv2.putText(
                canvas,
                instruction,
                (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 0, 255),
                2,
            )
            cv2.imshow(window_name, canvas)
            cv2.waitKey(20)
            if state["done"]:
                return True
            if state["cancel"]:
                return False
    finally:
        cv2.destroyWindow(window_name)


def save_config(config, output_path):
    output_folder = os.path.dirname(output_path)
    if output_folder and not os.path.isdir(output_folder):
        os.makedirs(output_folder)
    if os.path.exists(output_path):
        shutil.copy2(output_path, output_path + ".bak")
    with open(output_path, "w") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)


def calibrate_new(args, config):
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

    print("\n接下來不再選完整大欄位，也不會自動平均切格。")
    print("請依序手動框選 9 個完整數字槽與 1 個冒號。")
    print("每個框只需在安裝校正時選一次。")

    for target in iter_targets(config):
        rect = select_rect(
            panel,
            target["title"],
            existing_rect=target["object"].get("rect"),
        )
        if rect is None:
            raise RuntimeError("已取消校正：{}".format(target["name"]))
        target["object"]["rect"] = rect

    refresh_field_rects(config)

    if not review_and_edit(panel, config):
        raise RuntimeError("已取消最後檢查，設定未儲存")

    return panel, config


def edit_existing(args):
    if not os.path.exists(args.output):
        raise RuntimeError("找不到現有設定：{}".format(args.output))
    with open(args.output, "r") as handle:
        config = json.load(handle)

    panel = cv2.imread(args.panel_image)
    if panel is None:
        raise RuntimeError("無法讀取拉正面板圖片：{}".format(args.panel_image))

    refresh_field_rects(config)
    if not review_and_edit(panel, config):
        raise RuntimeError("已取消修改，設定未儲存")
    return panel, config


def main():
    parser = argparse.ArgumentParser(
        description="逐格手動校正 LCD 的 9 個數字槽與時間冒號"
    )
    parser.add_argument("--template", default="config/layout.example.json")
    parser.add_argument("--output", default="config/layout.local.json")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--image", help="改用已儲存的原始 Camera 照片進行新校正")
    parser.add_argument("--manual-corners", action="store_true")
    parser.add_argument(
        "--edit-existing",
        action="store_true",
        help="不重做面板四角，直接點現有框並單獨修改",
    )
    parser.add_argument(
        "--panel-image",
        default="calibration_panel.jpg",
        help="--edit-existing 使用的拉正面板圖片",
    )
    args = parser.parse_args()

    if args.edit_existing:
        panel, config = edit_existing(args)
    else:
        with open(args.template, "r") as handle:
            config = json.load(handle)
        panel, config = calibrate_new(args, config)

    refresh_field_rects(config)
    preview = draw_preview(panel, config, numbered=True)
    cv2.imwrite("calibration_layout_preview.jpg", preview)
    save_config(config, args.output)

    print("\n校正完成：{}".format(args.output))
    print("預覽：calibration_layout_preview.jpg")
    print("日後只想改其中一格，可執行：")
    print("python3 tools/calibrate_layout.py --edit-existing")
    print("在預覽視窗左鍵點要修改的框，重新點兩個角；完成後右鍵儲存。")


if __name__ == "__main__":
    main()
