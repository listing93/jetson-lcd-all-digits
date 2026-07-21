# -*- coding: utf-8 -*-
from __future__ import print_function

import argparse
import csv
import datetime
import json
import os
import re
import sys

import cv2
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.camera import USBCamera
from src.panel import locate_panel, warp_panel
from src.quality import quality_metrics


CSV_HEADER = [
    "image",
    "field",
    "session_id",
    "captured_at",
    "value_text",
    "d1",
    "d2",
    "d3",
    "d4",
    "blur",
    "glare_ratio",
    "dark_ratio",
]


def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path)


def load_config(path):
    with open(path, "r") as handle:
        return json.load(handle)


def expand_rect(rect, shape, margin_ratio):
    x, y, w, h = [int(round(value)) for value in rect]
    height, width = shape[:2]

    margin_x = int(round(w * float(margin_ratio)))
    margin_y = int(round(h * float(margin_ratio)))

    left = max(0, x - margin_x)
    top = max(0, y - margin_y)
    right = min(width, x + w + margin_x)
    bottom = min(height, y + h + margin_y)

    return [
        left,
        top,
        max(1, right - left),
        max(1, bottom - top),
    ]


def crop_rect(image, rect, margin_ratio):
    x, y, w, h = expand_rect(
        rect,
        image.shape,
        margin_ratio,
    )
    return image[y:y + h, x:x + w].copy()


def parse_temperature(value):
    text = str(value).strip()
    match = re.match(r"^(\d{1,2})\.(\d)$", text)
    if not match:
        raise ValueError("溫度格式請使用 27.5")
    integer = match.group(1).zfill(2)
    return text, [integer[0], integer[1], match.group(2), ""]


def parse_time(value):
    text = str(value).strip()
    match = re.match(r"^(\d{1,2}):(\d{2})$", text)
    if not match:
        raise ValueError("時間格式請使用 4:58 或 10:27")

    hour = int(match.group(1))
    minute = int(match.group(2))
    if not (1 <= hour <= 12 and 0 <= minute <= 59):
        raise ValueError("時間必須是 12 小時制 1:00～12:59")

    if hour < 10:
        digits = [
            "blank",
            str(hour),
            str(minute // 10),
            str(minute % 10),
        ]
    else:
        hour_text = str(hour)
        digits = [
            hour_text[0],
            hour_text[1],
            str(minute // 10),
            str(minute % 10),
        ]

    return "{}:{:02d}".format(hour, minute), digits


def parse_humidity(value):
    text = str(value).strip()
    if not text.isdigit():
        raise ValueError("濕度請輸入整數，例如 56")

    number = int(text)
    if not 0 <= number <= 99:
        raise ValueError("濕度必須是 0～99")

    digits = "{:02d}".format(number)
    return str(number), [digits[0], digits[1], "", ""]


def append_row(csv_path, row):
    exists = os.path.isfile(csv_path)
    ensure_dir(os.path.dirname(csv_path))

    with open(csv_path, "a") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_HEADER)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def selected_labels(args):
    values = {}

    if args.temperature is not None:
        values["temperature"] = parse_temperature(
            args.temperature
        )
    if args.time_value is not None:
        values["time"] = parse_time(args.time_value)
    if args.humidity is not None:
        values["humidity"] = parse_humidity(args.humidity)

    if not values:
        raise ValueError(
            "至少指定 --temperature、--time 或 --humidity 其中一個"
        )

    return values


def find_reference_quad(frames, panel_cfg):
    quads = []
    scores = []

    for frame in frames:
        quad, mode, score, details = locate_panel(
            frame,
            panel_cfg,
        )
        _ = mode
        _ = details

        if quad is None:
            continue

        array = np.asarray(quad, dtype=np.float32)
        if array.shape != (4, 2):
            array = array.reshape(4, 2)

        quads.append(array)
        scores.append(float(score or 0.0))

    if not quads:
        return None, 0

    # Coordinate-wise median prevents one unstable detection from moving
    # every field crop. The same quad is then used for the whole burst.
    stacked = np.stack(quads, axis=0)
    reference_quad = np.median(stacked, axis=0).astype(
        np.float32
    )
    return reference_quad, len(quads)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "使用固定 burst 面板座標，收集穩定的完整欄位 CNN 資料。"
        )
    )
    parser.add_argument(
        "--config",
        default="config/layout.local.json",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--burst-fps", type=float, default=3.0)
    parser.add_argument("--temperature")
    parser.add_argument("--time", dest="time_value")
    parser.add_argument("--humidity")
    parser.add_argument(
        "--dataset",
        default="datasets/field_cnn",
    )
    parser.add_argument("--save-panels", action="store_true")
    parser.add_argument(
        "--roi-margin",
        type=float,
        default=0.08,
        help="欄位 ROI 四周額外保留比例，預設 0.08",
    )
    parser.add_argument(
        "--max-glare",
        type=float,
        default=0.60,
        help="單一欄位反光比例超過此值才跳過",
    )
    parser.add_argument(
        "--min-blur",
        type=float,
        default=0.0,
        help="單一欄位清晰度低於此值才跳過；預設不過濾",
    )
    parser.add_argument(
        "--per-frame-panel",
        action="store_true",
        help="使用舊行為：每張重新定位面板，不建議",
    )
    args = parser.parse_args()

    labels = selected_labels(args)
    config = load_config(args.config)
    field_rois = config.get("field_rois", {})

    if not field_rois:
        raise RuntimeError(
            "設定中沒有 field_rois；請先執行 "
            "tools/calibrate_field_rois.py"
        )

    for field_name in labels.keys():
        if field_name not in field_rois:
            raise RuntimeError(
                "缺少 {} 欄位 ROI".format(field_name)
            )

    session_id = datetime.datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )
    csv_path = os.path.join(
        args.dataset,
        "labels.csv",
    )

    with USBCamera(
        device=args.device,
        width=args.width,
        height=args.height,
        fps=max(3.0, args.burst_fps),
    ) as camera:
        camera.warmup()
        frames = camera.burst(
            args.count,
            args.burst_fps,
        )

    panel_cfg = config.get("panel", {})
    reference_quad = None
    valid_quad_count = 0

    if not args.per_frame_panel:
        reference_quad, valid_quad_count = find_reference_quad(
            frames,
            panel_cfg,
        )
        if reference_quad is None:
            raise RuntimeError(
                "整批影像都找不到面板，請先確認面板四角設定"
            )
        print(
            "使用 burst 共用面板座標，成功定位 {}/{} 張。".format(
                valid_quad_count,
                len(frames),
            )
        )
        print(
            "reference_quad={}".format(
                reference_quad.tolist()
            )
        )

    saved = 0
    skipped = 0

    for index, frame in enumerate(frames):
        captured_at = datetime.datetime.now().isoformat()

        if args.per_frame_panel:
            quad, mode, score, details = locate_panel(
                frame,
                panel_cfg,
            )
            _ = mode
            _ = score
            _ = details
            if quad is None:
                print(
                    "第 {} 張：找不到面板".format(index)
                )
                skipped += 1
                continue
        else:
            quad = reference_quad

        panel, matrix = warp_panel(
            frame,
            quad,
            width=int(panel_cfg.get("width", 900)),
            height=int(panel_cfg.get("height", 650)),
        )
        _ = matrix

        if args.save_panels:
            panel_dir = os.path.join(
                args.dataset,
                "panels",
            )
            ensure_dir(panel_dir)
            cv2.imwrite(
                os.path.join(
                    panel_dir,
                    "{}_{:03d}.jpg".format(
                        session_id,
                        index,
                    ),
                ),
                panel,
            )

        for field_name, label_info in labels.items():
            value_text, digits = label_info
            rect = field_rois[field_name]["rect"]
            crop = crop_rect(
                panel,
                rect,
                margin_ratio=args.roi_margin,
            )

            # Quality is measured on the actual field crop, not the
            # mostly blank full panel.
            metrics = quality_metrics(crop)
            blur_value = float(metrics.get("blur", 0.0))
            glare_value = float(
                metrics.get("glare_ratio", 0.0)
            )

            if glare_value > args.max_glare:
                print(
                    "第 {} 張 {}：反光過多 {:.4f}，跳過".format(
                        index,
                        field_name,
                        glare_value,
                    )
                )
                skipped += 1
                continue

            if blur_value < args.min_blur:
                print(
                    "第 {} 張 {}：清晰度 {:.4f} 低於 {:.4f}，跳過".format(
                        index,
                        field_name,
                        blur_value,
                        args.min_blur,
                    )
                )
                skipped += 1
                continue

            image_dir = os.path.join(
                args.dataset,
                "images",
                field_name,
            )
            ensure_dir(image_dir)

            filename = "{}_{:03d}.jpg".format(
                session_id,
                index,
            )
            relative_path = os.path.join(
                "images",
                field_name,
                filename,
            ).replace("\\", "/")
            absolute_path = os.path.join(
                args.dataset,
                relative_path,
            )

            if not cv2.imwrite(absolute_path, crop):
                print(
                    "無法寫入 {}".format(absolute_path)
                )
                skipped += 1
                continue

            row = {
                "image": relative_path,
                "field": field_name,
                "session_id": session_id,
                "captured_at": captured_at,
                "value_text": value_text,
                "d1": digits[0],
                "d2": digits[1],
                "d3": digits[2],
                "d4": digits[3],
                "blur": metrics.get("blur", ""),
                "glare_ratio": metrics.get(
                    "glare_ratio",
                    "",
                ),
                "dark_ratio": metrics.get(
                    "dark_ratio",
                    "",
                ),
            }
            append_row(csv_path, row)
            saved += 1

            print(
                "已保存 {}={} blur={:.4f} glare={:.4f}：{}".format(
                    field_name,
                    value_text,
                    blur_value,
                    glare_value,
                    relative_path,
                )
            )

    print("")
    print("session_id={}".format(session_id))
    print(
        "已保存 {} 個欄位樣本，跳過 {} 次。".format(
            saved,
            skipped,
        )
    )
    print("標註檔：{}".format(csv_path))


if __name__ == "__main__":
    main()
