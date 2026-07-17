# -*- coding: utf-8 -*-
from __future__ import print_function

import argparse
import datetime
import json
import os
import sys

import cv2

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.camera import USBCamera
from src.pipeline import process_frame
from src.reader import crop_rect


def load_config(path):
    with open(path, "r") as handle:
        return json.load(handle)


def find_slots(config):
    output = {}
    for field in config.get("fields", []):
        field_name = field.get("name", "field")
        for slot in field.get("slots", []):
            slot_name = slot.get("name")
            rect = slot.get("rect")
            if slot_name and rect and len(rect) == 4:
                output[slot_name] = {
                    "field": field_name,
                    "rect": rect,
                }
    return output


def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path)


def main():
    parser = argparse.ArgumentParser(
        description="從整個 Camera 畫面自動拉正面板並裁切指定數字 ROI，建立模板庫。"
    )
    parser.add_argument("--config", default="config/layout.local.json")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--burst-fps", type=float, default=3.0)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--slot", help="例如 lower_4、humidity_ones")
    parser.add_argument("--label", help="例如 8、7、1、6、blank")
    parser.add_argument("--all-slots", action="store_true",
                        help="裁切所有數字槽到 template_staging，之後再人工分類")
    parser.add_argument("--out", default="templates")
    parser.add_argument("--staging-out", default="template_staging")
    parser.add_argument("--save-panels", action="store_true")
    args = parser.parse_args()

    if not args.all_slots and not args.slot:
        parser.error("請指定 --slot，或使用 --all-slots")

    if args.label and not args.slot:
        parser.error("--label 必須搭配 --slot 使用")

    config = load_config(args.config)
    slots = find_slots(config)

    if args.slot and args.slot not in slots:
        print("找不到 slot：{}".format(args.slot))
        print("目前可用：")
        for name in sorted(slots.keys()):
            print("  {}".format(name))
        raise SystemExit(2)

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.all_slots:
        selected = sorted(slots.keys())
    else:
        selected = [args.slot]

    with USBCamera(
        device=args.device,
        width=args.width,
        height=args.height,
        fps=args.fps,
    ) as camera:
        camera.warmup()
        frames = camera.burst(args.count, args.burst_fps)

    saved = 0
    skipped = 0

    for frame_index, frame in enumerate(frames):
        result = process_frame(frame, config)
        panel = result.get("panel")
        if panel is None:
            print("第 {} 張：找不到面板，跳過".format(frame_index))
            skipped += 1
            continue

        if args.save_panels:
            panel_dir = os.path.join(args.staging_out, "_panels")
            ensure_dir(panel_dir)
            cv2.imwrite(
                os.path.join(panel_dir, "{}_{:03d}.jpg".format(stamp, frame_index)),
                panel,
            )

        for slot_name in selected:
            info = slots[slot_name]
            crop = crop_rect(panel, info["rect"])
            if crop is None or crop.size == 0:
                print("第 {} 張 {}：裁切失敗".format(frame_index, slot_name))
                skipped += 1
                continue

            if args.all_slots or args.label is None:
                folder = os.path.join(args.staging_out, slot_name)
            else:
                folder = os.path.join(args.out, slot_name, str(args.label))

            ensure_dir(folder)
            filename = "{}_{:03d}.jpg".format(stamp, frame_index)
            path = os.path.join(folder, filename)
            ok = cv2.imwrite(path, crop)
            if ok:
                saved += 1
                print("已儲存：{}".format(path))
            else:
                skipped += 1
                print("寫入失敗：{}".format(path))

    print("")
    print("完成：儲存 {} 張，跳過 {} 次。".format(saved, skipped))
    if args.all_slots:
        print("請到 {} 內人工分類。".format(args.staging_out))
    elif args.label is not None:
        print("模板位置：{}/{}/{}".format(args.out, args.slot, args.label))


if __name__ == "__main__":
    main()
