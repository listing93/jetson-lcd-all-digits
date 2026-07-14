#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import print_function

import argparse
import datetime
import json
import os
import signal
import sys
import time
import cv2

from src.camera import USBCamera
from src.reader import load_config
from src.pipeline import process_frame, aggregate_results
from src.storage import append_jsonl, append_csv, ensure_dir
from src.report import generate_report

RUNNING = True


def stop_handler(signum, frame):
    global RUNNING
    RUNNING = False


def parse_args():
    parser = argparse.ArgumentParser(description="定時擷取 USB Camera 並辨識 LCD")
    parser.add_argument("--config", default="config/layout.local.json")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--camera-fps", type=float, default=10)
    parser.add_argument("--interval", type=float, default=10.0, help="每隔幾秒做一次完整辨識")
    parser.add_argument("--burst", type=int, default=12, help="每次取幾張影像")
    parser.add_argument("--burst-fps", type=float, default=5.0, help="burst 內每秒取幾張")
    parser.add_argument("--retries", type=int, default=2, help="未通過時立即重拍次數")
    parser.add_argument("--save-evidence", action="store_true", help="保存每次成功辨識的圖片")
    parser.add_argument("--save-rejects", action="store_true", help="保存辨識失敗的圖片")
    parser.add_argument("--no-report", action="store_true", help="停止時不要自動產生報告")
    return parser.parse_args()


def make_record(aggregate):
    now = datetime.datetime.now()
    record = {
        "timestamp": now.isoformat(timespec="seconds"),
        "accepted": aggregate.get("accepted", False),
        "reason": aggregate.get("reason"),
        "valid_frames": aggregate.get("valid_frames", 0),
        "total_frames": aggregate.get("total_frames", 0),
    }
    for key, value in aggregate.get("fields", {}).items():
        record[key] = value
        record[key + "_agreement"] = aggregate.get("agreement", {}).get(key)
    for key, value in aggregate.get("indicators", {}).items():
        record[key] = value
    return record


def main():
    args = parse_args()
    if not os.path.exists(args.config):
        print("找不到 {}。請先執行校正工具。".format(args.config))
        return 2
    config = load_config(args.config)
    session_start = datetime.datetime.now().isoformat(timespec="seconds")
    signal.signal(signal.SIGINT, stop_handler)
    signal.signal(signal.SIGTERM, stop_handler)
    ensure_dir("output/evidence")
    ensure_dir("output/rejects")

    with USBCamera(args.device, args.width, args.height, args.camera_fps) as camera:
        camera.warmup()
        print("開始監控。Camera:", camera.info())
        while RUNNING:
            cycle_start = time.time()
            aggregate = None
            best = None
            for attempt in range(args.retries + 1):
                frames = camera.burst(args.burst, args.burst_fps)
                results = [process_frame(frame, config) for frame in frames]
                temporal = config.get("temporal", {})
                aggregate = aggregate_results(
                    results,
                    min_agreement_ratio=float(temporal.get("min_agreement_ratio", 0.60)),
                    min_valid_frames=int(temporal.get("min_valid_frames", 3)),
                )
                best = aggregate.pop("best", None)
                if aggregate.get("accepted"):
                    break
                time.sleep(0.4)

            record = make_record(aggregate)
            print(json.dumps(record, ensure_ascii=False))
            append_jsonl("output/readings.jsonl", record)
            csv_order = ["timestamp", "accepted", "reason"]
            for field in config.get("fields", []):
                csv_order.extend([field["name"], field["name"] + "_agreement"])
            csv_order.extend([item["name"] for item in config.get("indicators", [])])
            csv_order.extend(["valid_frames", "total_frames"])
            append_csv("output/readings.csv", record, csv_order)

            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            if best is not None and best.get("annotated") is not None:
                if record["accepted"] and args.save_evidence:
                    cv2.imwrite(os.path.join("output/evidence", stamp + ".jpg"), best["annotated"])
                elif (not record["accepted"]) and args.save_rejects:
                    cv2.imwrite(os.path.join("output/rejects", stamp + ".jpg"), best["annotated"])

            remaining = float(args.interval) - (time.time() - cycle_start)
            while RUNNING and remaining > 0:
                time.sleep(min(0.2, remaining))
                remaining = float(args.interval) - (time.time() - cycle_start)

    print("監控已停止")
    if not args.no_report:
        try:
            report = generate_report(
                csv_path="output/readings.csv",
                output_dir="output/reports",
                start_time=session_start,
            )
            print("本次監控報告已產生：")
            print("  HTML:", report["html"])
            print("  文字:", report["text"])
            print("  JSON:", report["json"])
            print("  本次紀錄筆數:", report["records"])
        except Exception as exc:
            print("產生報告失敗：{}".format(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
