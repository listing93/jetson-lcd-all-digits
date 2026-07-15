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
    parser.add_argument("--interval", type=float, default=60.0, help="每隔幾秒做一次完整辨識")
    parser.add_argument("--burst", type=int, default=24, help="每次取幾張影像；用多幀投票降低七段數字誤判")
    parser.add_argument("--burst-fps", type=float, default=3.0, help="burst 內每秒取幾張")
    parser.add_argument("--retries", type=int, default=2, help="未通過時立即重拍次數")
    parser.add_argument("--no-report", action="store_true", help="停止時不要自動產生報告")
    parser.add_argument("--no-save-main-image", action="store_true", help="每次監測不保存主要辨識圖片")
    parser.add_argument("--jpeg-quality", type=int, default=85, help="主要圖片 JPEG 品質，1-100")
    return parser.parse_args()


def _json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def make_record(aggregate, image_path=None):
    now = datetime.datetime.now()
    breakdown = aggregate.get("failure_breakdown", {})
    record = {
        "timestamp": now.isoformat(timespec="seconds"),
        "accepted": aggregate.get("accepted", False),
        "reference_only": aggregate.get("reference_only", False),
        "reason": aggregate.get("reason"),
        "reason_summary": aggregate.get("reason_summary"),
        "reason_details": _json_text(aggregate.get("reason_details", [])),
        "confidence_score": aggregate.get("confidence_score", 0.0),
        "confidence_level": aggregate.get("confidence_level", "低"),
        "score_components": _json_text(aggregate.get("score_components", {})),
        "valid_frames": aggregate.get("valid_frames", 0),
        "readable_frames": aggregate.get("readable_frames", 0),
        "quality_pass_frames": aggregate.get("quality_pass_frames", 0),
        "total_frames": aggregate.get("total_frames", 0),
        "panel_not_found_frames": breakdown.get("panel_not_found_frames", 0),
        "blur_failed_frames": breakdown.get("blur_failed_frames", 0),
        "glare_failed_frames": breakdown.get("glare_failed_frames", 0),
        "dark_failed_frames": breakdown.get("dark_failed_frames", 0),
        "digit_failed_frames": breakdown.get("digit_failed_frames", 0),
        "transition_frames": aggregate.get("transition_frames", 0),
        "colon_on_frames": aggregate.get("colon_on_frames", 0),
        "colon_off_frames": aggregate.get("colon_off_frames", 0),
        "lower_mode_counts": _json_text(aggregate.get("lower_mode_counts", {})),
        "registration_frames": breakdown.get("registration_frames", 0),
        "auto_frames": breakdown.get("auto_frames", 0),
        "fallback_frames": breakdown.get("fallback_frames", 0),
        "marker_frames": breakdown.get("marker_frames", 0),
        "field_failures": _json_text(breakdown.get("field_failures", {})),
        "low_agreement_fields": _json_text(breakdown.get("low_agreement_fields", [])),
        "image_path": image_path,
    }
    for key, value in aggregate.get("fields", {}).items():
        record[key] = value
        record[key + "_agreement"] = aggregate.get("agreement", {}).get(key)
    for key, value in aggregate.get("indicators", {}).items():
        record[key] = value
    return record


def _save_best_image(best, path, jpeg_quality=85):
    if best is None:
        return None
    image = best.get("annotated")
    if image is None:
        image = best.get("panel")
    if image is None:
        image = best.get("frame")
    if image is None:
        return None
    quality = max(1, min(100, int(jpeg_quality)))
    ok = cv2.imwrite(path, image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return os.path.abspath(path) if ok else None


def main():
    args = parse_args()
    if not os.path.exists(args.config):
        print("找不到 {}。請先執行校正工具。".format(args.config))
        return 2

    config = load_config(args.config)
    session_start_dt = datetime.datetime.now()
    session_start = session_start_dt.isoformat(timespec="seconds")
    session_stamp = session_start_dt.strftime("%Y%m%d_%H%M%S")
    session_dir = os.path.join("output", "sessions", "session_{}".format(session_stamp))
    image_dir = os.path.join(session_dir, "images")
    csv_path = os.path.join(session_dir, "readings.csv")
    jsonl_path = os.path.join(session_dir, "readings.jsonl")
    report_dir = os.path.join(session_dir, "report")

    ensure_dir(session_dir)
    ensure_dir(image_dir)
    signal.signal(signal.SIGINT, stop_handler)
    signal.signal(signal.SIGTERM, stop_handler)

    print("本次監控資料夾：{}".format(os.path.abspath(session_dir)))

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
                    config=config,
                )
                best = aggregate.pop("best", None)
                if aggregate.get("accepted"):
                    break
                time.sleep(0.4)

            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            image_path = None
            if not args.no_save_main_image:
                image_path = _save_best_image(
                    best,
                    os.path.join(image_dir, stamp + ".jpg"),
                    jpeg_quality=args.jpeg_quality,
                )

            record = make_record(aggregate, image_path=image_path)
            print(json.dumps(record, ensure_ascii=False))
            append_jsonl(jsonl_path, record)

            csv_order = [
                "timestamp", "accepted", "reference_only", "reason",
                "reason_summary", "reason_details",
                "confidence_score", "confidence_level", "score_components",
            ]
            for field in config.get("fields", []):
                csv_order.extend([field["name"], field["name"] + "_agreement"])
            csv_order.extend([
                "panel_time", "panel_time_agreement",
            ])
            csv_order.extend([item["name"] for item in config.get("indicators", [])])
            csv_order.extend([
                "valid_frames", "readable_frames", "quality_pass_frames", "total_frames",
                "panel_not_found_frames", "blur_failed_frames", "glare_failed_frames",
                "dark_failed_frames", "digit_failed_frames",
                "transition_frames", "colon_on_frames", "colon_off_frames",
                "lower_mode_counts",
                "registration_frames", "auto_frames", "fallback_frames", "marker_frames",
                "field_failures", "low_agreement_fields", "image_path",
            ])
            append_csv(csv_path, record, csv_order)

            remaining = float(args.interval) - (time.time() - cycle_start)
            while RUNNING and remaining > 0:
                time.sleep(min(0.2, remaining))
                remaining = float(args.interval) - (time.time() - cycle_start)

    print("監控已停止")
    if not args.no_report:
        try:
            report = generate_report(
                csv_path=csv_path,
                output_dir=report_dir,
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
