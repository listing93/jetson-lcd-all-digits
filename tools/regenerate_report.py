#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import print_function

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.report import generate_report


def _latest_session(root):
    if not os.path.isdir(root):
        return None
    candidates = []
    for name in os.listdir(root):
        path = os.path.join(root, name)
        if name.startswith("session_") and os.path.isdir(path):
            candidates.append(path)
    if not candidates:
        return None
    candidates.sort(key=os.path.getmtime, reverse=True)
    return candidates[0]


def parse_args():
    parser = argparse.ArgumentParser(description="重新產生 LCD 監控 HTML 報告與時間線性圖")
    parser.add_argument("--session", help="Session 資料夾，例如 output/sessions/session_20260715_140000")
    return parser.parse_args()


def main():
    args = parse_args()
    session_dir = args.session or _latest_session(os.path.join("output", "sessions"))
    if not session_dir:
        print("找不到監控 Session。")
        return 2

    csv_path = os.path.join(session_dir, "readings.csv")
    report_dir = os.path.join(session_dir, "report")
    result = generate_report(csv_path=csv_path, output_dir=report_dir)
    print("報告已重新產生：")
    print("  HTML:", result["html"])
    print("  TXT :", result["text"])
    print("  JSON:", result["json"])
    print("  時間線性資料:", result["time_json"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
