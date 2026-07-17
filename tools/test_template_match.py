# -*- coding: utf-8 -*-
from __future__ import print_function

import argparse
import json
import os
import sys

import cv2

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.template_digit import compare_template_pair


def main():
    parser = argparse.ArgumentParser(
        description="測試一張 ROI 與 lower_4 真實模板的相似度"
    )
    parser.add_argument("image")
    parser.add_argument("--slot", default="lower_4")
    parser.add_argument(
        "--pair",
        nargs=2,
        type=int,
        default=[6, 8],
    )
    parser.add_argument("--root", default="templates")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise RuntimeError("無法讀取圖片：{}".format(args.image))

    result = compare_template_pair(
        image,
        template_root=args.root,
        slot_name=args.slot,
        labels=args.pair,
        top_k=3,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
