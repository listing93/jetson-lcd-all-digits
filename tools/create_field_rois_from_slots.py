# -*- coding: utf-8 -*-
from __future__ import print_function

import argparse
import datetime
import json
import os
import shutil


FIELD_MAPPING = {
    "temperature": "temperature_c",
    "time": "lower_display",
    "humidity": "humidity_pct",
}


def union_rects(rects, panel_width, panel_height, margin_ratio):
    xs = [int(round(rect[0])) for rect in rects]
    ys = [int(round(rect[1])) for rect in rects]
    rights = [int(round(rect[0] + rect[2])) for rect in rects]
    bottoms = [int(round(rect[1] + rect[3])) for rect in rects]

    left = min(xs)
    top = min(ys)
    right = max(rights)
    bottom = max(bottoms)

    margin_x = int(round((right - left) * float(margin_ratio)))
    margin_y = int(round((bottom - top) * float(margin_ratio)))

    left = max(0, left - margin_x)
    top = max(0, top - margin_y)
    right = min(int(panel_width), right + margin_x)
    bottom = min(int(panel_height), bottom + margin_y)

    return [left, top, max(1, right - left), max(1, bottom - top)]


def main():
    parser = argparse.ArgumentParser(
        description="由目前逐 digit ROI 自動產生三個欄位 ROI。"
    )
    parser.add_argument("--config", default="config/layout.local.json")
    parser.add_argument("--margin", type=float, default=0.10)
    args = parser.parse_args()

    if not os.path.isfile(args.config):
        raise RuntimeError("找不到設定檔：{}".format(args.config))

    with open(args.config, "r") as handle:
        config = json.load(handle)

    panel_cfg = config.get("panel", {})
    panel_width = int(panel_cfg.get("width", 900))
    panel_height = int(panel_cfg.get("height", 650))

    fields_by_name = {}
    for field in config.get("fields", []):
        fields_by_name[field.get("name")] = field

    field_rois = {}
    for output_name, source_name in FIELD_MAPPING.items():
        source = fields_by_name.get(source_name)
        if not source:
            raise RuntimeError("找不到欄位：{}".format(source_name))

        rects = []
        for slot in source.get("slots", []):
            rect = slot.get("rect")
            if rect and len(rect) == 4:
                rects.append(rect)

        if not rects:
            raise RuntimeError("{} 沒有可用 digit ROI".format(source_name))

        field_rois[output_name] = {
            "rect": union_rects(
                rects,
                panel_width=panel_width,
                panel_height=panel_height,
                margin_ratio=args.margin,
            ),
            "source": "union_of_digit_slots",
        }

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = args.config + ".before_field_rois_" + stamp + ".bak"
    shutil.copy2(args.config, backup)

    config["field_rois"] = field_rois
    with open(args.config, "w") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)

    print("已建立欄位 ROI：")
    for name in ("temperature", "time", "humidity"):
        print("  {}: {}".format(name, field_rois[name]["rect"]))
    print("設定備份：{}".format(backup))


if __name__ == "__main__":
    main()
