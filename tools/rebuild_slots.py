#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import print_function

import argparse
import json
import os
import shutil

import cv2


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
            cv2.putText(
                output,
                slot.get("name", "slot"),
                (x + 2, y + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                color,
                1,
            )
    for indicator in config.get("indicators", []):
        rect = indicator.get("rect")
        if rect and len(rect) == 4:
            x, y, w, h = [int(value) for value in rect]
            cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 255), 2)
    return output


def main():
    parser = argparse.ArgumentParser(
        description="使用新版比例重建數字格，不必重新點四角與三個欄位"
    )
    parser.add_argument("--config", default="config/layout.local.json")
    parser.add_argument("--template", default="config/layout.example.json")
    parser.add_argument("--panel", default="calibration_panel.jpg")
    args = parser.parse_args()

    if not os.path.exists(args.config):
        raise RuntimeError("找不到 {}".format(args.config))
    if not os.path.exists(args.template):
        raise RuntimeError("找不到 {}".format(args.template))

    with open(args.config, "r") as handle:
        local = json.load(handle)
    with open(args.template, "r") as handle:
        template = json.load(handle)

    template_fields = {
        field.get("name"): field
        for field in template.get("fields", [])
    }

    for field in local.get("fields", []):
        source = template_fields.get(field.get("name"))
        if not source:
            continue
        field["slot_ratios"] = source.get("slot_ratios", [])
        generated = slots_from_ratios(
            field.get("rect", [0, 0, 0, 0]),
            field.get("slot_ratios", []),
        )
        slots = field.get("slots", [])
        if len(generated) != len(slots):
            raise RuntimeError(
                "{} 的 slots 數量不一致".format(field.get("name"))
            )
        for slot, rect in zip(slots, generated):
            slot["rect"] = rect

    local_recognition = local.setdefault("recognition", {})
    template_recognition = template.get("recognition", {})
    for key in (
        "segment_activation_threshold",
        "digit_polarity",
        "min_digit_confidence",
        "roi_search_enabled",
        "roi_search_trigger_confidence",
        "roi_search_shift_x_ratio",
        "roi_search_shift_y_ratio",
        "roi_search_expand_ratio",
    ):
        if key in template_recognition:
            local_recognition[key] = template_recognition[key]

    backup = args.config + ".before_digit_fix.bak"
    shutil.copy2(args.config, backup)
    with open(args.config, "w") as handle:
        json.dump(local, handle, ensure_ascii=False, indent=2)

    print("已備份舊設定：{}".format(backup))
    print("已更新數字格：{}".format(args.config))

    panel = cv2.imread(args.panel)
    if panel is not None:
        preview = draw_preview(panel, local)
        output_path = "calibration_layout_preview_fixed.jpg"
        cv2.imwrite(output_path, preview)
        print("已產生預覽：{}".format(output_path))
    else:
        print("找不到 {}，略過預覽圖。".format(args.panel))


if __name__ == "__main__":
    main()
