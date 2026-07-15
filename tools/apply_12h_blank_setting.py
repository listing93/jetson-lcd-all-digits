#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import print_function

import argparse
import json
import os
import shutil
import time


def main():
    parser = argparse.ArgumentParser(
        description="將既有 layout.local.json 更新成只辨識時間的設定"
    )
    parser.add_argument("--config", default="config/layout.local.json")
    args = parser.parse_args()

    if not os.path.exists(args.config):
        print("找不到 {}，請先完成校正。".format(args.config))
        return 2

    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = args.config + ".before_time_only_{}.bak".format(stamp)
    shutil.copy2(args.config, backup)

    with open(args.config, "r") as handle:
        config = json.load(handle)

    # Remove stale allow_blank flags from every slot first.  Only the first
    # hour slot may be blank on this 12-hour clock.
    for field in config.get("fields", []):
        for slot in field.get("slots", []):
            slot.pop("allow_blank", None)

        if field.get("name") == "lower_display":
            field["display_mode"] = "time_only"
            field["clock_format"] = "12h"
            field["suppress_leading_zero"] = True
            field["coerce_invalid_leading_digit_to_blank"] = True
            field["leading_slot_active_min_raw_contrast"] = 0.46
            field["blank_as_zero_indices"] = [0]
            slots = field.get("slots", [])
            if slots:
                slots[0]["allow_blank"] = True
            field.pop("date_order", None)

    temporal = config.setdefault("temporal", {})
    temporal["require_both_time_and_date"] = False

    recognition = config.setdefault("recognition", {})
    recognition["manual_slots_lock"] = True
    recognition["roi_search_enabled"] = False
    recognition["decoder_profile"] = "ghost_resistant_v2"
    recognition["blank_detection_enabled"] = True
    recognition["blank_max_raw_contrast"] = 0.38
    recognition["blank_min_confidence"] = 0.50

    for indicator in config.get("indicators", []):
        if indicator.get("name") == "lower_colon":
            indicator["informational_only"] = True
            indicator["contrast_threshold"] = float(
                indicator.get("contrast_threshold", 0.18)
            )
            indicator.pop("on_threshold", None)

    with open(args.config, "w") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print("已更新：{}".format(args.config))
    print("備份：{}".format(backup))
    print("左下欄位已改為 12 小時制；只有第一個時間格允許空白。")
    print("溫度與濕度的十位數已強制設為不可空白。")
    print("例如空白、3、5、8 會輸出 3:58；冒號亮滅只作為資訊。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
