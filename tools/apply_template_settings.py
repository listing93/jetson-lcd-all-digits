# -*- coding: utf-8 -*-
from __future__ import print_function

import argparse
import datetime
import json
import os
import shutil


def main():
    parser = argparse.ArgumentParser(
        description="啟用 lower_4 的真實模板複核"
    )
    parser.add_argument(
        "--config", default="config/layout.local.json"
    )
    args = parser.parse_args()

    if not os.path.isfile(args.config):
        raise RuntimeError("找不到設定檔：{}".format(args.config))

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = args.config + ".before_template_" + stamp + ".bak"
    shutil.copy2(args.config, backup)

    with open(args.config, "r") as handle:
        config = json.load(handle)

    recognition = config.setdefault("recognition", {})
    recognition["template_matching_enabled"] = True
    recognition["template_root"] = "templates"
    recognition["template_slots"] = ["lower_4"]
    recognition["template_top_k"] = 3
    recognition["template_min_score"] = 0.66
    recognition["template_min_margin"] = 0.025

    with open(args.config, "w") as handle:
        json.dump(
            config,
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print("已啟用 lower_4 真實模板複核。")
    print("只處理 1/7 與 6/8 混淆，不會改動其他數字。")
    print("模板位置：templates/lower_4/<數字>/")
    print("設定備份：{}".format(backup))


if __name__ == "__main__":
    main()
