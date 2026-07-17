# -*- coding: utf-8 -*-
from __future__ import print_function

import datetime
import json
import os
import shutil

path = "config/layout.local.json"
if not os.path.isfile(path):
    raise RuntimeError("找不到 {}".format(path))

stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
backup = path + ".before_segment_template_" + stamp + ".bak"
shutil.copy2(path, backup)

with open(path, "r") as handle:
    config = json.load(handle)

recognition = config.setdefault("recognition", {})
recognition["template_matching_enabled"] = True
recognition["template_root"] = "templates"
recognition["template_slots"] = ["lower_4"]
recognition["template_labels"] = list(range(10))
recognition["template_top_k"] = 3
recognition["template_segment_top_k"] = 5
recognition["template_segment_min_margin"] = 0.045

with open(path, "w") as handle:
    json.dump(config, handle, ensure_ascii=False, indent=2)

print("已啟用 lower_4 差異線段加權模板複核。")
print("6/8 會重點檢查右上 B 段；1/7 會重點檢查頂部 A 段。")
print("備份：{}".format(backup))
