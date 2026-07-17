# -*- coding: utf-8 -*-
from __future__ import print_function

import argparse
import collections
import csv
import os


EXPECTED_HEADS = {
    "temperature": 3,
    "time": 4,
    "humidity": 2,
}


def main():
    parser = argparse.ArgumentParser(
        description="檢查欄位級 CNN 資料集、session 數量與各 head 標籤分布。"
    )
    parser.add_argument("--dataset", default="datasets/field_cnn")
    args = parser.parse_args()

    csv_path = os.path.join(args.dataset, "labels.csv")
    if not os.path.isfile(csv_path):
        raise RuntimeError("找不到 {}".format(csv_path))

    rows_by_field = collections.defaultdict(list)
    missing_files = []

    with open(csv_path, "r") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            field = row.get("field")
            rows_by_field[field].append(row)
            path = os.path.join(args.dataset, row.get("image", ""))
            if not os.path.isfile(path):
                missing_files.append(path)

    for field in ("temperature", "time", "humidity"):
        rows = rows_by_field.get(field, [])
        sessions = sorted(set(row.get("session_id") for row in rows))
        print("\n[{}]".format(field))
        print("樣本：{} 張".format(len(rows)))
        print("獨立 session：{} 個".format(len(sessions)))

        head_count = EXPECTED_HEADS[field]
        for head_index in range(head_count):
            key = "d{}".format(head_index + 1)
            counter = collections.Counter(row.get(key) for row in rows)
            print("  {}: {}".format(
                key,
                ", ".join(
                    "{}={}".format(label, count)
                    for label, count in sorted(counter.items())
                ),
            ))

    if missing_files:
        print("\n缺少影像檔：{} 個".format(len(missing_files)))
        for path in missing_files[:20]:
            print("  {}".format(path))
        raise SystemExit(2)

    print("\n影像路徑檢查通過。")
    print("注意：train/val/test 必須以 session 分組，不能把同一 burst 拆開。")


if __name__ == "__main__":
    main()
