# -*- coding: utf-8 -*-
from __future__ import print_function

import argparse
import os


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def count_images(folder):
    if not os.path.isdir(folder):
        return 0
    return sum(
        1 for name in os.listdir(folder)
        if name.lower().endswith(IMAGE_EXTENSIONS)
    )


def main():
    parser = argparse.ArgumentParser(description="檢查模板庫各 slot／數字的圖片數量")
    parser.add_argument("--root", default="templates")
    args = parser.parse_args()

    if not os.path.isdir(args.root):
        print("找不到模板資料夾：{}".format(args.root))
        raise SystemExit(1)

    total = 0
    for slot_name in sorted(os.listdir(args.root)):
        slot_path = os.path.join(args.root, slot_name)
        if not os.path.isdir(slot_path):
            continue
        print("\n[{}]".format(slot_name))
        found = False
        for label in sorted(os.listdir(slot_path)):
            label_path = os.path.join(slot_path, label)
            if not os.path.isdir(label_path):
                continue
            count = count_images(label_path)
            total += count
            found = True
            print("  {:>5}: {} 張".format(label, count))
        if not found:
            print("  尚無分類資料")

    print("\n總計：{} 張模板".format(total))


if __name__ == "__main__":
    main()
