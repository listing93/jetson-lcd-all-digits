# -*- coding: utf-8 -*-
from __future__ import print_function

import argparse
import collections
import csv
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="datasets/field_cnn",
    )
    parser.add_argument(
        "--field",
        default="temperature",
    )
    args = parser.parse_args()

    csv_path = os.path.join(
        args.dataset,
        "labels.csv",
    )

    sessions = collections.Counter()
    values = collections.Counter()
    images = 0
    missing = []

    with open(csv_path, "r") as handle:
        reader = csv.DictReader(handle)

        for row in reader:
            if row.get("field") != args.field:
                continue

            images += 1
            sessions[row.get("session_id", "")] += 1
            values[row.get("value_text", "")] += 1

            path = os.path.join(
                args.dataset,
                row.get("image", ""),
            )
            if not os.path.isfile(path):
                missing.append(path)

    print("field={}".format(args.field))
    print("images={}".format(images))
    print("sessions={}".format(len(sessions)))
    print("unique_values={}".format(len(values)))

    for value, count in values.most_common(20):
        print("{}={}".format(value, count))

    if missing:
        print("missing={}".format(len(missing)))
        raise SystemExit(2)

    if len(sessions) < 3:
        print("Need at least 3 sessions.")
        raise SystemExit(2)

    print("dataset_check=passed")


if __name__ == "__main__":
    main()
