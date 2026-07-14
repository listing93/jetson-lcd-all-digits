# -*- coding: utf-8 -*-
from __future__ import print_function

import csv
import json
import os


def ensure_dir(path):
    if path and not os.path.isdir(path):
        os.makedirs(path)


def append_jsonl(path, record):
    ensure_dir(os.path.dirname(path))
    with open(path, "a") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def append_csv(path, record, field_order):
    ensure_dir(os.path.dirname(path))
    exists = os.path.exists(path)
    with open(path, "a") as handle:
        writer = csv.DictWriter(handle, fieldnames=field_order)
        if not exists:
            writer.writeheader()
        writer.writerow({key: record.get(key) for key in field_order})
