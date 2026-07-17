# -*- coding: utf-8 -*-

FIELD_SPECS = {
    "temperature": {
        "input_size": (64, 160),
        "head_classes": [10, 10, 10],
        "head_names": ["tens", "ones", "tenths"],
    },
    "time": {
        "input_size": (64, 208),
        # hour tens: blank/1, hour ones: 0-9,
        # minute tens: 0-5, minute ones: 0-9
        "head_classes": [2, 10, 6, 10],
        "head_names": [
            "hour_tens",
            "hour_ones",
            "minute_tens",
            "minute_ones",
        ],
    },
    "humidity": {
        "input_size": (64, 112),
        "head_classes": [10, 10],
        "head_names": ["tens", "ones"],
    },
}


def encode_label(field, head_index, value):
    value = str(value)
    if field == "time" and head_index == 0:
        if value == "blank":
            return 0
        if value == "1":
            return 1
        raise ValueError("time d1 只允許 blank 或 1")
    return int(value)


def decode_prediction(field, values):
    if field == "temperature":
        return "{}{}.{}".format(values[0], values[1], values[2])
    if field == "humidity":
        return "{}{}".format(values[0], values[1])
    if field == "time":
        first = "" if int(values[0]) == 0 else "1"
        hour = "{}{}".format(first, values[1])
        return "{}:{:02d}".format(int(hour), int(values[2]) * 10 + int(values[3]))
    raise ValueError("unknown field: {}".format(field))
