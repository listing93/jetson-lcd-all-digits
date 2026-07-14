# -*- coding: utf-8 -*-
from __future__ import print_function

import json
import cv2
import numpy as np

from .sevenseg import decode_digit


def load_config(path):
    with open(path, "r") as handle:
        return json.load(handle)


def crop_rect(image, rect):
    x, y, w, h = [int(v) for v in rect]
    height, width = image.shape[:2]
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = max(1, min(w, width - x))
    h = max(1, min(h, height - y))
    return image[y:y + h, x:x + w]


def _valid_rect(rect):
    return rect is not None and len(rect) == 4 and int(rect[2]) > 0 and int(rect[3]) > 0


def read_field(panel, field, recognition):
    digits = []
    confidences = []
    debug = []
    threshold = float(recognition.get("segment_activation_threshold", 0.20))
    min_conf = float(recognition.get("min_digit_confidence", 0.45))

    for slot in field.get("slots", []):
        rect = slot.get("rect")
        if not _valid_rect(rect):
            return {"valid": False, "value": None, "confidence": 0.0, "error": "尚未校正 {}".format(slot.get("name", "slot"))}
        crop = crop_rect(panel, rect)
        result = decode_digit(crop, activation_threshold=threshold)
        digit_value = result.get("digit")
        if digit_value == "blank" and not bool(slot.get("allow_blank", False)):
            return {"valid": False, "value": None, "confidence": float(result.get("confidence", 0.0)), "error": "{} 不允許空白".format(slot.get("name", "slot"))}
        digits.append(digit_value)
        confidences.append(float(result.get("confidence", 0.0)))
        debug.append({
            "slot": slot.get("name"),
            "rect": rect,
            "digit": result.get("digit"),
            "confidence": result.get("confidence", 0.0),
            "scores": result.get("scores", []),
            "bits": list(result.get("bits", [])),
            "hamming": result.get("hamming"),
        })

    if any(value is None for value in digits):
        return {"valid": False, "value": None, "confidence": 0.0, "digits": digits, "debug": debug, "error": "有字元無法辨識"}

    confidence = float(min(confidences)) if confidences else 0.0
    if confidence < min_conf:
        return {"valid": False, "value": None, "confidence": confidence, "digits": digits, "debug": debug, "error": "字元信心不足"}

    kind = field.get("kind", "integer")
    raw_text = "".join("" if value == "blank" else str(value) for value in digits)
    text = raw_text
    if kind == "time" and len(digits) == 4:
        # 時鐘第一格常在 0–9 點時留白，視為前導 0。
        text = "".join("0" if (index == 0 and value == "blank") else ("" if value == "blank" else str(value)) for index, value in enumerate(digits))
    elif kind in ("number", "integer"):
        text = raw_text.lstrip()
    value = None
    try:
        if not text:
            raise ValueError("blank field")
        if kind == "time":
            if len(text) != 4:
                raise ValueError("time needs 4 digits")
            hour, minute = int(text[:2]), int(text[2:])
            if not (0 <= hour <= 23 and 0 <= minute <= 59):
                raise ValueError("invalid time")
            value = "{:02d}:{:02d}".format(hour, minute)
        elif kind == "number":
            decimal_places = int(field.get("decimal_places", 0))
            number = int(text)
            value = float(number) / (10 ** decimal_places)
        else:
            value = int(text)
    except (TypeError, ValueError):
        return {"valid": False, "value": None, "confidence": confidence, "digits": digits, "debug": debug, "error": "欄位格式或範圍錯誤"}

    if isinstance(value, (int, float)):
        if "valid_min" in field and value < float(field["valid_min"]):
            return {"valid": False, "value": value, "confidence": confidence, "digits": digits, "debug": debug, "error": "低於合理範圍"}
        if "valid_max" in field and value > float(field["valid_max"]):
            return {"valid": False, "value": value, "confidence": confidence, "digits": digits, "debug": debug, "error": "高於合理範圍"}

    return {"valid": True, "value": value, "confidence": confidence, "digits": digits, "debug": debug}


def read_indicator(panel, indicator):
    rect = indicator.get("rect")
    if not _valid_rect(rect):
        return {"valid": False, "on": None, "occupancy": 0.0, "error": "尚未校正"}
    crop = crop_rect(panel, rect)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    occupancy = float(np.mean(binary > 0))
    threshold = float(indicator.get("on_threshold", 0.18))
    return {"valid": True, "on": bool(occupancy >= threshold), "occupancy": occupancy}


def read_panel(panel, config):
    recognition = config.get("recognition", {})
    fields = {}
    for field in config.get("fields", []):
        fields[field["name"]] = read_field(panel, field, recognition)

    indicators = {}
    for indicator in config.get("indicators", []):
        indicators[indicator["name"]] = read_indicator(panel, indicator)

    valid = all(item.get("valid", False) for item in fields.values())
    confidences = [item.get("confidence", 0.0) for item in fields.values()]
    confidence = float(min(confidences)) if confidences else 0.0
    return {
        "valid": valid,
        "confidence": confidence,
        "fields": fields,
        "indicators": indicators,
    }


def annotate_panel(panel, config, reading):
    output = panel.copy()
    for field in config.get("fields", []):
        name = field["name"]
        result = reading.get("fields", {}).get(name, {})
        color = (0, 200, 0) if result.get("valid") else (0, 0, 255)
        for slot in field.get("slots", []):
            rect = slot.get("rect")
            if not _valid_rect(rect):
                continue
            x, y, w, h = [int(v) for v in rect]
            cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
        slots = field.get("slots", [])
        if slots and _valid_rect(slots[0].get("rect")):
            x, y, _, _ = [int(v) for v in slots[0]["rect"]]
            label = "{}={}".format(name, result.get("value"))
            cv2.putText(output, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    for indicator in config.get("indicators", []):
        result = reading.get("indicators", {}).get(indicator["name"], {})
        rect = indicator.get("rect")
        if not _valid_rect(rect):
            continue
        x, y, w, h = [int(v) for v in rect]
        color = (255, 180, 0) if result.get("on") else (120, 120, 120)
        cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
        cv2.putText(output, indicator["name"], (x, max(20, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return output
