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
    return (
        rect is not None
        and len(rect) == 4
        and int(rect[2]) > 0
        and int(rect[3]) > 0
    )


def _clamp_rect(rect, image_shape):
    x, y, w, h = [int(round(v)) for v in rect]
    height, width = image_shape[:2]
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = max(1, min(w, width - x))
    h = max(1, min(h, height - y))
    return [x, y, w, h]


def _candidate_rects(rect, image_shape, recognition):
    base = _clamp_rect(rect, image_shape)
    candidates = [base]
    # Manual per-digit calibration should be treated as authoritative.
    # Automatic ROI shifting can turn a correctly framed 7 into 3 or 6 into 5.
    if bool(recognition.get("manual_slots_lock", True)):
        return candidates
    if not bool(recognition.get("roi_search_enabled", False)):
        return candidates

    x, y, w, h = base
    shift_x = max(1, int(round(w * float(
        recognition.get("roi_search_shift_x_ratio", 0.035)
    ))))
    shift_y = max(1, int(round(h * float(
        recognition.get("roi_search_shift_y_ratio", 0.025)
    ))))
    expand = max(1, int(round(min(w, h) * float(
        recognition.get("roi_search_expand_ratio", 0.035)
    ))))

    variants = [
        [x - shift_x, y, w, h],
        [x + shift_x, y, w, h],
        [x, y - shift_y, w, h],
        [x, y + shift_y, w, h],
        [x - expand, y - expand, w + 2 * expand, h + 2 * expand],
        [x + expand, y + expand, max(1, w - 2 * expand), max(1, h - 2 * expand)],
    ]
    seen = set(tuple(base))
    for variant in variants:
        clamped = _clamp_rect(variant, image_shape)
        key = tuple(clamped)
        if key not in seen:
            candidates.append(clamped)
            seen.add(key)
    return candidates


def _decode_slot(panel, rect, recognition):
    threshold = float(recognition.get("segment_activation_threshold", 0.15))
    polarity = recognition.get("digit_polarity", "dark_on_light")
    trigger = float(recognition.get("roi_search_trigger_confidence", 0.68))

    base_rect = _clamp_rect(rect, panel.shape)
    base = decode_digit(
        crop_rect(panel, base_rect),
        activation_threshold=threshold,
        polarity=polarity,
    )
    base["selected_rect"] = base_rect
    if float(base.get("confidence", 0.0)) >= trigger:
        return base

    best = base
    for candidate_rect in _candidate_rects(rect, panel.shape, recognition)[1:]:
        result = decode_digit(
            crop_rect(panel, candidate_rect),
            activation_threshold=threshold,
            polarity=polarity,
        )
        result["selected_rect"] = candidate_rect
        current_score = (
            float(result.get("confidence", 0.0)),
            -int(result.get("hamming", 99) or 99),
        )
        best_score = (
            float(best.get("confidence", 0.0)),
            -int(best.get("hamming", 99) or 99),
        )
        if current_score > best_score:
            best = result
    return best


def _normalize_raw_digits(digits, blank_as_zero_indices):
    output = []
    zero_indices = set(int(value) for value in blank_as_zero_indices)
    for index, value in enumerate(digits):
        if value == "blank":
            output.append("0" if index in zero_indices else "")
        else:
            output.append(str(value))
    return "".join(output)


def read_field(panel, field, recognition):
    digits = []
    confidences = []
    debug = []
    min_conf = float(recognition.get("min_digit_confidence", 0.42))

    for slot in field.get("slots", []):
        rect = slot.get("rect")
        if not _valid_rect(rect):
            return {
                "valid": False,
                "value": None,
                "confidence": 0.0,
                "error": "尚未校正 {}".format(slot.get("name", "slot")),
            }

        result = _decode_slot(panel, rect, recognition)
        digit_value = result.get("digit")
        if digit_value == "blank" and not bool(slot.get("allow_blank", False)):
            return {
                "valid": False,
                "value": None,
                "confidence": float(result.get("confidence", 0.0)),
                "error": "{} 不允許空白".format(slot.get("name", "slot")),
                "digits": digits + [digit_value],
                "debug": debug,
            }

        digits.append(digit_value)
        confidences.append(float(result.get("confidence", 0.0)))
        debug.append({
            "slot": slot.get("name"),
            "rect": rect,
            "selected_rect": result.get("selected_rect", rect),
            "digit": result.get("digit"),
            "confidence": result.get("confidence", 0.0),
            "scores": result.get("scores", []),
            "bits": list(result.get("bits", [])),
            "hamming": result.get("hamming"),
            "runner_up": result.get("runner_up"),
            "raw_winner": result.get("raw_winner"),
            "pairwise_override": result.get("pairwise_override"),
            "pairwise_adjusted": result.get("pairwise_adjusted", False),
        })

    if any(value is None for value in digits):
        return {
            "valid": False,
            "value": None,
            "confidence": 0.0,
            "digits": digits,
            "debug": debug,
            "error": "有字元無法辨識",
        }

    confidence = float(min(confidences)) if confidences else 0.0
    if confidence < min_conf:
        return {
            "valid": False,
            "value": None,
            "confidence": confidence,
            "digits": digits,
            "debug": debug,
            "error": "字元信心不足",
        }

    kind = field.get("kind", "integer")
    raw_text = _normalize_raw_digits(
        digits,
        field.get("blank_as_zero_indices", []),
    )

    if kind in ("number", "integer"):
        raw_text = raw_text.lstrip()

    try:
        if not raw_text:
            raise ValueError("blank field")

        if kind == "digits4":
            if len(raw_text) != 4 or not raw_text.isdigit():
                raise ValueError("digits4 needs four digits")
            value = raw_text
        elif kind == "number":
            decimal_places = int(field.get("decimal_places", 0))
            value = float(int(raw_text)) / float(10 ** decimal_places)
        else:
            value = int(raw_text)
    except (TypeError, ValueError):
        return {
            "valid": False,
            "value": None,
            "confidence": confidence,
            "digits": digits,
            "debug": debug,
            "error": "欄位格式或範圍錯誤",
        }

    if isinstance(value, (int, float)):
        if "valid_min" in field and value < float(field["valid_min"]):
            return {
                "valid": False,
                "value": value,
                "confidence": confidence,
                "digits": digits,
                "debug": debug,
                "error": "低於合理範圍",
            }
        if "valid_max" in field and value > float(field["valid_max"]):
            return {
                "valid": False,
                "value": value,
                "confidence": confidence,
                "digits": digits,
                "debug": debug,
                "error": "高於合理範圍",
            }

    return {
        "valid": True,
        "value": value,
        "raw": raw_text,
        "confidence": confidence,
        "digits": digits,
        "debug": debug,
    }


def _dot_strength(darkness):
    if darkness.size == 0:
        return 0.0, 0.0
    values = darkness.reshape(-1)
    background = float(np.percentile(values, 50))
    dark_level = float(np.mean(np.sort(values)[int(len(values) * 0.76):]))
    contrast = max(0.0, dark_level - background)
    coverage = float(np.mean(values >= background + 0.16))
    strength = 0.72 * contrast + 0.28 * coverage
    return float(strength), float(coverage)


def read_indicator(panel, indicator):
    rect = indicator.get("rect")
    if not _valid_rect(rect):
        return {
            "valid": False, "on": None, "occupancy": 0.0,
            "error": "尚未校正",
        }
    crop = crop_rect(panel, rect)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    low = float(np.percentile(gray, 3))
    high = float(np.percentile(gray, 96))
    if high - low < 8.0:
        high = low + 8.0
    darkness = (high - gray.astype(np.float32)) / (high - low)
    darkness = np.clip(darkness, 0.0, 1.0)

    height, width = darkness.shape[:2]
    x1 = int(round(width * 0.10))
    x2 = max(x1 + 1, int(round(width * 0.90)))
    middle = max(1, height // 2)
    top = darkness[0:middle, x1:x2]
    bottom = darkness[middle:height, x1:x2]
    top_strength, top_coverage = _dot_strength(top)
    bottom_strength, bottom_coverage = _dot_strength(bottom)

    threshold = float(indicator.get("contrast_threshold", 0.18))
    on = bool(top_strength >= threshold and bottom_strength >= threshold)
    return {
        "valid": True,
        "on": on,
        "occupancy": float((top_coverage + bottom_coverage) * 0.5),
        "top_strength": top_strength,
        "bottom_strength": bottom_strength,
        "threshold": threshold,
        "informational_only": True,
    }

def classify_lower_display(raw, colon_on, date_order="MD", display_mode="time_only"):
    """Classify the four-digit lower display.

    The current thermometer always uses this field as HHMM. The colon is only
    a blinking visual indicator and is never required to accept a valid time.
    ``date_order`` is retained for backward compatibility with old configs.
    """
    result = {
        "raw": raw,
        "mode": "transition",
        "time": None,
        "date": None,
        "valid_time": False,
        "valid_date": False,
        "colon_on": colon_on,
        "display_mode": str(display_mode or "time_only"),
    }
    if raw is None or len(str(raw)) != 4 or not str(raw).isdigit():
        return result

    raw = str(raw)
    first = int(raw[:2])
    second = int(raw[2:])
    valid_time = 0 <= first <= 23 and 0 <= second <= 59
    result["valid_time"] = valid_time
    if valid_time:
        result["time"] = "{:02d}:{:02d}".format(first, second)

    mode = str(display_mode or "time_only").lower()
    if mode in ("time", "time_only", "clock"):
        # The colon blinks. Its ON/OFF state is informational only.
        result["mode"] = "time" if valid_time else "transition"
        return result

    # Legacy rotating time/date mode. Kept only so an older configuration can
    # still be opened, but new calibrations default to time_only.
    order = str(date_order or "MD").upper()
    if order == "DM":
        day, month = first, second
    else:
        month, day = first, second
    valid_date = 1 <= month <= 12 and 1 <= day <= 31
    result["valid_date"] = valid_date
    if valid_date:
        result["date"] = "{:02d}/{:02d}".format(month, day)

    if bool(colon_on) and valid_time:
        result["mode"] = "time"
    elif not bool(colon_on) and valid_date and not valid_time:
        result["mode"] = "date"
    elif not bool(colon_on) and valid_time and not valid_date:
        result["mode"] = "time_no_colon"
    elif not bool(colon_on) and valid_time and valid_date:
        result["mode"] = "ambiguous"
    else:
        result["mode"] = "transition"
    return result

def _field_by_name(config, name):
    for field in config.get("fields", []):
        if field.get("name") == name:
            return field
    return {}


def read_panel(panel, config):
    recognition = config.get("recognition", {})
    fields = {}
    for field in config.get("fields", []):
        fields[field["name"]] = read_field(panel, field, recognition)

    indicators = {}
    for indicator in config.get("indicators", []):
        indicators[indicator["name"]] = read_indicator(panel, indicator)

    lower_field = fields.get("lower_display", {})
    colon = indicators.get("lower_colon", {})
    lower_config = _field_by_name(config, "lower_display")
    lower_display = classify_lower_display(
        lower_field.get("value") if lower_field.get("valid") else None,
        colon.get("on") if colon.get("valid") else None,
        date_order=lower_config.get("date_order", "MD"),
        display_mode=lower_config.get("display_mode", "time_only"),
    )

    valid = all(item.get("valid", False) for item in fields.values())
    confidences = [
        item.get("confidence", 0.0) for item in fields.values()
    ]
    confidence = float(min(confidences)) if confidences else 0.0
    return {
        "valid": valid,
        "confidence": confidence,
        "fields": fields,
        "indicators": indicators,
        "lower_display": lower_display,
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

        rect = field.get("rect")
        if _valid_rect(rect):
            x, y, _, _ = [int(v) for v in rect]
        else:
            slots = field.get("slots", [])
            if not slots or not _valid_rect(slots[0].get("rect")):
                continue
            x, y, _, _ = [int(v) for v in slots[0]["rect"]]

        value = result.get("value")
        if name == "lower_display":
            lower = reading.get("lower_display", {})
            time_value = lower.get("time")
            if time_value:
                label = "panel_time={}".format(time_value)
            else:
                label = "lower={} (invalid time)".format(value)
        else:
            label = "{}={}".format(name, value)
        cv2.putText(
            output,
            label,
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            2,
        )

    for indicator in config.get("indicators", []):
        result = reading.get("indicators", {}).get(indicator["name"], {})
        rect = indicator.get("rect")
        if not _valid_rect(rect):
            continue
        x, y, w, h = [int(v) for v in rect]
        color = (255, 180, 0) if result.get("on") else (120, 120, 120)
        cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            output,
            "{}={}".format(indicator["name"], result.get("on")),
            (x, max(20, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
        )
    return output

def annotate_aggregate_panel(panel, config, aggregate, frame_reading=None):
    """Draw the burst consensus values on the selected representative frame.

    This prevents the saved picture from showing one frame's raw value while
    the report shows the multi-frame majority value.
    """
    output = panel.copy()
    fields = aggregate.get("fields", {}) if aggregate else {}
    agreement = aggregate.get("agreement", {}) if aggregate else {}

    for field in config.get("fields", []):
        name = field.get("name")
        if name == "lower_display":
            value = fields.get("panel_time")
            label_name = "panel_time"
        else:
            value = fields.get(name)
            label_name = name
        available = value is not None
        color = (0, 200, 0) if available else (0, 0, 255)

        first_rect = None
        for slot in field.get("slots", []):
            rect = slot.get("rect")
            if not _valid_rect(rect):
                continue
            if first_rect is None:
                first_rect = rect
            x, y, w, h = [int(v) for v in rect]
            cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)

        rect = field.get("rect") if _valid_rect(field.get("rect")) else first_rect
        if rect is None:
            continue
        x, y, _, _ = [int(v) for v in rect]
        ratio = agreement.get(label_name)
        if ratio is None and name == "lower_display":
            ratio = agreement.get("lower_display")
        if ratio is not None:
            label = "{}={} vote={:.0f}%".format(label_name, value, float(ratio) * 100.0)
        else:
            label = "{}={}".format(label_name, value)
        cv2.putText(
            output, label, (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 2,
        )

    # The colon is allowed to blink. Show its state only as frame metadata.
    for indicator in config.get("indicators", []):
        rect = indicator.get("rect")
        if not _valid_rect(rect):
            continue
        state = None
        if frame_reading:
            state = frame_reading.get("indicators", {}).get(
                indicator.get("name"), {}
            ).get("on")
        x, y, w, h = [int(v) for v in rect]
        color = (255, 180, 0) if state else (120, 120, 120)
        cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
        text = "colon={} (blink ignored)".format(
            "ON" if state else "OFF"
        )
        cv2.putText(
            output, text, (x, max(20, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1,
        )
    return output

