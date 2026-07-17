# -*- coding: utf-8 -*-
from __future__ import print_function

import json
import os

import cv2
import numpy as np

from .sevenseg import decode_digit
from .cnn_digit import decode_digit_cnn
from .template_digit import compare_template_labels, compare_discriminative_pair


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


def _decode_one_crop(crop, recognition, allow_blank):
    backend = str(recognition.get("digit_backend", "sevenseg")).lower()
    if backend == "cnn":
        model_path = recognition.get(
            "cnn_model_path", "models/tiny7seg_cnn_weights.npz"
        )
        return decode_digit_cnn(
            crop, model_path=model_path, allow_blank=allow_blank
        )

    threshold = float(recognition.get("segment_activation_threshold", 0.15))
    polarity = recognition.get("digit_polarity", "dark_on_light")
    blank_enabled = bool(recognition.get("blank_detection_enabled", True))
    blank_max_raw = float(recognition.get("blank_max_raw_contrast", 0.38))
    blank_min_conf = float(recognition.get("blank_min_confidence", 0.50))
    return decode_digit(
        crop,
        activation_threshold=threshold,
        polarity=polarity,
        allow_blank=bool(allow_blank and blank_enabled),
        blank_max_raw_contrast=blank_max_raw,
        blank_min_confidence=blank_min_conf,
    )



def _known_confusion_pair(first, second):
    pair = set([first, second])
    return pair == set([1, 7]) or pair == set([6, 8])


def _apply_template_override(crop, result, recognition, slot_name):
    if not bool(recognition.get("template_matching_enabled", False)):
        return result

    enabled_slots = recognition.get("template_slots", ["lower_4"])
    if slot_name not in enabled_slots:
        return result

    template_root = recognition.get("template_root", "templates")
    top_k = int(recognition.get("template_top_k", 3))
    labels = recognition.get(
        "template_labels",
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    )

    match = compare_template_labels(
        crop,
        template_root=template_root,
        slot_name=slot_name,
        labels=labels,
        top_k=top_k,
    )

    original_digit = result.get("digit")
    matched_digit = match.get("digit")

    result["template_checked"] = True
    result["template_labels"] = list(labels)
    result["template_valid"] = bool(match.get("valid", False))
    result["template_result"] = matched_digit
    result["template_score"] = float(match.get("score", 0.0))
    result["template_margin"] = float(match.get("margin", 0.0))
    result["template_best"] = match.get("best_template")
    result["template_details"] = match.get("labels", {})
    result["template_override"] = False

    if not match.get("valid", False):
        result["template_reason"] = match.get("reason")
        return result

    score = float(match.get("score", 0.0))
    margin = float(match.get("margin", 0.0))

    # Lower thresholds are allowed for the two known LCD ambiguities.
    if _known_confusion_pair(original_digit, matched_digit):
        min_score = float(
            recognition.get("template_pair_min_score", 0.66)
        )
        min_margin = float(
            recognition.get("template_pair_min_margin", 0.025)
        )
    else:
        # All other corrections require stronger template evidence.
        min_score = float(
            recognition.get("template_full_min_score", 0.72)
        )
        min_margin = float(
            recognition.get("template_full_min_margin", 0.040)
        )

    if (
        matched_digit is not None
        and matched_digit != original_digit
        and score >= min_score
        and margin >= min_margin
    ):
        result["digit_before_template"] = original_digit
        result["digit"] = int(matched_digit)
        result["confidence_before_template"] = float(
            result.get("confidence", 0.0)
        )
        result["confidence"] = max(
            float(result.get("confidence", 0.0)),
            score,
        )
        result["template_override"] = True
    elif matched_digit == original_digit:
        result["confidence"] = max(
            float(result.get("confidence", 0.0)),
            score,
        )

    # Whole-image similarity is dominated by the six segments shared by
    # 6 and 8. Re-check the one segment that actually separates them.
    current_digit = result.get("digit")
    if current_digit in (6, 8):
        pair = (6, 8)
    elif current_digit in (1, 7):
        pair = (1, 7)
    else:
        pair = None

    if pair is not None:
        discriminative = compare_discriminative_pair(
            crop,
            template_root=template_root,
            slot_name=slot_name,
            labels=pair,
            top_k=int(
                recognition.get(
                    "template_segment_top_k", 5
                )
            ),
        )

        result["segment_template_checked"] = True
        result["segment_template_valid"] = bool(
            discriminative.get("valid", False)
        )
        result["segment_template_result"] =             discriminative.get("digit")
        result["segment_template_margin"] = float(
            discriminative.get("margin", 0.0)
        )
        result["segment_template_feature"] =             discriminative.get("query_feature")
        result["segment_template_details"] =             discriminative.get("labels", {})
        result["segment_template_override"] = False

        segment_margin = float(
            recognition.get("template_segment_min_margin", 0.045)
        )
        segment_digit = discriminative.get("digit")

        if (
            discriminative.get("valid", False)
            and segment_digit in pair
            and segment_digit != result.get("digit")
            and float(discriminative.get("margin", 0.0))
                >= segment_margin
        ):
            if result.get("digit_before_template") is None:
                result["digit_before_template"] = result.get("digit")
            result["digit"] = int(segment_digit)
            result["segment_template_override"] = True
            result["template_override"] = True

    return result


def _decode_slot(panel, rect, recognition, allow_blank=False, slot_name=None):
    trigger = float(recognition.get("roi_search_trigger_confidence", 0.68))
    base_rect = _clamp_rect(rect, panel.shape)
    base_crop = crop_rect(panel, base_rect)
    base = _decode_one_crop(
        base_crop, recognition, allow_blank
    )
    base = _apply_template_override(
        base_crop, base, recognition, slot_name
    )
    base["selected_rect"] = base_rect
    if float(base.get("confidence", 0.0)) >= trigger:
        return base

    best = base
    for candidate_rect in _candidate_rects(rect, panel.shape, recognition)[1:]:
        candidate_crop = crop_rect(panel, candidate_rect)
        result = _decode_one_crop(
            candidate_crop, recognition, allow_blank
        )
        result = _apply_template_override(
            candidate_crop, result, recognition, slot_name
        )
        result["selected_rect"] = candidate_rect
        current_score = float(result.get("confidence", 0.0))
        best_score = float(best.get("confidence", 0.0))
        if current_score > best_score:
            best = result
    return best




def _slot_allows_blank(field, slot, slot_index):
    """Allow blank recognition only for the first slot of the 12-hour clock.

    Older configs may accidentally contain ``allow_blank: true`` on
    temperature or humidity tens digits.  Treating those slots as blank can
    erase real values such as 25.6 C or 56 percent.  The current device only
    needs a blank first slot for 1:00 through 9:59.
    """
    return bool(
        field.get("name") == "lower_display"
        and int(slot_index) == 0
        and slot.get("allow_blank", False)
    )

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

    for slot_index, slot in enumerate(field.get("slots", [])):
        rect = slot.get("rect")
        if not _valid_rect(rect):
            return {
                "valid": False,
                "value": None,
                "confidence": 0.0,
                "error": "尚未校正 {}".format(slot.get("name", "slot")),
            }

        allow_blank = _slot_allows_blank(field, slot, slot_index)
        result = _decode_slot(
            panel, rect, recognition,
            allow_blank=allow_blank,
            slot_name=slot.get("name"),
        )
        digit_value = result.get("digit")
        if digit_value == "blank" and not allow_blank:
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
            "blank_confidence": result.get("blank_confidence", 0.0),
            "blank_max_raw_contrast": result.get("blank_max_raw_contrast"),
            "raw_scores": result.get("raw_scores", []),
            "backend": result.get("backend", recognition.get("digit_backend", "sevenseg")),
            "cnn_margin": result.get("cnn_margin"),
            "cnn_probabilities": result.get("cnn_probabilities", {}),
            "template_checked": result.get("template_checked", False),
            "template_valid": result.get("template_valid", False),
            "template_labels": result.get("template_labels"),
            "template_result": result.get("template_result"),
            "template_score": result.get("template_score"),
            "template_margin": result.get("template_margin"),
            "template_best": result.get("template_best"),
            "template_override": result.get("template_override", False),
            "digit_before_template": result.get("digit_before_template"),
            "segment_template_checked": result.get(
                "segment_template_checked", False
            ),
            "segment_template_valid": result.get(
                "segment_template_valid", False
            ),
            "segment_template_result": result.get(
                "segment_template_result"
            ),
            "segment_template_margin": result.get(
                "segment_template_margin"
            ),
            "segment_template_feature": result.get(
                "segment_template_feature"
            ),
            "segment_template_override": result.get(
                "segment_template_override", False
            ),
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

    display_raw = "".join(" " if value == "blank" else str(value) for value in digits)
    return {
        "valid": True,
        "value": value,
        "raw": raw_text,
        "display_raw": display_raw,
        "blank_indices": [index for index, item in enumerate(digits) if item == "blank"],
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

def classify_lower_display(
        raw,
        colon_on,
        date_order="MD",
        display_mode="time_only",
        digits=None,
        clock_format="12h",
        suppress_leading_zero=True,
        coerce_invalid_leading_digit_to_blank=True,
        leading_slot_raw_contrast=None,
        leading_slot_active_min_raw_contrast=0.46):
    """Interpret the lower four slots as a clock.

    For a 12-hour LCD clock, the first hour slot is physically blank for
    1:00 through 9:59. The decoder may still see pale inactive segments in
    that empty slot. This function uses both the blank result and the clock
    domain rule: the first slot may only be blank or the digit 1.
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
        "clock_format": str(clock_format or "12h"),
        "leading_blank": False,
        "leading_digit_coerced": False,
        "leading_slot_raw_contrast": leading_slot_raw_contrast,
    }
    if raw is None or len(str(raw)) != 4 or not str(raw).isdigit():
        return result

    raw = str(raw)
    digit_list = list(digits or [])
    first_was_blank = bool(digit_list and digit_list[0] == "blank")
    first_looks_blank = first_was_blank
    if leading_slot_raw_contrast is not None:
        first_looks_blank = bool(
            first_looks_blank
            or float(leading_slot_raw_contrast)
            < float(leading_slot_active_min_raw_contrast)
        )
    minute = int(raw[2:])
    if minute < 0 or minute > 59:
        return result

    fmt = str(clock_format or "12h").lower()
    if fmt in ("12", "12h", "12-hour", "12hour"):
        first_digit = int(raw[0])
        second_digit = int(raw[1])
        pair_hour = int(raw[:2])
        coerced = False

        if first_looks_blank:
            hour = second_digit
        elif 10 <= pair_hour <= 12:
            hour = pair_hour
        elif bool(coerce_invalid_leading_digit_to_blank) and 1 <= second_digit <= 9:
            # In 12-hour mode a nonblank tens slot can only be 1, and only
            # when the complete hour is 10, 11 or 12. Any other weak/random
            # reading in slot 1 is safely interpreted as the intended blank.
            hour = second_digit
            coerced = True
        else:
            hour = pair_hour

        valid_time = 1 <= hour <= 12
        result["leading_blank"] = bool(first_looks_blank or coerced)
        result["leading_digit_coerced"] = bool(coerced)
        if valid_time:
            if bool(suppress_leading_zero):
                result["time"] = "{}:{:02d}".format(hour, minute)
            else:
                result["time"] = "{:02d}:{:02d}".format(hour, minute)
            result["valid_time"] = True
            result["mode"] = "time"
        return result

    # Backward-compatible 24-hour behavior. Colon blinking remains
    # informational and is not required for a valid reading.
    hour = int(raw[:2])
    valid_time = 0 <= hour <= 23
    result["valid_time"] = valid_time
    if valid_time:
        result["time"] = "{:02d}:{:02d}".format(hour, minute)
        result["mode"] = "time"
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
    lower_debug = lower_field.get("debug", [])
    leading_raw_contrast = None
    if lower_debug:
        leading_raw_contrast = lower_debug[0].get("blank_max_raw_contrast")

    lower_display = classify_lower_display(
        lower_field.get("value") if lower_field.get("valid") else None,
        colon.get("on") if colon.get("valid") else None,
        date_order=lower_config.get("date_order", "MD"),
        display_mode=lower_config.get("display_mode", "time_only"),
        digits=lower_field.get("digits"),
        clock_format=lower_config.get("clock_format", "12h"),
        suppress_leading_zero=lower_config.get("suppress_leading_zero", True),
        coerce_invalid_leading_digit_to_blank=lower_config.get(
            "coerce_invalid_leading_digit_to_blank", True
        ),
        leading_slot_raw_contrast=leading_raw_contrast,
        leading_slot_active_min_raw_contrast=lower_config.get(
            "leading_slot_active_min_raw_contrast", 0.46
        ),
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

