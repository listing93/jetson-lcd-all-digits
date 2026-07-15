# -*- coding: utf-8 -*-
from __future__ import print_function

from collections import Counter
import datetime

from .panel import locate_panel, warp_panel
from .quality import quality_metrics, acceptable
from .reader import read_panel, annotate_panel, annotate_aggregate_panel


def _quality_reasons(metrics, quality_cfg):
    reasons = []
    min_blur = float(quality_cfg.get("min_blur", 20.0))
    max_glare = float(quality_cfg.get("max_glare_ratio", 0.35))
    max_dark = float(quality_cfg.get("max_dark_ratio", 0.35))

    if float(metrics.get("blur", 0.0)) < min_blur:
        reasons.append("畫面模糊")
    if float(metrics.get("glare_ratio", 0.0)) > max_glare:
        reasons.append("反光過多")
    if float(metrics.get("dark_ratio", 0.0)) > max_dark:
        reasons.append("畫面過暗")
    return reasons


def process_frame(frame, config):
    panel_cfg = config.get("panel", {})
    quad, locator_mode, locator_score, locator_details = locate_panel(
        frame,
        panel_cfg,
    )
    if quad is None:
        return {
            "valid": False,
            "quality_ok": False,
            "quality_reasons": [],
            "error": "找不到面板矩形",
            "frame": frame,
            "panel": None,
            "annotated": None,
            "reading": {},
            "locator_mode": "none",
            "locator_details": locator_details,
        }

    panel, matrix = warp_panel(
        frame,
        quad,
        width=int(panel_cfg.get("width", 900)),
        height=int(panel_cfg.get("height", 650)),
    )
    metrics = quality_metrics(panel)
    quality_cfg = config.get("quality", {})
    quality_ok = acceptable(
        metrics,
        min_blur=float(quality_cfg.get("min_blur", 20.0)),
        max_glare=float(quality_cfg.get("max_glare_ratio", 0.35)),
        max_dark=float(quality_cfg.get("max_dark_ratio", 0.35)),
    )
    quality_reasons = _quality_reasons(metrics, quality_cfg)
    reading = read_panel(panel, config)
    annotated = annotate_panel(panel, config, reading)

    if not quality_ok:
        error = "、".join(quality_reasons) or "畫質不合格"
    elif not reading.get("valid"):
        error = "數字欄位無法完整辨識"
    else:
        error = None

    return {
        "valid": bool(quality_ok and reading.get("valid")),
        "quality_ok": quality_ok,
        "quality_reasons": quality_reasons,
        "quality": metrics,
        "reading": reading,
        "frame": frame,
        "panel": panel,
        "annotated": annotated,
        "quad": quad,
        "matrix": matrix,
        "locator_score": locator_score,
        "locator_mode": locator_mode,
        "locator_details": locator_details,
        "error": error,
    }


def _field_names(results):
    names = []
    for item in results:
        fields = item.get("reading", {}).get("fields", {})
        for name in fields.keys():
            if name not in names:
                names.append(name)
    return names


def _choose_consensus(observations):
    """Choose a majority value; break count ties by summed confidence."""
    if not observations:
        return None, 0, 0.0
    counts = Counter(value for value, _ in observations)
    weights = {}
    for value, confidence in observations:
        weights[value] = weights.get(value, 0.0) + float(confidence or 0.0)
    value = max(counts.keys(), key=lambda item: (counts[item], weights.get(item, 0.0)))
    return value, counts[value], weights.get(value, 0.0)


def _aggregate_regular_fields(results):
    fields = {}
    agreement = {}
    supporting_frames = {}

    for name in _field_names(results):
        if name == "lower_display":
            continue
        observations = []
        for item in results:
            field = item.get("reading", {}).get("fields", {}).get(name, {})
            if field.get("valid") and field.get("value") is not None:
                observations.append((
                    field.get("value"),
                    float(field.get("confidence", 0.0) or 0.0),
                ))
        if not observations:
            continue
        value, count, _ = _choose_consensus(observations)
        fields[name] = value
        agreement[name] = float(count) / float(len(observations))
        supporting_frames[name] = len(observations)

    return fields, agreement, supporting_frames

def _minutes_from_midnight(value):
    try:
        hour, minute = str(value).split(":")
        return int(hour) * 60 + int(minute)
    except (TypeError, ValueError):
        return None


def _time_distance_minutes(first, second):
    first_minutes = _minutes_from_midnight(first)
    second_minutes = _minutes_from_midnight(second)
    if first_minutes is None or second_minutes is None:
        return 99999
    distance = abs(first_minutes - second_minutes)
    return min(distance, 1440 - distance)


def _lower_display_mode(config):
    for field in config.get("fields", []):
        if field.get("name") == "lower_display":
            return str(field.get("display_mode", "time_only")).lower()
    return "time_only"


def _aggregate_lower_display(results, config, now=None):
    del now
    display_mode = _lower_display_mode(config)
    entries = []
    for item in results:
        reading = item.get("reading", {})
        lower_field = reading.get("fields", {}).get("lower_display", {})
        lower = reading.get("lower_display", {})
        if not lower_field.get("valid"):
            continue
        raw = lower_field.get("value")
        if raw is None:
            continue
        raw = str(raw)
        entry = {
            "raw": raw,
            "confidence": float(lower_field.get("confidence", 0.0) or 0.0),
            "colon_on": lower.get("colon_on"),
            "mode": lower.get("mode", "transition"),
            "time": lower.get("time"),
        }
        entries.append(entry)

    time_observations = []
    raw_observations = []
    mode_counts = Counter()
    transition_frames = 0
    colon_on_frames = 0
    colon_off_frames = 0

    for entry in entries:
        raw_observations.append((entry.get("raw"), entry.get("confidence", 0.0)))
        colon_on = bool(entry.get("colon_on"))
        if colon_on:
            colon_on_frames += 1
        else:
            colon_off_frames += 1

        time_value = entry.get("time")
        if time_value:
            time_observations.append((time_value, entry.get("confidence", 0.0)))
            mode_counts["time_colon_on" if colon_on else "time_colon_off"] += 1
        else:
            transition_frames += 1
            mode_counts["invalid_time"] += 1

    panel_time = None
    time_agreement = 0.0
    if time_observations:
        panel_time, count, _ = _choose_consensus(time_observations)
        time_agreement = float(count) / float(len(time_observations))

    raw_mode = None
    raw_agreement = 0.0
    if raw_observations:
        raw_mode, raw_count, _ = _choose_consensus(raw_observations)
        raw_agreement = float(raw_count) / float(len(raw_observations))

    return {
        "display_mode": display_mode,
        "panel_time": panel_time,
        "panel_date": None,
        "time_agreement": time_agreement,
        "date_agreement": 0.0,
        "lower_display": raw_mode,
        "lower_display_agreement": raw_agreement,
        "lower_readable_frames": len(entries),
        "transition_frames": transition_frames,
        "colon_on_frames": colon_on_frames,
        "colon_off_frames": colon_off_frames,
        "mode_counts": dict(mode_counts),
    }

def _aggregate_indicators(results):
    indicators = {}
    names = []
    for item in results:
        for name in item.get("reading", {}).get("indicators", {}).keys():
            if name not in names:
                names.append(name)
    for name in names:
        values = []
        for item in results:
            indicator = item.get("reading", {}).get("indicators", {}).get(name, {})
            if indicator.get("valid") and indicator.get("on") is not None:
                values.append(indicator.get("on"))
        if values:
            indicators[name] = Counter(values).most_common(1)[0][0]
    return indicators


def _failure_breakdown(results, min_agreement_ratio, reference_agreement, lower):
    breakdown = {
        "panel_not_found_frames": 0,
        "registration_frames": 0,
        "auto_frames": 0,
        "fallback_frames": 0,
        "marker_frames": 0,
        "quality_failed_frames": 0,
        "blur_failed_frames": 0,
        "glare_failed_frames": 0,
        "dark_failed_frames": 0,
        "digit_failed_frames": 0,
        "transition_frames": int(lower.get("transition_frames", 0)),
        "field_failures": {},
        "low_agreement_fields": [],
    }

    for item in results:
        mode = item.get("locator_mode")
        if mode == "none":
            breakdown["panel_not_found_frames"] += 1
            continue
        if mode == "registration":
            breakdown["registration_frames"] += 1
        elif mode == "auto":
            breakdown["auto_frames"] += 1
        elif mode == "fallback":
            breakdown["fallback_frames"] += 1
        elif mode == "markers":
            breakdown["marker_frames"] += 1

        if not item.get("quality_ok"):
            breakdown["quality_failed_frames"] += 1
        for reason in item.get("quality_reasons", []):
            if reason == "畫面模糊":
                breakdown["blur_failed_frames"] += 1
            elif reason == "反光過多":
                breakdown["glare_failed_frames"] += 1
            elif reason == "畫面過暗":
                breakdown["dark_failed_frames"] += 1

        reading = item.get("reading", {})
        if reading and not reading.get("valid"):
            breakdown["digit_failed_frames"] += 1
            for name, field in reading.get("fields", {}).items():
                if not field.get("valid"):
                    error = field.get("error") or "無法辨識"
                    key = "{}：{}".format(name, error)
                    breakdown["field_failures"][key] = (
                        breakdown["field_failures"].get(key, 0) + 1
                    )

    for name, ratio in reference_agreement.items():
        if float(ratio) < float(min_agreement_ratio):
            breakdown["low_agreement_fields"].append(
                "{} {:.0f}%".format(name, float(ratio) * 100.0)
            )

    return breakdown


def _reason_details(breakdown, valid_frames, total_frames, min_valid_frames, lower):
    details = []
    if int(valid_frames) < int(min_valid_frames):
        details.append(
            "有效畫面 {}/{}，低於最低要求 {} 張".format(
                valid_frames,
                total_frames,
                min_valid_frames,
            )
        )

    labels = [
        ("panel_not_found_frames", "找不到面板"),
        ("blur_failed_frames", "畫面模糊"),
        ("glare_failed_frames", "反光過多"),
        ("dark_failed_frames", "畫面過暗"),
        ("digit_failed_frames", "數字欄位未完整辨識"),
        ("transition_frames", "時間欄位格式無效"),
    ]
    for key, label in labels:
        count = int(breakdown.get(key, 0) or 0)
        if count > 0:
            details.append("{}：{} 張".format(label, count))

    if int(breakdown.get("fallback_frames", 0)) > 0:
        details.append(
            "有 {} 張使用固定四角定位；Camera 或裝置移動後可能錯位".format(
                breakdown.get("fallback_frames", 0)
            )
        )

    field_failures = breakdown.get("field_failures", {})
    if field_failures:
        ranked = sorted(
            field_failures.items(),
            key=lambda item: (-item[1], item[0]),
        )
        for name, count in ranked[:6]:
            details.append("{}（{} 張）".format(name, count))

    low_agreement = breakdown.get("low_agreement_fields", [])
    if low_agreement:
        details.append("多幀一致率不足：{}".format("、".join(low_agreement)))

    if not lower.get("panel_time"):
        details.append("左下四位數無法解析為有效時間（HH:MM）")

    if not details:
        details.append("沒有偵測到明確失敗原因")
    return details


def _score_level(score):
    if score >= 90.0:
        return "高"
    if score >= 75.0:
        return "中高"
    if score >= 60.0:
        return "中"
    if score >= 40.0:
        return "偏低"
    return "低"


def _confidence_score(results, reference_fields, reference_agreement, lower, config):
    total = len(results)
    if total <= 0:
        components = {
            "agreement": 0.0,
            "field_completeness": 0.0,
            "readable_frames": 0.0,
            "quality_pass": 0.0,
            "valid_frames": 0.0,
            "panel_tracking": 0.0,
        }
        return 0.0, "低", components

    agreement_values = list(reference_agreement.values())
    if lower.get("time_agreement", 0.0) > 0:
        agreement_values.append(lower.get("time_agreement"))
    agreement = (
        sum(agreement_values) / float(len(agreement_values))
        if agreement_values else 0.0
    )

    expected = 3.0
    available = 0.0
    if "temperature_c" in reference_fields:
        available += 1.0
    if "humidity_pct" in reference_fields:
        available += 1.0
    if lower.get("panel_time"):
        available += 1.0
    completeness = min(1.0, available / expected)

    readable = float(sum(
        1 for item in results if item.get("reading", {}).get("valid")
    )) / float(total)
    quality_pass = float(sum(
        1 for item in results if item.get("quality_ok")
    )) / float(total)
    valid = float(sum(1 for item in results if item.get("valid"))) / float(total)
    tracked = float(sum(
        1 for item in results if item.get("locator_mode") != "none"
    )) / float(total)

    score = 100.0 * (
        0.38 * agreement
        + 0.20 * completeness
        + 0.14 * readable
        + 0.10 * quality_pass
        + 0.08 * valid
        + 0.10 * tracked
    )
    score = max(0.0, min(100.0, score))
    components = {
        "agreement": round(agreement * 100.0, 1),
        "field_completeness": round(completeness * 100.0, 1),
        "readable_frames": round(readable * 100.0, 1),
        "quality_pass": round(quality_pass * 100.0, 1),
        "valid_frames": round(valid * 100.0, 1),
        "panel_tracking": round(tracked * 100.0, 1),
    }
    return round(score, 1), _score_level(score), components


def aggregate_results(results, min_agreement_ratio=0.60, min_valid_frames=3, config=None):
    config = config or {}
    valid_results = [item for item in results if item.get("valid")]
    readable_results = [
        item for item in results
        if item.get("reading", {}).get("valid")
    ]
    quality_results = [item for item in results if item.get("quality_ok")]

    reference_fields, reference_agreement, field_support = _aggregate_regular_fields(
        results
    )
    lower = _aggregate_lower_display(results, config)
    indicators = _aggregate_indicators(results)

    if lower.get("panel_time"):
        reference_fields["panel_time"] = lower.get("panel_time")
        reference_agreement["panel_time"] = lower.get("time_agreement", 0.0)
        field_support["panel_time"] = lower.get("lower_readable_frames", 0)
    if lower.get("lower_display"):
        reference_fields["lower_display"] = lower.get("lower_display")
        reference_agreement["lower_display"] = lower.get(
            "lower_display_agreement", 0.0
        )
        field_support["lower_display"] = lower.get("lower_readable_frames", 0)

    enough_valid = len(valid_results) >= int(min_valid_frames)
    required_values = (
        "temperature_c" in reference_fields
        and "humidity_pct" in reference_fields
        and bool(lower.get("panel_time"))
    )
    agreement_fields = {
        name: ratio for name, ratio in reference_agreement.items()
        if name != "lower_display"
    }
    agreement_ok = bool(agreement_fields) and all(
        float(ratio) >= float(min_agreement_ratio)
        for ratio in agreement_fields.values()
    )
    accepted = bool(enough_valid and required_values and agreement_ok)

    if not enough_valid:
        reason = "有效畫面不足：{}/{}".format(len(valid_results), len(results))
    elif not required_values:
        reason = "溫度、濕度或時間欄位不足"
    elif not agreement_ok:
        reason = "多幀結果未達一致門檻"
    else:
        reason = None

    breakdown = _failure_breakdown(
        results,
        min_agreement_ratio=min_agreement_ratio,
        reference_agreement=agreement_fields,
        lower=lower,
    )
    details = _reason_details(
        breakdown,
        valid_frames=len(valid_results),
        total_frames=len(results),
        min_valid_frames=min_valid_frames,
        lower=lower,
    )
    confidence_score, confidence_level, score_components = _confidence_score(
        results, reference_fields, agreement_fields, lower, config
    )

    output = {
        "accepted": accepted,
        "reference_only": bool((not accepted) and reference_fields),
        "reason": reason,
        "reason_details": details,
        "reason_summary": "；".join(details),
        "fields": reference_fields,
        "indicators": indicators,
        "agreement": reference_agreement,
        "field_support": field_support,
        "valid_frames": len(valid_results),
        "readable_frames": len(readable_results),
        "quality_pass_frames": len(quality_results),
        "total_frames": len(results),
        "confidence_score": confidence_score,
        "confidence_level": confidence_level,
        "score_components": score_components,
        "failure_breakdown": breakdown,
        "lower_mode_counts": lower.get("mode_counts", {}),
        "transition_frames": lower.get("transition_frames", 0),
        "colon_on_frames": lower.get("colon_on_frames", 0),
        "colon_off_frames": lower.get("colon_off_frames", 0),
    }

    best = _best_result(results, reference_fields)
    if best is not None:
        best = dict(best)
        if best.get("panel") is not None:
            best["annotated"] = annotate_aggregate_panel(
                best.get("panel"), config, output, best.get("reading", {})
            )
    output["best"] = best
    return output


def _best_result(results, consensus_fields=None):
    if not results:
        return None
    consensus_fields = consensus_fields or {}

    def matching_count(item):
        reading = item.get("reading", {})
        fields = reading.get("fields", {})
        count = 0
        for name in ("temperature_c", "humidity_pct"):
            expected = consensus_fields.get(name)
            actual = fields.get(name, {}).get("value")
            if expected is not None and actual == expected:
                count += 1
        expected_time = consensus_fields.get("panel_time")
        actual_time = reading.get("lower_display", {}).get("time")
        if expected_time is not None and actual_time == expected_time:
            count += 1
        return count

    def score(item):
        reading = item.get("reading", {})
        fields = reading.get("fields", {})
        valid_field_count = sum(
            1 for field in fields.values() if field.get("valid")
        )
        locator_mode = item.get("locator_mode")
        locator_rank = {
            "markers": 4, "registration": 3, "auto": 2,
            "fallback": 1, "none": 0,
        }.get(locator_mode, 0)
        return (
            matching_count(item),
            1 if item.get("valid") else 0,
            1 if reading.get("valid") else 0,
            valid_field_count,
            locator_rank,
            float(reading.get("confidence", 0.0) or 0.0),
            float(item.get("quality", {}).get("score", -1e9) or -1e9),
        )

    return max(results, key=score)
