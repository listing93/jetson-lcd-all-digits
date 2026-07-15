# -*- coding: utf-8 -*-
from __future__ import print_function

from collections import Counter
import json
import numpy as np

from .panel import find_panel_quad, warp_panel
from .quality import quality_metrics, acceptable
from .reader import read_panel, annotate_panel


def _fallback_quad(frame, panel_cfg):
    normalized = panel_cfg.get("fallback_quad_norm")
    if not normalized or len(normalized) != 4:
        return None
    try:
        height, width = frame.shape[:2]
        points = []
        for point in normalized:
            if len(point) != 2:
                return None
            points.append([float(point[0]) * width, float(point[1]) * height])
        return np.asarray(points, dtype=np.float32)
    except (TypeError, ValueError):
        return None


def _quality_reasons(metrics, quality_cfg):
    reasons = []
    min_blur = float(quality_cfg.get("min_blur", 70.0))
    max_glare = float(quality_cfg.get("max_glare_ratio", 0.08))
    max_dark = float(quality_cfg.get("max_dark_ratio", 0.20))

    if float(metrics.get("blur", 0.0)) < min_blur:
        reasons.append("畫面模糊")
    if float(metrics.get("glare_ratio", 0.0)) > max_glare:
        reasons.append("反光過多")
    if float(metrics.get("dark_ratio", 0.0)) > max_dark:
        reasons.append("畫面過暗")
    return reasons


def process_frame(frame, config):
    panel_cfg = config.get("panel", {})
    quad, locator_score = find_panel_quad(
        frame,
        target_aspect=float(panel_cfg.get("target_aspect", 1.38)),
        min_area_ratio=float(panel_cfg.get("min_area_ratio", 0.05)),
        max_area_ratio=float(panel_cfg.get("max_area_ratio", 0.92)),
    )
    locator_mode = "auto"
    if quad is None:
        quad = _fallback_quad(frame, panel_cfg)
        locator_mode = "fallback"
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
        min_blur=float(quality_cfg.get("min_blur", 70.0)),
        max_glare=float(quality_cfg.get("max_glare_ratio", 0.08)),
        max_dark=float(quality_cfg.get("max_dark_ratio", 0.20)),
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


def _aggregate_fields(results):
    """Aggregate every field independently, including rejected frames."""
    fields = {}
    agreement = {}
    supporting_frames = {}

    for name in _field_names(results):
        values = []
        for item in results:
            field = item.get("reading", {}).get("fields", {}).get(name, {})
            if field.get("valid") and field.get("value") is not None:
                values.append(field.get("value"))
        if not values:
            continue
        value, count = Counter(values).most_common(1)[0]
        fields[name] = value
        agreement[name] = float(count) / float(len(values))
        supporting_frames[name] = len(values)

    return fields, agreement, supporting_frames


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


def _failure_breakdown(results, min_agreement_ratio, reference_agreement):
    breakdown = {
        "panel_not_found_frames": 0,
        "quality_failed_frames": 0,
        "blur_failed_frames": 0,
        "glare_failed_frames": 0,
        "dark_failed_frames": 0,
        "digit_failed_frames": 0,
        "field_failures": {},
        "low_agreement_fields": [],
    }

    for item in results:
        if item.get("locator_mode") == "none":
            breakdown["panel_not_found_frames"] += 1
            continue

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


def _reason_details(breakdown, valid_frames, total_frames, min_valid_frames):
    details = []
    if int(valid_frames) < int(min_valid_frames):
        details.append(
            "有效畫面 {}/{}，低於最低要求 {} 張".format(
                valid_frames, total_frames, min_valid_frames
            )
        )

    labels = [
        ("panel_not_found_frames", "找不到面板"),
        ("blur_failed_frames", "畫面模糊"),
        ("glare_failed_frames", "反光過多"),
        ("dark_failed_frames", "畫面過暗"),
        ("digit_failed_frames", "數字欄位未完整辨識"),
    ]
    for key, label in labels:
        count = int(breakdown.get(key, 0) or 0)
        if count > 0:
            details.append("{}：{} 張".format(label, count))

    field_failures = breakdown.get("field_failures", {})
    if field_failures:
        ranked = sorted(field_failures.items(), key=lambda item: (-item[1], item[0]))
        for name, count in ranked[:5]:
            details.append("{}（{} 張）".format(name, count))

    low_agreement = breakdown.get("low_agreement_fields", [])
    if low_agreement:
        details.append("多幀一致率不足：{}".format("、".join(low_agreement)))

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


def _confidence_score(results, reference_fields, reference_agreement):
    """Return an estimated recognition confidence score, not true accuracy.

    Components:
      45% multi-frame agreement
      20% field completeness
      15% readable-frame ratio
      10% quality-pass ratio
      10% fully-valid-frame ratio
    """
    total = len(results)
    if total <= 0:
        components = {
            "agreement": 0.0,
            "field_completeness": 0.0,
            "readable_frames": 0.0,
            "quality_pass": 0.0,
            "valid_frames": 0.0,
        }
        return 0.0, "低", components

    expected_fields = _field_names(results)
    if reference_agreement:
        agreement = sum(reference_agreement.values()) / float(len(reference_agreement))
    else:
        agreement = 0.0
    completeness = (
        float(len(reference_fields)) / float(len(expected_fields))
        if expected_fields else 0.0
    )
    readable = float(sum(
        1 for item in results if item.get("reading", {}).get("valid")
    )) / float(total)
    quality_pass = float(sum(
        1 for item in results if item.get("quality_ok")
    )) / float(total)
    valid = float(sum(1 for item in results if item.get("valid"))) / float(total)

    score = 100.0 * (
        0.45 * agreement
        + 0.20 * completeness
        + 0.15 * readable
        + 0.10 * quality_pass
        + 0.10 * valid
    )
    score = max(0.0, min(100.0, score))
    components = {
        "agreement": round(agreement * 100.0, 1),
        "field_completeness": round(completeness * 100.0, 1),
        "readable_frames": round(readable * 100.0, 1),
        "quality_pass": round(quality_pass * 100.0, 1),
        "valid_frames": round(valid * 100.0, 1),
    }
    return round(score, 1), _score_level(score), components


def aggregate_results(results, min_agreement_ratio=0.60, min_valid_frames=3):
    valid_results = [item for item in results if item.get("valid")]
    readable_results = [
        item for item in results
        if item.get("reading", {}).get("valid")
    ]
    quality_results = [item for item in results if item.get("quality_ok")]

    reference_fields, reference_agreement, field_support = _aggregate_fields(results)
    indicators = _aggregate_indicators(results)

    enough_valid = len(valid_results) >= int(min_valid_frames)
    agreement_ok = bool(reference_fields) and all(
        ratio >= float(min_agreement_ratio)
        for ratio in reference_agreement.values()
    )
    accepted = bool(enough_valid and agreement_ok)

    if not enough_valid:
        reason = "有效畫面不足：{}/{}".format(len(valid_results), len(results))
    elif not agreement_ok:
        reason = "多幀結果未達一致門檻"
    else:
        reason = None

    breakdown = _failure_breakdown(
        results,
        min_agreement_ratio=min_agreement_ratio,
        reference_agreement=reference_agreement,
    )
    details = _reason_details(
        breakdown,
        valid_frames=len(valid_results),
        total_frames=len(results),
        min_valid_frames=min_valid_frames,
    )
    confidence_score, confidence_level, score_components = _confidence_score(
        results,
        reference_fields,
        reference_agreement,
    )

    return {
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
        "best": _best_result(results),
    }


def _best_result(results):
    if not results:
        return None

    def score(item):
        reading = item.get("reading", {})
        fields = reading.get("fields", {})
        valid_field_count = sum(1 for field in fields.values() if field.get("valid"))
        return (
            1 if item.get("valid") else 0,
            1 if reading.get("valid") else 0,
            valid_field_count,
            float(reading.get("confidence", 0.0) or 0.0),
            float(item.get("quality", {}).get("score", -1e9) or -1e9),
        )

    return max(results, key=score)
