# -*- coding: utf-8 -*-
from __future__ import print_function

from collections import Counter
import copy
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
        return {"valid": False, "error": "找不到面板矩形", "frame": frame, "panel": None}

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
    reading = read_panel(panel, config)
    annotated = annotate_panel(panel, config, reading)
    return {
        "valid": bool(quality_ok and reading.get("valid")),
        "quality_ok": quality_ok,
        "quality": metrics,
        "reading": reading,
        "frame": frame,
        "panel": panel,
        "annotated": annotated,
        "quad": quad,
        "matrix": matrix,
        "locator_score": locator_score,
        "locator_mode": locator_mode,
        "error": None if quality_ok else "畫質不合格",
    }


def aggregate_results(results, min_agreement_ratio=0.60, min_valid_frames=3):
    valid_results = [item for item in results if item.get("valid")]
    if len(valid_results) < int(min_valid_frames):
        return {
            "accepted": False,
            "reason": "有效畫面不足：{}/{}".format(len(valid_results), len(results)),
            "fields": {},
            "agreement": {},
            "best": _best_result(results),
        }

    field_names = list(valid_results[0]["reading"]["fields"].keys())
    final_fields = {}
    agreement = {}
    for name in field_names:
        values = [item["reading"]["fields"][name]["value"] for item in valid_results]
        counts = Counter(values)
        value, count = counts.most_common(1)[0]
        ratio = float(count) / len(values)
        final_fields[name] = value
        agreement[name] = ratio

    accepted = all(ratio >= float(min_agreement_ratio) for ratio in agreement.values())
    indicators = {}
    if valid_results[0]["reading"].get("indicators"):
        for name in valid_results[0]["reading"]["indicators"].keys():
            values = [item["reading"]["indicators"][name].get("on") for item in valid_results]
            indicators[name] = Counter(values).most_common(1)[0][0]

    return {
        "accepted": accepted,
        "reason": None if accepted else "多幀結果未達一致門檻",
        "fields": final_fields,
        "indicators": indicators,
        "agreement": agreement,
        "valid_frames": len(valid_results),
        "total_frames": len(results),
        "best": _best_result(valid_results),
    }


def _best_result(results):
    if not results:
        return None
    return max(results, key=lambda item: (
        1 if item.get("valid") else 0,
        item.get("reading", {}).get("confidence", 0.0),
        item.get("quality", {}).get("score", -1e9),
    ))
