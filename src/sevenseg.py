# -*- coding: utf-8 -*-
from __future__ import print_function

import cv2
import numpy as np

# Segment order: A, B, C, D, E, F, G
DIGIT_PATTERNS = {
    "blank": (0, 0, 0, 0, 0, 0, 0),
    0: (1, 1, 1, 1, 1, 1, 0),
    1: (0, 1, 1, 0, 0, 0, 0),
    2: (1, 1, 0, 1, 1, 0, 1),
    3: (1, 1, 1, 1, 0, 0, 1),
    4: (0, 1, 1, 0, 0, 1, 1),
    5: (1, 0, 1, 1, 0, 1, 1),
    6: (1, 0, 1, 1, 1, 1, 1),
    7: (1, 1, 1, 0, 0, 0, 0),
    8: (1, 1, 1, 1, 1, 1, 1),
    9: (1, 1, 1, 1, 0, 1, 1),
}

# Core sampling zones. Two probes are used for every segment. Taking the
# stronger probe makes the decoder less sensitive to a few-pixel ROI shift,
# while the zones remain far enough from segment intersections and crop edges.
SEGMENT_PROBES = (
    ((0.22, 0.055, 0.78, 0.145), (0.28, 0.075, 0.72, 0.165)),  # A
    ((0.675, 0.175, 0.865, 0.405), (0.705, 0.205, 0.885, 0.395)),  # B
    ((0.675, 0.590, 0.865, 0.820), (0.705, 0.605, 0.885, 0.800)),  # C
    ((0.22, 0.845, 0.78, 0.945), (0.28, 0.825, 0.72, 0.925)),  # D
    ((0.115, 0.590, 0.325, 0.820), (0.135, 0.605, 0.305, 0.800)),  # E
    ((0.115, 0.175, 0.325, 0.405), (0.135, 0.205, 0.305, 0.395)),  # F
    ((0.22, 0.445, 0.78, 0.555), (0.28, 0.465, 0.72, 0.535)),  # G
)

# Compatibility for tools that import SEGMENT_RECTS.
SEGMENT_RECTS = tuple(probes[0] for probes in SEGMENT_PROBES)

# Extra broad probes used only to distinguish 1 from 7. The normal A probe
# is narrow to avoid intersections, but a slightly clipped or washed-out top
# segment can make a real 7 look like 1.
TOP_CONFIRM_PROBES = (
    (0.16, 0.025, 0.84, 0.205),
    (0.22, 0.060, 0.78, 0.235),
)


def _robust_probe_score(darkness, rect):
    h, w = darkness.shape[:2]
    x1, y1, x2, y2 = rect
    xa = max(0, min(w - 1, int(round(x1 * w))))
    ya = max(0, min(h - 1, int(round(y1 * h))))
    xb = max(xa + 1, min(w, int(round(x2 * w))))
    yb = max(ya + 1, min(h, int(round(y2 * h))))
    roi = darkness[ya:yb, xa:xb]
    if roi.size == 0:
        return 0.0

    values = np.sort(roi.reshape(-1))
    # An active LCD segment fills a large part of the probe. A pale inactive
    # segment may still contain a few dark edge pixels, so do not use only the
    # darkest pixels. The upper 38% mean plus the 70th percentile measures both
    # intensity and area coverage.
    start = int(len(values) * 0.62)
    dark_area_mean = float(np.mean(values[start:]))
    q70 = float(np.percentile(values, 70))
    return 0.62 * dark_area_mean + 0.38 * q70


def _raw_probe_score(gray, rect, background):
    h, w = gray.shape[:2]
    x1, y1, x2, y2 = rect
    xa = max(0, min(w - 1, int(round(x1 * w))))
    ya = max(0, min(h - 1, int(round(y1 * h))))
    xb = max(xa + 1, min(w, int(round(x2 * w))))
    yb = max(ya + 1, min(h, int(round(y2 * h))))
    roi = gray[ya:yb, xa:xb]
    if roi.size == 0:
        return 0.0

    # Active LCD segments are substantially darker than the surrounding LCD
    # background. Use the lower 45% mean instead of the darkest few pixels so
    # a border, dust speck or reflection edge cannot create a fake segment.
    values = np.sort(roi.reshape(-1).astype(np.float32))
    end = max(1, int(round(len(values) * 0.45)))
    dark_level = float(np.mean(values[:end]))
    return float(max(0.0, min(1.0, (background - dark_level) / 255.0)))


def _background_level(gray):
    h, w = gray.shape[:2]
    mask = np.ones((h, w), dtype=np.uint8)
    # Exclude both probes for every seven-segment zone. The remaining pixels
    # are mostly LCD background and provide an absolute brightness reference.
    for probes in SEGMENT_PROBES:
        for rect in probes:
            x1, y1, x2, y2 = rect
            xa = max(0, min(w - 1, int(round(x1 * w))))
            ya = max(0, min(h - 1, int(round(y1 * h))))
            xb = max(xa + 1, min(w, int(round(x2 * w))))
            yb = max(ya + 1, min(h, int(round(y2 * h))))
            mask[ya:yb, xa:xb] = 0
    values = gray[mask > 0]
    if values.size < 20:
        values = gray.reshape(-1)
    return float(np.percentile(values, 68))


def _top_segment_confirmation(gray, background, raw_scores):
    """Measure whether the top A segment is truly active.

    A real 7 has A/B/C active, while 1 only has B/C. Inactive LCD ghost
    segments remain visible, so combine absolute contrast with the ratio to
    the active right-side segments. Broad probes recover clipped trapezoids.
    """
    broad_values = [
        _raw_probe_score(gray, rect, background)
        for rect in TOP_CONFIRM_PROBES
    ]
    broad_a = float(max(broad_values)) if broad_values else 0.0
    raw_a = float(raw_scores[0]) if raw_scores else 0.0
    raw_b = float(raw_scores[1]) if len(raw_scores) > 1 else 0.0
    raw_c = float(raw_scores[2]) if len(raw_scores) > 2 else 0.0
    right_ref = max(0.06, float(np.median([raw_b, raw_c])))
    combined_a = 0.35 * raw_a + 0.65 * broad_a
    ratio = float(combined_a / right_ref)
    return {
        "raw_a": raw_a,
        "broad_a": broad_a,
        "combined_a": combined_a,
        "right_reference": right_ref,
        "ratio": ratio,
        "confirmed": bool(combined_a >= 0.35 and ratio >= 0.55),
        "strongly_confirmed": bool(combined_a >= 0.40 and ratio >= 0.62),
        "clearly_inactive": bool(combined_a <= 0.22 or ratio <= 0.33),
    }


def _gray_scores(gray):
    gray = cv2.resize(gray, (120, 200), interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    low = float(np.percentile(gray, 3))
    high = float(np.percentile(gray, 96))
    if high - low < 10.0:
        high = low + 10.0
    darkness = (high - gray.astype(np.float32)) / (high - low)
    darkness = np.clip(darkness, 0.0, 1.0)

    scores = []
    probe_scores = []
    raw_scores = []
    raw_probe_scores = []
    background = _background_level(gray)
    for probes in SEGMENT_PROBES:
        values = [_robust_probe_score(darkness, rect) for rect in probes]
        probe_scores.append(values)
        # Use the stronger probe, but keep a small contribution from the other
        # one to avoid selecting an isolated dark artifact.
        values = sorted(values, reverse=True)
        scores.append(float(0.78 * values[0] + 0.22 * values[1]))

        raw_values = [_raw_probe_score(gray, rect, background) for rect in probes]
        raw_probe_scores.append(raw_values)
        raw_values = sorted(raw_values, reverse=True)
        raw_scores.append(float(0.72 * raw_values[0] + 0.28 * raw_values[1]))
    return gray, scores, probe_scores, raw_scores, raw_probe_scores, background


def _pattern_cost(scores, pattern):
    values = np.asarray(scores, dtype=np.float32)
    expected = np.asarray(pattern, dtype=np.float32)
    active = values[expected > 0.5]
    inactive = values[expected < 0.5]

    active_mean = float(np.mean(active)) if len(active) else 0.0
    inactive_mean = float(np.mean(inactive)) if len(inactive) else 0.0

    # Estimate low/high segment levels from the proposed pattern. This is more
    # tolerant of global exposure changes than a fixed binary threshold.
    if len(inactive):
        separation = active_mean - inactive_mean
        if separation <= 0.015:
            return 8.0 + abs(separation), active_mean, inactive_mean
        midpoint = 0.5 * (active_mean + inactive_mean)
        scale = max(0.07, separation)
        probabilities = 1.0 / (1.0 + np.exp(-(values - midpoint) / (0.24 * scale)))
        mismatch = float(np.mean((probabilities - expected) ** 2))
        active_var = float(np.mean((active - active_mean) ** 2)) if len(active) else 1.0
        inactive_var = float(np.mean((inactive - inactive_mean) ** 2)) if len(inactive) else 0.0
        cost = mismatch + 0.34 * active_var + 0.28 * inactive_var + 0.018 / separation
    else:
        # Digit 8 has no inactive reference. All seven segment scores must be
        # consistently dark, otherwise 4/9/6 are more plausible.
        spread = float(np.max(values) - np.min(values))
        mean_value = float(np.mean(values))
        cost = 0.16 + 0.75 * spread + max(0.0, 0.54 - mean_value) * 1.7

    return float(cost), active_mean, inactive_mean


def _candidate_by_digit(candidates):
    return {item[1]: item for item in candidates}


def _close_enough(alternative, best, margin):
    return alternative is not None and float(alternative[0]) <= float(best[0]) + float(margin)


def _pairwise_override(scores, raw_scores, top_evidence, candidates):
    """Resolve common LCD ghost-segment ambiguities conservatively.

    The rules only switch between a known confusing pair when the disputed
    segment is decisive and the alternative pattern cost remains close.
    """
    by_digit = _candidate_by_digit(candidates)
    best = candidates[0]
    best_digit = best[1]
    a, b, c, d, e, f, g = [float(v) for v in scores]

    # 1 versus 7: 7 additionally needs A. Use broad raw-gray evidence because
    # the standard A probe may miss a clipped or partly washed-out top segment.
    if best_digit == 1 and 7 in by_digit:
        alt = by_digit[7]
        if (top_evidence.get("confirmed")
                and _close_enough(alt, best, 0.30)):
            return alt, "1_to_7_top_segment_confirmed"
    elif best_digit == 7 and 1 in by_digit:
        alt = by_digit[1]
        if (top_evidence.get("clearly_inactive")
                and _close_enough(alt, best, 0.34)):
            return alt, "7_to_1_top_segment_inactive"

    if best_digit == 1 and 7 in by_digit:
        alt = by_digit[7]
        if (top_evidence.get("strongly_confirmed")
                and _close_enough(alt, best, 0.62)):
            return alt, "1_to_7_strong_top_override"

    # 3 versus 7: 3 additionally needs G and D.
    ref37 = max(0.05, float(np.median([a, b, c])))
    gd_ratio = float((g + d) * 0.5 / ref37)
    if best_digit == 3 and 7 in by_digit:
        alt = by_digit[7]
        if gd_ratio < 0.57 and _close_enough(alt, best, 0.24):
            return alt, "3_to_7_ghost_suppression"
    elif best_digit == 7 and 3 in by_digit:
        alt = by_digit[3]
        if gd_ratio > 0.73 and _close_enough(alt, best, 0.24):
            return alt, "7_to_3_active_middle_bottom"

    # 5 versus 6: 6 additionally needs E. Compare E not only with the active
    # reference, but also with B which should be inactive for both digits.
    ref56 = max(0.05, float(np.median([a, c, d, f, g])))
    e_ratio = float(e / ref56)
    b_ratio = float(b / ref56)
    e_over_b = float(e / max(0.035, b))
    looks_like_56 = f / ref56 > 0.52 and b_ratio < 0.72
    if looks_like_56 and best_digit == 6 and 5 in by_digit:
        alt = by_digit[5]
        if e_ratio < 0.43 and e_over_b < 1.25 and _close_enough(alt, best, 0.25):
            return alt, "6_to_5_lower_left_is_ghost"
    elif looks_like_56 and best_digit == 5 and 6 in by_digit:
        alt = by_digit[6]
        if e_ratio > 0.50 and e_over_b > 1.35 and _close_enough(alt, best, 0.28):
            return alt, "5_to_6_lower_left_is_active"

    # 4 versus 8: 8 additionally needs A, D and E. Inactive LCD ghost segments
    # are often visible, but all three together remain much lighter than the
    # active B/C/F/G segments on a true 4.
    ref48 = max(0.05, float(np.median([b, c, f, g])))
    extra48 = float(np.mean([a, d, e]))
    extra_ratio = extra48 / ref48
    strongest_extra = max(a, d, e) / ref48
    if best_digit == 8 and 4 in by_digit:
        alt = by_digit[4]
        if extra_ratio < 0.58 and strongest_extra < 0.76 and _close_enough(alt, best, 0.34):
            return alt, "8_to_4_inactive_top_bottom_lower_left"
    elif best_digit == 4 and 8 in by_digit:
        alt = by_digit[8]
        if extra_ratio > 0.73 and min(a, d, e) / ref48 > 0.56 and _close_enough(alt, best, 0.34):
            return alt, "4_to_8_extra_segments_are_active"

    # 0 versus 8: G is the only difference.
    ref08 = max(0.05, float(np.median([a, b, c, d, e, f])))
    g_ratio = g / ref08
    if best_digit == 8 and 0 in by_digit:
        alt = by_digit[0]
        if g_ratio < 0.48 and _close_enough(alt, best, 0.25):
            return alt, "8_to_0_middle_is_ghost"
    elif best_digit == 0 and 8 in by_digit:
        alt = by_digit[8]
        if g_ratio > 0.67 and _close_enough(alt, best, 0.25):
            return alt, "0_to_8_middle_is_active"

    return best, None


def decode_digit(
        image,
        activation_threshold=0.15,
        polarity="dark_on_light",
        allow_blank=False,
        blank_max_raw_contrast=0.38,
        blank_min_confidence=0.50):
    del activation_threshold, polarity  # retained for API compatibility
    if image is None or image.size == 0:
        return {"digit": None, "confidence": 0.0, "error": "empty crop"}

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    normalized, scores, probe_scores, raw_scores, raw_probe_scores, background = _gray_scores(gray)
    top_evidence = _top_segment_confirmation(normalized, background, raw_scores)

    # Blank must be handled before the ordinary digit model. A blank LCD slot
    # may still show all seven pale inactive "ghost" segments. Per-crop
    # normalization makes those ghosts look dark, so a normal classifier often
    # calls the blank an 8. Absolute contrast against the LCD background is the
    # reliable signal: active segments are much darker; inactive ghosts are not.
    max_raw = float(max(raw_scores)) if raw_scores else 0.0
    top2_raw = float(np.mean(sorted(raw_scores, reverse=True)[:2])) if raw_scores else 0.0
    blank_limit = float(blank_max_raw_contrast)
    blank_margin = blank_limit - max_raw
    blank_confidence = float(max(0.0, min(1.0, 0.52 + blank_margin / max(0.08, blank_limit))))
    if bool(allow_blank) and max_raw <= blank_limit and top2_raw <= blank_limit * 0.96:
        return {
            "digit": "blank",
            "confidence": max(float(blank_min_confidence), blank_confidence),
            "bits": (0, 0, 0, 0, 0, 0, 0),
            "scores": [float(value) for value in scores],
            "probe_scores": [[float(value) for value in pair] for pair in probe_scores],
            "raw_scores": [float(value) for value in raw_scores],
            "raw_probe_scores": [[float(value) for value in pair] for pair in raw_probe_scores],
            "blank_confidence": blank_confidence,
            "blank_max_raw_contrast": max_raw,
            "background_level": background,
            "top_segment_evidence": dict(top_evidence),
            "hamming": 0,
            "model_cost": 0.0,
            "raw_winner": "blank",
            "pairwise_override": "absolute_contrast_blank",
            "pairwise_adjusted": True,
            "runner_up": None,
            "runner_up_cost": None,
            "active_mean": 0.0,
            "inactive_mean": float(np.mean(scores)) if scores else 0.0,
            "gray": normalized,
            "binary": None,
        }

    candidates = []
    for digit, pattern in DIGIT_PATTERNS.items():
        if digit == "blank":
            continue
        cost, active_mean, inactive_mean = _pattern_cost(scores, pattern)
        candidates.append((cost, digit, pattern, active_mean, inactive_mean))
    candidates.sort(key=lambda item: item[0])

    raw_best = candidates[0]
    best, override_reason = _pairwise_override(scores, raw_scores, top_evidence, candidates)
    remaining = [item for item in candidates if item[1] != best[1]]
    second = remaining[0]
    best_cost, digit, pattern, active_mean, inactive_mean = best
    gap = max(0.0, float(second[0]) - float(best_cost))
    separation = max(0.0, float(active_mean) - float(inactive_mean))

    confidence = (
        0.30
        + 0.46 * min(1.0, gap / 0.32)
        + 0.24 * min(1.0, separation / 0.30)
    )
    if override_reason:
        confidence = max(confidence, 0.58)
    confidence = float(max(0.0, min(1.0, confidence)))

    threshold = 0.5 * (active_mean + inactive_mean)
    if digit == 8:
        threshold = max(0.36, float(np.percentile(scores, 20)) * 0.90)
    bits = tuple(1 if value >= threshold else 0 for value in scores)

    return {
        "digit": digit,
        "confidence": confidence,
        "bits": bits,
        "scores": [float(value) for value in scores],
        "probe_scores": [[float(value) for value in pair] for pair in probe_scores],
        "raw_scores": [float(value) for value in raw_scores],
        "raw_probe_scores": [[float(value) for value in pair] for pair in raw_probe_scores],
        "blank_confidence": blank_confidence,
        "blank_max_raw_contrast": max_raw,
        "background_level": background,
        "top_segment_evidence": dict(top_evidence),
        "hamming": sum(int(first != second_value) for first, second_value in zip(bits, pattern)),
        "model_cost": float(best_cost),
        "raw_winner": raw_best[1],
        "pairwise_override": override_reason,
        "pairwise_adjusted": bool(override_reason),
        "runner_up": second[1],
        "runner_up_cost": float(second[0]),
        "active_mean": float(active_mean),
        "inactive_mean": float(inactive_mean),
        "gray": normalized,
        "binary": None,
    }
