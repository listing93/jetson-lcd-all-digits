# -*- coding: utf-8 -*-
from __future__ import print_function

import os

import cv2
import numpy as np


_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
_TEMPLATE_CACHE = {}


def _preprocess(image):
    if image is None or image.size == 0:
        raise ValueError("empty template image")

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    gray = cv2.resize(gray, (32, 48), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    low = float(np.percentile(gray, 3))
    high = float(np.percentile(gray, 97))
    if high - low < 10.0:
        high = low + 10.0

    darkness = (high - gray.astype(np.float32)) / (high - low)
    darkness = np.clip(darkness, 0.0, 1.0)

    # Use a relative threshold so mild exposure changes do not dominate.
    threshold = max(0.28, float(np.percentile(darkness, 68)))
    binary = (darkness >= threshold).astype(np.float32)
    return darkness.astype(np.float32), binary


def _shift_image(image, dx, dy):
    height, width = image.shape
    output = np.zeros_like(image)

    src_x1 = max(0, -dx)
    src_x2 = min(width, width - dx) if dx >= 0 else width
    src_y1 = max(0, -dy)
    src_y2 = min(height, height - dy) if dy >= 0 else height

    dst_x1 = max(0, dx)
    dst_x2 = dst_x1 + max(0, src_x2 - src_x1)
    dst_y1 = max(0, dy)
    dst_y2 = dst_y1 + max(0, src_y2 - src_y1)

    if src_x2 > src_x1 and src_y2 > src_y1:
        output[dst_y1:dst_y2, dst_x1:dst_x2] = \
            image[src_y1:src_y2, src_x1:src_x2]
    return output


def _correlation_similarity(first, second):
    a = first.reshape(-1).astype(np.float32)
    b = second.reshape(-1).astype(np.float32)
    a = a - float(np.mean(a))
    b = b - float(np.mean(b))
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator < 1e-8:
        return 0.0
    correlation = float(np.dot(a, b) / denominator)
    return max(0.0, min(1.0, (correlation + 1.0) * 0.5))


def _iou(first, second):
    a = first > 0.5
    b = second > 0.5
    union = float(np.logical_or(a, b).sum())
    if union <= 0:
        return 0.0
    return float(np.logical_and(a, b).sum()) / union


def _similarity(query_dark, query_binary, template_dark, template_binary):
    best = 0.0
    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            shifted_dark = _shift_image(template_dark, dx, dy)
            shifted_binary = _shift_image(template_binary, dx, dy)

            correlation = _correlation_similarity(query_dark, shifted_dark)
            mae_similarity = 1.0 - float(np.mean(
                np.abs(query_dark - shifted_dark)
            ))
            mae_similarity = max(0.0, min(1.0, mae_similarity))
            overlap = _iou(query_binary, shifted_binary)

            score = (
                0.45 * correlation
                + 0.35 * mae_similarity
                + 0.20 * overlap
            )
            if score > best:
                best = score
    return float(best)


def _template_files(folder):
    if not os.path.isdir(folder):
        return []
    return [
        os.path.join(folder, name)
        for name in sorted(os.listdir(folder))
        if name.lower().endswith(_IMAGE_EXTENSIONS)
    ]


def _load_label_templates(template_root, slot_name, label):
    key = (
        os.path.abspath(template_root),
        str(slot_name),
        str(label),
    )
    folder = os.path.join(template_root, str(slot_name), str(label))
    files = _template_files(folder)
    signature = tuple(
        (path, os.path.getmtime(path), os.path.getsize(path))
        for path in files
    )

    cached = _TEMPLATE_CACHE.get(key)
    if cached is not None and cached["signature"] == signature:
        return cached["templates"]

    templates = []
    for path in files:
        image = cv2.imread(path)
        if image is None:
            continue
        try:
            dark, binary = _preprocess(image)
        except ValueError:
            continue
        templates.append({
            "path": path,
            "dark": dark,
            "binary": binary,
        })

    _TEMPLATE_CACHE[key] = {
        "signature": signature,
        "templates": templates,
    }
    return templates


def compare_template_pair(
    image,
    template_root,
    slot_name,
    labels,
    top_k=3,
):
    query_dark, query_binary = _preprocess(image)
    label_results = {}

    for label in labels:
        templates = _load_label_templates(
            template_root, slot_name, str(label)
        )
        scores = []
        best_path = None
        best_score = -1.0

        for template in templates:
            score = _similarity(
                query_dark,
                query_binary,
                template["dark"],
                template["binary"],
            )
            scores.append(score)
            if score > best_score:
                best_score = score
                best_path = template["path"]

        if not scores:
            continue

        scores.sort(reverse=True)
        count = min(max(1, int(top_k)), len(scores))
        aggregate = float(np.mean(scores[:count]))
        label_results[str(label)] = {
            "score": aggregate,
            "best_single_score": float(scores[0]),
            "best_template": best_path,
            "template_count": len(scores),
        }

    if len(label_results) < 2:
        return {
            "valid": False,
            "reason": "模板不足；這一組至少需要兩個數字類別",
            "slot": slot_name,
            "labels": label_results,
        }

    ranking = sorted(
        label_results.items(),
        key=lambda item: item[1]["score"],
        reverse=True,
    )
    best_label, best_info = ranking[0]
    second_label, second_info = ranking[1]

    return {
        "valid": True,
        "digit": int(best_label),
        "score": float(best_info["score"]),
        "margin": float(
            best_info["score"] - second_info["score"]
        ),
        "runner_up": int(second_label),
        "best_template": best_info["best_template"],
        "slot": slot_name,
        "labels": label_results,
    }
