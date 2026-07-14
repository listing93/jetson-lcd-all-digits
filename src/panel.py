# -*- coding: utf-8 -*-
from __future__ import print_function

import cv2
import numpy as np


def order_points(points):
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)
    ordered[0] = pts[np.argmin(sums)]   # 左上
    ordered[2] = pts[np.argmax(sums)]   # 右下
    ordered[1] = pts[np.argmin(diffs)]  # 右上
    ordered[3] = pts[np.argmax(diffs)]  # 左下
    return ordered


def _candidate_quads(gray):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blur = cv2.GaussianBlur(enhanced, (5, 5), 0)

    images = []
    edges = cv2.Canny(blur, 40, 130)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    images.append(edges)

    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)
    images.append(otsu)

    for binary in images:
        found = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = found[0] if len(found) == 2 else found[1]
        for contour in contours:
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue
            approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                yield approx.reshape(4, 2)


def find_panel_quad(frame, target_aspect=1.38, min_area_ratio=0.05, max_area_ratio=0.92):
    height, width = frame.shape[:2]
    image_area = float(height * width)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    best = None
    best_score = -1e9

    for points in _candidate_quads(gray):
        area = abs(cv2.contourArea(points.astype(np.float32)))
        area_ratio = area / image_area
        if area_ratio < float(min_area_ratio) or area_ratio > float(max_area_ratio):
            continue

        rect = cv2.minAreaRect(points.astype(np.float32))
        rw, rh = rect[1]
        if rw < 10 or rh < 10:
            continue
        aspect = max(rw, rh) / min(rw, rh)
        expected = max(float(target_aspect), 1.0 / max(float(target_aspect), 1e-6))
        aspect_error = abs(np.log(max(aspect, 1e-6) / expected))
        rect_area = max(rw * rh, 1.0)
        rectangularity = min(area / rect_area, 1.0)

        center = np.mean(points, axis=0)
        dx = (center[0] - width / 2.0) / width
        dy = (center[1] - height / 2.0) / height
        center_penalty = np.sqrt(dx * dx + dy * dy)

        score = 6.0 * area_ratio + 2.0 * rectangularity - 2.2 * aspect_error - 0.25 * center_penalty
        if score > best_score:
            best_score = score
            best = order_points(points)

    return best, float(best_score)


def warp_panel(frame, quad, width=900, height=650):
    src = order_points(quad)
    dst = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1],
    ], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(frame, matrix, (int(width), int(height)))
    return warped, matrix


def draw_quad(frame, quad, color=(0, 255, 0)):
    output = frame.copy()
    if quad is not None:
        pts = np.asarray(quad, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(output, [pts], True, color, 3)
    return output
