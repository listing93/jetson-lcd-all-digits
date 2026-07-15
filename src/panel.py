# -*- coding: utf-8 -*-
from __future__ import print_function

import os

import cv2
import numpy as np


_REFERENCE_CACHE = {}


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
    edges = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        np.ones((5, 5), np.uint8),
        iterations=2,
    )
    images.append(edges)

    _, otsu = cv2.threshold(
        blur,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )
    otsu = cv2.morphologyEx(
        otsu,
        cv2.MORPH_CLOSE,
        np.ones((7, 7), np.uint8),
        iterations=2,
    )
    images.append(otsu)

    for binary in images:
        found = cv2.findContours(
            binary,
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        contours = found[0] if len(found) == 2 else found[1]
        for contour in contours:
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue
            approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                yield approx.reshape(4, 2)


def _quad_area_ratio(quad, frame_shape):
    if quad is None:
        return 0.0
    height, width = frame_shape[:2]
    image_area = float(max(1, height * width))
    return abs(cv2.contourArea(np.asarray(quad, dtype=np.float32))) / image_area


def _valid_quad(quad, frame_shape, min_area_ratio=0.01, max_area_ratio=0.95):
    if quad is None:
        return False
    try:
        points = order_points(quad)
    except Exception:
        return False

    if not cv2.isContourConvex(points.astype(np.float32)):
        return False

    area_ratio = _quad_area_ratio(points, frame_shape)
    if area_ratio < float(min_area_ratio) or area_ratio > float(max_area_ratio):
        return False

    side_lengths = []
    for index in range(4):
        first = points[index]
        second = points[(index + 1) % 4]
        side_lengths.append(float(np.linalg.norm(first - second)))
    if min(side_lengths) < 20.0:
        return False
    return True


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

        score = (
            6.0 * area_ratio
            + 2.0 * rectangularity
            - 2.2 * aspect_error
            - 0.25 * center_penalty
        )
        if score > best_score:
            best_score = score
            best = order_points(points)

    return best, float(best_score)


def _normalized_quad_to_pixels(normalized, frame_shape):
    if not normalized or len(normalized) != 4:
        return None
    height, width = frame_shape[:2]
    points = []
    try:
        for point in normalized:
            points.append([
                float(point[0]) * float(width),
                float(point[1]) * float(height),
            ])
    except (TypeError, ValueError, IndexError):
        return None
    return order_points(np.asarray(points, dtype=np.float32))


def fallback_quad(frame, panel_cfg):
    return _normalized_quad_to_pixels(
        panel_cfg.get("fallback_quad_norm"),
        frame.shape,
    )


def _reference_features(panel_cfg):
    path = panel_cfg.get("reference_image")
    if not path:
        return None
    path = os.path.abspath(path)
    if not os.path.exists(path):
        return None

    cache_key = (
        path,
        int(panel_cfg.get("registration_nfeatures", 1200)),
        float(panel_cfg.get("registration_margin_ratio", 0.20)),
    )
    if cache_key in _REFERENCE_CACHE:
        return _REFERENCE_CACHE[cache_key]

    reference = cv2.imread(path)
    if reference is None:
        return None
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)

    reference_quad = _normalized_quad_to_pixels(
        panel_cfg.get("reference_quad_norm")
        or panel_cfg.get("fallback_quad_norm"),
        reference.shape,
    )
    if reference_quad is None:
        return None

    mask = np.zeros(reference_gray.shape[:2], dtype=np.uint8)
    x, y, w, h = cv2.boundingRect(reference_quad.astype(np.float32))
    margin_ratio = float(panel_cfg.get("registration_margin_ratio", 0.20))
    margin_x = int(w * margin_ratio)
    margin_y = int(h * margin_ratio)
    left = max(0, x - margin_x)
    top = max(0, y - margin_y)
    right = min(reference.shape[1], x + w + margin_x)
    bottom = min(reference.shape[0], y + h + margin_y)
    cv2.rectangle(mask, (left, top), (right, bottom), 255, -1)

    orb = cv2.ORB_create(
        int(panel_cfg.get("registration_nfeatures", 1200))
    )
    keypoints, descriptors = orb.detectAndCompute(reference_gray, mask)
    if descriptors is None or len(keypoints) < 8:
        return None

    data = {
        "image": reference,
        "gray": reference_gray,
        "quad": reference_quad,
        "keypoints": keypoints,
        "descriptors": descriptors,
    }
    _REFERENCE_CACHE[cache_key] = data
    return data


def register_panel_quad(frame, panel_cfg):
    """Map the calibration panel quad into a new frame using ORB + homography.

    This handles moderate camera translation, rotation, scale and perspective
    changes. It is not intended for very large viewpoint changes or a heavily
    occluded device.
    """
    if not bool(panel_cfg.get("registration_enabled", True)):
        return None, 0.0, {"error": "registration disabled"}

    reference = _reference_features(panel_cfg)
    if reference is None:
        return None, 0.0, {"error": "reference image/features unavailable"}

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(
        int(panel_cfg.get("registration_nfeatures", 1200))
    )
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    if descriptors is None or len(keypoints) < 8:
        return None, 0.0, {"error": "current frame has too few features"}

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    try:
        pairs = matcher.knnMatch(reference["descriptors"], descriptors, k=2)
    except cv2.error as exc:
        return None, 0.0, {"error": "matcher failed: {}".format(exc)}

    ratio_test = float(panel_cfg.get("registration_ratio_test", 0.75))
    good = []
    for pair in pairs:
        if len(pair) < 2:
            continue
        first, second = pair[0], pair[1]
        if first.distance < ratio_test * second.distance:
            good.append(first)

    min_matches = int(panel_cfg.get("registration_min_matches", 16))
    if len(good) < min_matches:
        return None, 0.0, {
            "error": "not enough matches",
            "matches": len(good),
        }

    src_points = np.float32([
        reference["keypoints"][match.queryIdx].pt for match in good
    ]).reshape(-1, 1, 2)
    dst_points = np.float32([
        keypoints[match.trainIdx].pt for match in good
    ]).reshape(-1, 1, 2)

    homography, mask = cv2.findHomography(
        src_points,
        dst_points,
        cv2.RANSAC,
        4.0,
    )
    if homography is None or mask is None:
        return None, 0.0, {"error": "homography failed", "matches": len(good)}

    inliers = int(mask.ravel().sum())
    inlier_ratio = float(inliers) / float(max(1, len(good)))
    min_inliers = int(panel_cfg.get("registration_min_inliers", 8))
    min_inlier_ratio = float(panel_cfg.get("registration_min_inlier_ratio", 0.30))
    if inliers < min_inliers or inlier_ratio < min_inlier_ratio:
        return None, inlier_ratio, {
            "error": "not enough homography inliers",
            "matches": len(good),
            "inliers": inliers,
            "inlier_ratio": inlier_ratio,
        }

    source_quad = reference["quad"].reshape(-1, 1, 2)
    transformed = cv2.perspectiveTransform(source_quad, homography).reshape(4, 2)
    transformed = order_points(transformed)

    if not _valid_quad(
        transformed,
        frame.shape,
        min_area_ratio=float(panel_cfg.get("min_area_ratio", 0.05)) * 0.45,
        max_area_ratio=float(panel_cfg.get("max_area_ratio", 0.92)),
    ):
        return None, inlier_ratio, {
            "error": "registered quad is invalid",
            "matches": len(good),
            "inliers": inliers,
            "inlier_ratio": inlier_ratio,
        }

    return transformed, inlier_ratio, {
        "matches": len(good),
        "inliers": inliers,
        "inlier_ratio": inlier_ratio,
    }


def find_marker_quad(frame, marker_cfg):
    """Detect four colored markers whose centers represent panel corners.

    The option is disabled by default. Place four same-colored square stickers
    at the four LCD corners and configure the HSV range before enabling it.
    """
    if not marker_cfg or not bool(marker_cfg.get("enabled", False)):
        return None, 0.0

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.asarray(marker_cfg.get("hsv_lower", [90, 70, 40]), dtype=np.uint8)
    upper = np.asarray(marker_cfg.get("hsv_upper", [140, 255, 255]), dtype=np.uint8)
    binary = cv2.inRange(hsv, lower, upper)
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8),
        iterations=1,
    )
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        np.ones((7, 7), np.uint8),
        iterations=2,
    )

    found = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = found[0] if len(found) == 2 else found[1]
    frame_area = float(frame.shape[0] * frame.shape[1])
    min_ratio = float(marker_cfg.get("min_area_ratio", 0.0002))
    max_ratio = float(marker_cfg.get("max_area_ratio", 0.03))

    candidates = []
    for contour in contours:
        area = abs(cv2.contourArea(contour))
        ratio = area / frame_area
        if ratio < min_ratio or ratio > max_ratio:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 5:
            continue
        squareness = min(w, h) / float(max(w, h))
        if squareness < 0.45:
            continue
        candidates.append((area * squareness, (x + w / 2.0, y + h / 2.0)))

    if len(candidates) < 4:
        return None, 0.0
    candidates.sort(key=lambda item: item[0], reverse=True)
    centers = np.asarray([item[1] for item in candidates[:4]], dtype=np.float32)
    quad = order_points(centers)
    if not _valid_quad(quad, frame.shape, 0.01, 0.95):
        return None, 0.0
    return quad, float(sum(item[0] for item in candidates[:4]))


def locate_panel(frame, panel_cfg):
    """Locate the LCD using markers, registration, contour, then fallback."""
    marker_quad, marker_score = find_marker_quad(
        frame,
        panel_cfg.get("markers", {}),
    )
    if marker_quad is not None:
        return marker_quad, "markers", marker_score, {"marker_score": marker_score}

    registered, registration_score, registration_details = register_panel_quad(
        frame,
        panel_cfg,
    )
    if registered is not None:
        return registered, "registration", registration_score, registration_details

    contour_quad, contour_score = find_panel_quad(
        frame,
        target_aspect=float(panel_cfg.get("target_aspect", 1.38)),
        min_area_ratio=float(panel_cfg.get("min_area_ratio", 0.05)),
        max_area_ratio=float(panel_cfg.get("max_area_ratio", 0.92)),
    )
    if contour_quad is not None:
        return contour_quad, "auto", contour_score, {
            "contour_score": contour_score,
            "registration_error": registration_details.get("error"),
        }

    static_quad = fallback_quad(frame, panel_cfg)
    if static_quad is not None:
        return static_quad, "fallback", -1.0, {
            "registration_error": registration_details.get("error"),
        }

    return None, "none", -1e9, {
        "registration_error": registration_details.get("error"),
    }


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
