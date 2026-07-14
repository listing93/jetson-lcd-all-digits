# -*- coding: utf-8 -*-
from __future__ import print_function

import math
import cv2
import numpy as np


def quality_metrics(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    glare = float(np.mean(gray >= 245))
    dark = float(np.mean(gray <= 15))
    contrast = float(np.std(gray))
    score = math.log1p(max(blur, 0.0)) + 0.025 * contrast - 12.0 * glare - 6.0 * dark
    return {
        "blur": blur,
        "glare_ratio": glare,
        "dark_ratio": dark,
        "contrast": contrast,
        "score": float(score),
    }


def acceptable(metrics, min_blur=70.0, max_glare=0.08, max_dark=0.20):
    return (
        metrics["blur"] >= float(min_blur)
        and metrics["glare_ratio"] <= float(max_glare)
        and metrics["dark_ratio"] <= float(max_dark)
    )
