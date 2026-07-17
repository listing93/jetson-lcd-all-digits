# -*- coding: utf-8 -*-
from __future__ import print_function

import os
import cv2
import numpy as np

_MODEL_CACHE = {}


def _softmax(values):
    values = values.astype(np.float32)
    values = values - np.max(values)
    exp_values = np.exp(values)
    return exp_values / max(1e-12, float(np.sum(exp_values)))


def _conv2d_same(x, weight, bias):
    # x: C,H,W; weight: O,C,3,3
    c, h, w = x.shape
    out_channels, in_channels, kh, kw = weight.shape
    if c != in_channels:
        raise ValueError("CNN channel mismatch")
    ph = kh // 2
    pw = kw // 2
    padded = np.pad(x, ((0, 0), (ph, ph), (pw, pw)), mode="reflect")
    shape = (h, w, c, kh, kw)
    strides = (
        padded.strides[1], padded.strides[2], padded.strides[0],
        padded.strides[1], padded.strides[2],
    )
    patches = np.lib.stride_tricks.as_strided(
        padded, shape=shape, strides=strides, writeable=False
    )
    # h,w,c,kh,kw x o,c,kh,kw -> o,h,w
    output = np.einsum("hwcij,ocij->ohw", patches, weight, optimize=True)
    output += bias[:, None, None]
    return output.astype(np.float32)


def _max_pool2x2(x):
    channels, height, width = x.shape
    height = height - (height % 2)
    width = width - (width % 2)
    x = x[:, :height, :width]
    x = x.reshape(channels, height // 2, 2, width // 2, 2)
    return x.max(axis=(2, 4))


def _preprocess(image):
    if image is None or image.size == 0:
        raise ValueError("empty digit crop")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    gray = cv2.resize(gray, (20, 32), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    low = float(np.percentile(gray, 3))
    high = float(np.percentile(gray, 96))
    if high - low < 10.0:
        high = low + 10.0
    darkness = (high - gray.astype(np.float32)) / (high - low)
    darkness = np.clip(darkness, 0.0, 1.0)
    return darkness[None, :, :].astype(np.float32)


class TinySevenSegmentCNN(object):
    def __init__(self, model_path):
        data = np.load(model_path, allow_pickle=False)
        self.conv1_w = data["conv1_w"].astype(np.float32)
        self.conv1_b = data["conv1_b"].astype(np.float32)
        self.conv2_w = data["conv2_w"].astype(np.float32)
        self.conv2_b = data["conv2_b"].astype(np.float32)
        self.fc1_w = data["fc1_w"].astype(np.float32)
        self.fc1_b = data["fc1_b"].astype(np.float32)
        self.fc2_w = data["fc2_w"].astype(np.float32)
        self.fc2_b = data["fc2_b"].astype(np.float32)
        self.classes = [str(item) for item in data["classes"].tolist()]

    def predict(self, image, allow_blank=False):
        x = _preprocess(image)
        x = np.maximum(_conv2d_same(x, self.conv1_w, self.conv1_b), 0.0)
        x = _max_pool2x2(x)
        x = np.maximum(_conv2d_same(x, self.conv2_w, self.conv2_b), 0.0)
        x = _max_pool2x2(x)
        x = x.reshape(-1)
        x = np.maximum(np.dot(self.fc1_w, x) + self.fc1_b, 0.0)
        logits = np.dot(self.fc2_w, x) + self.fc2_b
        probabilities = _softmax(logits)

        allowed = list(range(len(self.classes)))
        if not allow_blank:
            allowed = list(range(1, len(self.classes)))
        allowed_probs = probabilities[allowed]
        order = np.argsort(allowed_probs)[::-1]
        best_index = allowed[int(order[0])]
        second_index = allowed[int(order[1])] if len(order) > 1 else best_index
        best_label = self.classes[best_index]
        second_label = self.classes[second_index]
        digit = "blank" if best_label == "blank" else int(best_label)
        runner_up = "blank" if second_label == "blank" else int(second_label)
        confidence = float(probabilities[best_index])
        margin = float(probabilities[best_index] - probabilities[second_index])
        return {
            "digit": digit,
            "confidence": confidence,
            "runner_up": runner_up,
            "cnn_margin": margin,
            "cnn_probabilities": {
                self.classes[index]: float(probabilities[index])
                for index in range(len(self.classes))
            },
            "backend": "cnn",
            "gray": (_preprocess(image)[0] * 255.0).astype(np.uint8),
            "binary": None,
            "bits": (),
            "scores": [],
            "hamming": None,
            "raw_winner": digit,
            "pairwise_override": None,
            "pairwise_adjusted": False,
        }


def get_model(model_path):
    absolute = model_path
    if not os.path.isabs(absolute):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        absolute = os.path.join(project_root, absolute)
    absolute = os.path.abspath(absolute)
    model = _MODEL_CACHE.get(absolute)
    if model is None:
        if not os.path.isfile(absolute):
            raise IOError("CNN model not found: {}".format(absolute))
        model = TinySevenSegmentCNN(absolute)
        _MODEL_CACHE[absolute] = model
    return model


def decode_digit_cnn(image, model_path, allow_blank=False):
    return get_model(model_path).predict(image, allow_blank=allow_blank)
