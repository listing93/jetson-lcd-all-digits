# -*- coding: utf-8 -*-

import csv
import hashlib
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .specs import FIELD_SPECS, encode_label


def resize_with_padding(gray, target_height, target_width):
    height, width = gray.shape[:2]
    scale = min(
        float(target_width) / max(1, width),
        float(target_height) / max(1, height),
    )
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = cv2.resize(
        gray,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
    )

    canvas = np.full(
        (target_height, target_width),
        int(np.median(gray)),
        dtype=np.uint8,
    )
    left = (target_width - new_width) // 2
    top = (target_height - new_height) // 2
    canvas[top:top + new_height, left:left + new_width] = resized
    return canvas


def add_glare(image, rng):
    output = image.astype(np.float32)
    height, width = output.shape
    overlay = np.zeros_like(output)

    center = (
        rng.randint(0, max(0, width - 1)),
        rng.randint(0, max(0, height - 1)),
    )
    axes = (
        rng.randint(max(3, width // 12), max(4, width // 3)),
        rng.randint(max(3, height // 12), max(4, height // 2)),
    )
    angle = rng.uniform(0.0, 180.0)
    cv2.ellipse(
        overlay,
        center,
        axes,
        angle,
        0,
        360,
        255,
        -1,
    )
    overlay = cv2.GaussianBlur(
        overlay,
        (0, 0),
        sigmaX=max(2.0, width * 0.04),
    )
    alpha = rng.uniform(0.05, 0.30)
    output = output * (1.0 - alpha * overlay / 255.0) + 255.0 * (
        alpha * overlay / 255.0
    )
    return np.clip(output, 0, 255).astype(np.uint8)


def augment_image(image):
    rng = random.Random()
    output = image.copy()

    if rng.random() < 0.75:
        alpha = rng.uniform(0.75, 1.30)
        beta = rng.uniform(-25.0, 25.0)
        output = np.clip(
            output.astype(np.float32) * alpha + beta,
            0,
            255,
        ).astype(np.uint8)

    if rng.random() < 0.55:
        gamma = rng.uniform(0.65, 1.45)
        lookup = np.array([
            np.clip((index / 255.0) ** gamma * 255.0, 0, 255)
            for index in range(256)
        ], dtype=np.uint8)
        output = cv2.LUT(output, lookup)

    if rng.random() < 0.40:
        output = add_glare(output, rng)

    if rng.random() < 0.35:
        kernel = rng.choice([3, 5])
        output = cv2.GaussianBlur(output, (kernel, kernel), 0)

    if rng.random() < 0.45:
        height, width = output.shape
        dx = rng.uniform(-0.035, 0.035) * width
        dy = rng.uniform(-0.045, 0.045) * height
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        output = cv2.warpAffine(
            output,
            matrix,
            (width, height),
            borderMode=cv2.BORDER_REPLICATE,
        )

    if rng.random() < 0.30:
        noise = np.random.normal(
            0.0,
            rng.uniform(2.0, 8.0),
            output.shape,
        )
        output = np.clip(
            output.astype(np.float32) + noise,
            0,
            255,
        ).astype(np.uint8)

    return output


def split_for_session(session_id, seed=2026):
    token = "{}:{}".format(seed, session_id).encode("utf-8")
    digest = hashlib.sha1(token).hexdigest()
    value = int(digest[:8], 16) / float(0xFFFFFFFF)
    if value < 0.70:
        return "train"
    if value < 0.85:
        return "val"
    return "test"


def load_rows(dataset_root, field, split, seed=2026):
    csv_path = os.path.join(dataset_root, "labels.csv")
    rows = []
    with open(csv_path, "r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("field") != field:
                continue
            if split_for_session(row.get("session_id", ""), seed) != split:
                continue
            rows.append(row)
    return rows


class FieldDataset(Dataset):
    def __init__(
        self,
        dataset_root,
        field,
        split,
        augment=False,
        split_seed=2026,
    ):
        self.dataset_root = dataset_root
        self.field = field
        self.split = split
        self.augment = bool(augment)
        self.spec = FIELD_SPECS[field]
        self.rows = load_rows(
            dataset_root,
            field,
            split,
            seed=split_seed,
        )

        if not self.rows:
            raise RuntimeError(
                "沒有 {} / {} 資料；請增加不同 session".format(
                    field, split
                )
            )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = os.path.join(self.dataset_root, row["image"])
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError("無法讀取 {}".format(path))

        target_height, target_width = self.spec["input_size"]
        image = resize_with_padding(
            image,
            target_height,
            target_width,
        )
        if self.augment:
            image = augment_image(image)

        image = image.astype(np.float32) / 255.0
        image = (image - 0.5) / 0.5
        tensor = torch.from_numpy(image[None, :, :])

        labels = []
        for head_index in range(len(self.spec["head_classes"])):
            value = row["d{}".format(head_index + 1)]
            labels.append(
                encode_label(self.field, head_index, value)
            )

        return tensor, tuple(
            torch.tensor(value, dtype=torch.long)
            for value in labels
        ), row["value_text"], row["session_id"]
