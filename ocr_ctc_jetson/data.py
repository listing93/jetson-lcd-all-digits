# -*- coding: utf-8 -*-

import csv
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .charset import encode_text


def read_rows(dataset_root, field):
    csv_path = os.path.join(dataset_root, "labels.csv")
    if not os.path.isfile(csv_path):
        raise RuntimeError("Cannot find {}".format(csv_path))

    rows = []
    with open(csv_path, "r") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            current_field = row.get("field", "").strip()
            if field != "all" and current_field != field:
                continue

            image_relative = row.get("image", "").strip()
            value_text = row.get("value_text", "").strip()
            session_id = row.get("session_id", "").strip()

            if not image_relative or not value_text or not session_id:
                continue

            image_path = os.path.join(
                dataset_root,
                image_relative,
            )
            if not os.path.isfile(image_path):
                continue

            row["_image_path"] = image_path
            rows.append(row)

    if not rows:
        raise RuntimeError(
            "No usable rows found for field {}".format(field)
        )

    return rows


def split_by_session(rows, seed):
    sessions = sorted(set(
        row["session_id"]
        for row in rows
    ))

    if len(sessions) < 3:
        raise RuntimeError(
            "At least 3 sessions are required. Current={}".format(
                len(sessions)
            )
        )

    rng = random.Random(seed)
    rng.shuffle(sessions)

    session_count = len(sessions)
    train_count = max(1, int(session_count * 0.70))
    val_count = max(1, int(session_count * 0.15))

    if train_count + val_count >= session_count:
        train_count = max(1, session_count - 2)
        val_count = 1

    train_sessions = set(sessions[:train_count])
    val_sessions = set(
        sessions[train_count:train_count + val_count]
    )
    test_sessions = set(
        sessions[train_count + val_count:]
    )

    splits = {
        "train": [],
        "val": [],
        "test": [],
    }

    for row in rows:
        session_id = row["session_id"]
        if session_id in train_sessions:
            splits["train"].append(row)
        elif session_id in val_sessions:
            splits["val"].append(row)
        elif session_id in test_sessions:
            splits["test"].append(row)

    return splits


def resize_and_pad(gray, output_height, output_width):
    height, width = gray.shape[:2]

    scale = min(
        float(output_width) / max(1, width),
        float(output_height) / max(1, height),
    )
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))

    interpolation = (
        cv2.INTER_AREA
        if scale < 1.0
        else cv2.INTER_CUBIC
    )
    resized = cv2.resize(
        gray,
        (resized_width, resized_height),
        interpolation=interpolation,
    )

    background = int(np.median(gray))
    canvas = np.full(
        (output_height, output_width),
        background,
        dtype=np.uint8,
    )

    left = (output_width - resized_width) // 2
    top = (output_height - resized_height) // 2

    canvas[
        top:top + resized_height,
        left:left + resized_width,
    ] = resized

    return canvas


def augment_image(image):
    output = image.copy()

    if random.random() < 0.75:
        alpha = random.uniform(0.80, 1.20)
        beta = random.uniform(-18.0, 18.0)
        output = np.clip(
            output.astype(np.float32) * alpha + beta,
            0,
            255,
        ).astype(np.uint8)

    if random.random() < 0.30:
        output = cv2.GaussianBlur(
            output,
            (3, 3),
            0,
        )

    if random.random() < 0.40:
        height, width = output.shape[:2]
        dx = random.uniform(-0.025, 0.025) * width
        dy = random.uniform(-0.050, 0.050) * height
        matrix = np.float32([
            [1.0, 0.0, dx],
            [0.0, 1.0, dy],
        ])
        output = cv2.warpAffine(
            output,
            matrix,
            (width, height),
            borderMode=cv2.BORDER_REPLICATE,
        )

    if random.random() < 0.25:
        noise = np.random.normal(
            0.0,
            random.uniform(1.0, 5.0),
            output.shape,
        )
        output = np.clip(
            output.astype(np.float32) + noise,
            0,
            255,
        ).astype(np.uint8)

    return output


class LCDDataset(Dataset):
    def __init__(
        self,
        rows,
        augment,
        input_height,
        input_width,
    ):
        self.rows = list(rows)
        self.augment = bool(augment)
        self.input_height = int(input_height)
        self.input_width = int(input_width)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        image = cv2.imread(
            row["_image_path"],
            cv2.IMREAD_GRAYSCALE,
        )
        if image is None:
            raise RuntimeError(
                "Cannot read {}".format(row["_image_path"])
            )

        image = resize_and_pad(
            image,
            self.input_height,
            self.input_width,
        )

        if self.augment:
            image = augment_image(image)

        image = image.astype(np.float32) / 255.0
        image = (image - 0.5) / 0.5
        image_tensor = torch.from_numpy(
            image[None, :, :]
        )

        text = row["value_text"].strip()
        target = torch.tensor(
            encode_text(text),
            dtype=torch.long,
        )

        return image_tensor, target, text


def collate_ctc(batch):
    images = torch.stack(
        [item[0] for item in batch],
        dim=0,
    )
    targets = torch.cat(
        [item[1] for item in batch],
        dim=0,
    )
    target_lengths = torch.tensor(
        [int(item[1].numel()) for item in batch],
        dtype=torch.long,
    )
    texts = [item[2] for item in batch]

    return images, targets, target_lengths, texts
