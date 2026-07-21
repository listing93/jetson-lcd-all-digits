# -*- coding: utf-8 -*-

import argparse

import cv2
import numpy as np
import torch

from .charset import decode_indices
from .data import resize_and_pad
from .model import NanoCTCOCR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        required=True,
    )
    parser.add_argument(
        "--image",
        required=True,
    )
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
    )

    input_height = int(
        checkpoint.get("input_height", 32)
    )
    input_width = int(
        checkpoint.get("input_width", 160)
    )

    model = NanoCTCOCR().to(device)
    model.load_state_dict(
        checkpoint["model_state"]
    )
    model.eval()

    image = cv2.imread(
        args.image,
        cv2.IMREAD_GRAYSCALE,
    )
    if image is None:
        raise RuntimeError(
            "Cannot read {}".format(args.image)
        )

    image = resize_and_pad(
        image,
        input_height,
        input_width,
    )
    image = image.astype(np.float32) / 255.0
    image = (image - 0.5) / 0.5

    tensor = torch.from_numpy(
        image[None, None, :, :]
    ).to(device)

    with torch.no_grad():
        logits = model(tensor)

    best = logits.argmax(dim=2)
    indices = best[:, 0].cpu().tolist()
    prediction = decode_indices(indices)

    print("prediction={}".format(prediction))


if __name__ == "__main__":
    main()
