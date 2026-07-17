# -*- coding: utf-8 -*-

import argparse

import cv2
import torch

from .dataset import resize_with_padding
from .model import FieldMultiHeadCNN
from .specs import FIELD_SPECS, decode_prediction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--field",
        required=True,
        choices=["temperature", "time", "humidity"],
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    spec = FIELD_SPECS[args.field]
    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
    )

    model = FieldMultiHeadCNN(spec["head_classes"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    image = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError("無法讀取 {}".format(args.image))

    height, width = spec["input_size"]
    image = resize_with_padding(image, height, width)
    image = image.astype("float32") / 255.0
    image = (image - 0.5) / 0.5
    tensor = torch.from_numpy(image[None, None, :, :])

    with torch.no_grad():
        logits = model(tensor)

    values = [
        int(output.argmax(dim=1).item())
        for output in logits
    ]
    print("heads={}".format(values))
    print("value={}".format(
        decode_prediction(args.field, values)
    ))


if __name__ == "__main__":
    main()
