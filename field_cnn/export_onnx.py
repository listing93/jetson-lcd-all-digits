# -*- coding: utf-8 -*-

import argparse
import os

import torch

from .model import FieldMultiHeadCNN
from .specs import FIELD_SPECS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--field",
        required=True,
        choices=["temperature", "time", "humidity"],
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--opset", type=int, default=11)
    args = parser.parse_args()

    spec = FIELD_SPECS[args.field]
    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
    )

    model = FieldMultiHeadCNN(spec["head_classes"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    height, width = spec["input_size"]
    dummy = torch.randn(1, 1, height, width)

    output_names = [
        "head_{}".format(index + 1)
        for index in range(len(spec["head_classes"]))
    ]
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        args.output,
        input_names=["input"],
        output_names=output_names,
        opset_version=args.opset,
        do_constant_folding=True,
        dynamic_axes={
            "input": {0: "batch"},
            **{
                name: {0: "batch"}
                for name in output_names
            },
        },
    )
    print("已輸出：{}".format(args.output))


if __name__ == "__main__":
    main()
