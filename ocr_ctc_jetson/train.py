# -*- coding: utf-8 -*-

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .charset import BLANK_INDEX, CHARACTERS, decode_indices
from .data import (
    LCDDataset,
    collate_ctc,
    read_rows,
    split_by_session,
)
from .model import NanoCTCOCR


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def greedy_decode(logits):
    best = logits.argmax(dim=2)
    outputs = []

    for batch_index in range(best.shape[1]):
        indices = best[:, batch_index].detach().cpu().tolist()
        outputs.append(decode_indices(indices))

    return outputs


def edit_distance(left, right):
    previous = list(range(len(right) + 1))

    for left_index, left_character in enumerate(left, 1):
        current = [left_index]

        for right_index, right_character in enumerate(right, 1):
            current.append(min(
                current[right_index - 1] + 1,
                previous[right_index] + 1,
                previous[right_index - 1]
                + (left_character != right_character),
            ))

        previous = current

    return previous[-1]


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    sample_count = 0
    exact_correct = 0
    total_characters = 0
    total_edit = 0
    prediction_rows = []

    for images, targets, target_lengths, texts in loader:
        images = images.to(device)
        targets = targets.to(device)
        target_lengths = target_lengths.to(device)

        if training:
            optimizer.zero_grad()

        logits = model(images)
        input_lengths = torch.full(
            (images.size(0),),
            logits.size(0),
            dtype=torch.long,
            device=device,
        )

        loss = criterion(
            logits.log_softmax(2),
            targets,
            input_lengths,
            target_lengths,
        )

        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                5.0,
            )
            optimizer.step()

        batch_size = images.size(0)
        total_loss += float(loss.item()) * batch_size
        sample_count += batch_size

        predictions = greedy_decode(logits)

        for target_text, prediction in zip(texts, predictions):
            if target_text == prediction:
                exact_correct += 1

            total_characters += max(1, len(target_text))
            total_edit += edit_distance(
                target_text,
                prediction,
            )

            prediction_rows.append({
                "target": target_text,
                "prediction": prediction,
                "correct": target_text == prediction,
            })

    exact_accuracy = (
        float(exact_correct) / max(1, sample_count)
    )
    character_accuracy = max(
        0.0,
        1.0
        - float(total_edit)
        / max(1, total_characters),
    )

    return {
        "loss": total_loss / max(1, sample_count),
        "exact_accuracy": exact_accuracy,
        "character_accuracy": character_accuracy,
        "sample_count": sample_count,
        "predictions": prediction_rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="datasets/field_cnn",
    )
    parser.add_argument(
        "--field",
        default="temperature",
        choices=[
            "temperature",
            "time",
            "humidity",
            "all",
        ],
    )
    parser.add_argument(
        "--output",
        default="models/ctc_ocr_jetson",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--input-height",
        type=int,
        default=32,
    )
    parser.add_argument(
        "--input-width",
        type=int,
        default=160,
    )
    parser.add_argument(
        "--init-checkpoint",
        default=None,
    )
    parser.add_argument(
        "--freeze-backbone-epochs",
        type=int,
        default=0,
    )
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output, exist_ok=True)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")

    print("device={}".format(device))
    print("torch={}".format(torch.__version__))
    print("characters={}".format(CHARACTERS))

    rows = read_rows(
        args.dataset,
        args.field,
    )
    splits = split_by_session(
        rows,
        args.seed,
    )

    for split_name in ("train", "val", "test"):
        session_count = len(set(
            row["session_id"]
            for row in splits[split_name]
        ))
        print(
            "{}: {} images, {} sessions".format(
                split_name,
                len(splits[split_name]),
                session_count,
            )
        )

    train_loader = DataLoader(
        LCDDataset(
            splits["train"],
            True,
            args.input_height,
            args.input_width,
        ),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_ctc,
    )
    val_loader = DataLoader(
        LCDDataset(
            splits["val"],
            False,
            args.input_height,
            args.input_width,
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_ctc,
    )
    test_loader = DataLoader(
        LCDDataset(
            splits["test"],
            False,
            args.input_height,
            args.input_width,
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_ctc,
    )

    model = NanoCTCOCR().to(device)

    if args.init_checkpoint:
        checkpoint = torch.load(
            args.init_checkpoint,
            map_location=device,
        )
        model.load_state_dict(
            checkpoint["model_state"]
        )
        print(
            "loaded={}".format(args.init_checkpoint)
        )

    if args.freeze_backbone_epochs > 0:
        model.freeze_backbone()

    optimizer = torch.optim.Adam(
        filter(
            lambda parameter: parameter.requires_grad,
            model.parameters(),
        ),
        lr=args.learning_rate,
        weight_decay=1e-5,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=4,
    )
    criterion = nn.CTCLoss(
        blank=BLANK_INDEX,
        zero_infinity=True,
    )

    best_path = os.path.join(
        args.output,
        "{}_best.pt".format(args.field),
    )
    history_path = os.path.join(
        args.output,
        "{}_history.json".format(args.field),
    )
    best_accuracy = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        if (
            args.freeze_backbone_epochs > 0
            and epoch == args.freeze_backbone_epochs + 1
        ):
            model.unfreeze_backbone()
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=args.learning_rate * 0.25,
                weight_decay=1e-5,
            )
            print("backbone_unfrozen")

        started = time.time()

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
        )

        with torch.no_grad():
            val_metrics = run_epoch(
                model,
                val_loader,
                criterion,
                device,
                None,
            )

        scheduler.step(
            val_metrics["exact_accuracy"]
        )

        print(
            "epoch={:03d} seconds={:.1f} "
            "train_loss={:.4f} train_exact={:.4f} "
            "val_loss={:.4f} val_exact={:.4f} "
            "val_char={:.4f}".format(
                epoch,
                time.time() - started,
                train_metrics["loss"],
                train_metrics["exact_accuracy"],
                val_metrics["loss"],
                val_metrics["exact_accuracy"],
                val_metrics["character_accuracy"],
            )
        )

        history.append({
            "epoch": epoch,
            "train": {
                "loss": train_metrics["loss"],
                "exact_accuracy": train_metrics[
                    "exact_accuracy"
                ],
                "character_accuracy": train_metrics[
                    "character_accuracy"
                ],
            },
            "val": {
                "loss": val_metrics["loss"],
                "exact_accuracy": val_metrics[
                    "exact_accuracy"
                ],
                "character_accuracy": val_metrics[
                    "character_accuracy"
                ],
            },
        })

        if (
            val_metrics["exact_accuracy"]
            > best_accuracy
        ):
            best_accuracy = val_metrics[
                "exact_accuracy"
            ]

            torch.save({
                "model_state": model.state_dict(),
                "epoch": epoch,
                "field": args.field,
                "characters": CHARACTERS,
                "input_height": args.input_height,
                "input_width": args.input_width,
                "val_metrics": {
                    "loss": val_metrics["loss"],
                    "exact_accuracy": val_metrics[
                        "exact_accuracy"
                    ],
                    "character_accuracy": val_metrics[
                        "character_accuracy"
                    ],
                },
            }, best_path)

        with open(history_path, "w") as handle:
            json.dump(history, handle, indent=2)

    checkpoint = torch.load(
        best_path,
        map_location=device,
    )
    model.load_state_dict(
        checkpoint["model_state"]
    )

    with torch.no_grad():
        test_metrics = run_epoch(
            model,
            test_loader,
            criterion,
            device,
            None,
        )

    test_summary = {
        "loss": test_metrics["loss"],
        "exact_accuracy": test_metrics[
            "exact_accuracy"
        ],
        "character_accuracy": test_metrics[
            "character_accuracy"
        ],
        "sample_count": test_metrics[
            "sample_count"
        ],
    }

    metrics_path = os.path.join(
        args.output,
        "{}_test_metrics.json".format(args.field),
    )
    predictions_path = os.path.join(
        args.output,
        "{}_test_predictions.json".format(args.field),
    )

    with open(metrics_path, "w") as handle:
        json.dump(test_summary, handle, indent=2)

    with open(predictions_path, "w") as handle:
        json.dump(
            test_metrics["predictions"],
            handle,
            indent=2,
        )

    print("best_model={}".format(best_path))
    print("test_metrics={}".format(test_summary))


if __name__ == "__main__":
    main()
