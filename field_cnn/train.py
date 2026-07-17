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

from .dataset import FieldDataset
from .model import FieldMultiHeadCNN
from .specs import FIELD_SPECS


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sequence_accuracy(logits, targets):
    predictions = [
        output.argmax(dim=1)
        for output in logits
    ]
    correct = torch.ones_like(targets[0], dtype=torch.bool)
    head_correct = []
    for prediction, target in zip(predictions, targets):
        matches = prediction.eq(target)
        correct = correct & matches
        head_correct.append(matches.float().sum().item())
    return correct.float().sum().item(), head_correct


def run_epoch(model, loader, optimizer, device):
    training = optimizer is not None
    model.train(training)

    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_samples = 0
    total_sequences = 0.0
    total_head_correct = None

    for images, targets, value_text, session_ids in loader:
        _ = value_text
        _ = session_ids
        images = images.to(device)
        targets = tuple(target.to(device) for target in targets)

        if training:
            optimizer.zero_grad()

        logits = model(images)
        loss = sum(
            criterion(output, target)
            for output, target in zip(logits, targets)
        )

        if training:
            loss.backward()
            optimizer.step()

        batch_size = images.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        seq_correct, head_correct = sequence_accuracy(
            logits, targets
        )
        total_sequences += seq_correct
        if total_head_correct is None:
            total_head_correct = [0.0] * len(head_correct)
        for index, value in enumerate(head_correct):
            total_head_correct[index] += value

    return {
        "loss": total_loss / max(1, total_samples),
        "sequence_accuracy": total_sequences / max(1, total_samples),
        "head_accuracy": [
            value / max(1, total_samples)
            for value in (total_head_correct or [])
        ],
        "samples": total_samples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--field",
        required=True,
        choices=["temperature", "time", "humidity"],
    )
    parser.add_argument(
        "--dataset",
        default="datasets/field_cnn",
    )
    parser.add_argument("--output", default="models/field_cnn")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    spec = FIELD_SPECS[args.field]

    train_dataset = FieldDataset(
        args.dataset,
        args.field,
        "train",
        augment=True,
        split_seed=args.seed,
    )
    val_dataset = FieldDataset(
        args.dataset,
        args.field,
        "val",
        augment=False,
        split_seed=args.seed,
    )
    test_dataset = FieldDataset(
        args.dataset,
        args.field,
        "test",
        augment=False,
        split_seed=args.seed,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )

    model = FieldMultiHeadCNN(spec["head_classes"]).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-5,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=4,
    )

    os.makedirs(args.output, exist_ok=True)
    best_path = os.path.join(
        args.output,
        "{}_multihead_best.pt".format(args.field),
    )
    history_path = os.path.join(
        args.output,
        "{}_history.json".format(args.field),
    )

    history = []
    best_accuracy = -1.0

    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
        )
        with torch.no_grad():
            val_metrics = run_epoch(
                model,
                val_loader,
                None,
                device,
            )

        scheduler.step(val_metrics["sequence_accuracy"])
        item = {
            "epoch": epoch,
            "seconds": time.time() - started,
            "train": train_metrics,
            "val": val_metrics,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(item)

        print(
            "epoch={:03d} train_loss={:.4f} train_seq={:.4f} "
            "val_loss={:.4f} val_seq={:.4f}".format(
                epoch,
                train_metrics["loss"],
                train_metrics["sequence_accuracy"],
                val_metrics["loss"],
                val_metrics["sequence_accuracy"],
            )
        )

        if val_metrics["sequence_accuracy"] > best_accuracy:
            best_accuracy = val_metrics["sequence_accuracy"]
            torch.save({
                "field": args.field,
                "head_classes": spec["head_classes"],
                "input_size": spec["input_size"],
                "model_state": model.state_dict(),
                "epoch": epoch,
                "val_metrics": val_metrics,
            }, best_path)

        with open(history_path, "w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    with torch.no_grad():
        test_metrics = run_epoch(
            model,
            test_loader,
            None,
            device,
        )

    result_path = os.path.join(
        args.output,
        "{}_test_metrics.json".format(args.field),
    )
    with open(result_path, "w", encoding="utf-8") as handle:
        json.dump(test_metrics, handle, indent=2)

    print("best_model={}".format(best_path))
    print("test_metrics={}".format(test_metrics))


if __name__ == "__main__":
    main()
