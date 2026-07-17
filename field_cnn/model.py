# -*- coding: utf-8 -*-

import torch
import torch.nn as nn


class FieldMultiHeadCNN(nn.Module):
    def __init__(self, head_classes):
        super(FieldMultiHeadCNN, self).__init__()

        self.backbone = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((4, 8)),
        )

        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Linear(96 * 4 * 8, 192),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.20),
        )

        self.heads = nn.ModuleList([
            nn.Linear(192, int(class_count))
            for class_count in head_classes
        ])

    def forward(self, x):
        features = self.backbone(x)
        embedding = self.embedding(features)
        return tuple(head(embedding) for head in self.heads)
