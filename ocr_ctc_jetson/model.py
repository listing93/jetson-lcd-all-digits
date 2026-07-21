# -*- coding: utf-8 -*-

import torch.nn as nn

from .charset import num_classes


class NanoCTCOCR(nn.Module):
    """
    Small recognition-only CNN+CTC model for Jetson Nano.

    Input:
        batch x 1 x 32 x 160

    Output:
        time x batch x classes
    """

    def __init__(self):
        super(NanoCTCOCR, self).__init__()

        self.backbone = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),

            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),

            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),

            nn.Conv2d(64, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),

            nn.Conv2d(96, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        self.temporal = nn.Sequential(
            nn.Conv1d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.10),

            nn.Conv1d(128, 96, 3, padding=1, bias=False),
            nn.BatchNorm1d(96),
            nn.ReLU(inplace=True),
        )

        self.classifier = nn.Conv1d(
            96,
            num_classes(),
            kernel_size=1,
        )

    def forward(self, images):
        features = self.backbone(images)
        features = features.mean(dim=2)
        features = self.temporal(features)
        logits = self.classifier(features)
        return logits.permute(2, 0, 1).contiguous()

    def freeze_backbone(self):
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

    def unfreeze_backbone(self):
        for parameter in self.backbone.parameters():
            parameter.requires_grad = True
