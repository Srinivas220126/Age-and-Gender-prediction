# model.py
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import (
    resnet18, ResNet18_Weights,
    resnet50, ResNet50_Weights,
    efficientnet_b0, EfficientNet_B0_Weights,
)


class MultiTaskModel(nn.Module):
    """
    Multi-task model for simultaneous age regression and gender classification.

    Supports three backbones:
        - resnet18      (fast, lightweight)
        - resnet50      (accurate, heavier)
        - efficientnet  (best accuracy/param ratio — recommended)

    Outputs:
        age_out    : scalar per sample (normalized age in [0, 1])
        gender_out : scalar per sample (raw logit, apply sigmoid for probability)
    """

    def __init__(self, backbone_name: str = "efficientnet", shared_dim: int = 512):
        super().__init__()

        if backbone_name == "resnet18":
            backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            feat_dim = backbone.fc.in_features
            backbone.fc = nn.Identity()

        elif backbone_name == "resnet50":
            backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
            feat_dim = backbone.fc.in_features
            backbone.fc = nn.Identity()

        elif backbone_name == "efficientnet":
            backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
            feat_dim = backbone.classifier[1].in_features
            backbone.classifier = nn.Identity()

        else:
            raise ValueError(f"Unsupported backbone: {backbone_name!r}. "
                             "Choose from 'resnet18', 'resnet50', 'efficientnet'.")

        self.backbone = backbone
        self.backbone_name = backbone_name

        # Shared representation layer
        self.shared_fc = nn.Sequential(
            nn.Linear(feat_dim, shared_dim),
            nn.BatchNorm1d(shared_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )

        # Age regression head
        self.age_fc = nn.Sequential(
            nn.Linear(shared_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )

        # Gender classification head
        self.gender_fc = nn.Sequential(
            nn.Linear(shared_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor):
        feats = self.backbone(x)
        shared = self.shared_fc(feats)
        age_out = self.age_fc(shared).squeeze(1)       # shape: (B,)
        gender_out = self.gender_fc(shared).squeeze(1) # shape: (B,), raw logits
        return age_out, gender_out

    def freeze_backbone(self):
        """Freeze all backbone parameters (for head-only training)."""
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze all backbone parameters (for full fine-tuning)."""
        for p in self.backbone.parameters():
            p.requires_grad = True
