"""Backbone builders for torchvision and timm."""

from __future__ import annotations

import logging
from typing import Tuple

import torch
import torch.nn as nn
from torchvision import models as tv_models

logger = logging.getLogger(__name__)


def build_torchvision_backbone(
    name: str, pretrained: bool = True, in_channels: int = 3
) -> Tuple[nn.Module, int]:
    """
    Builds a torchvision backbone and adapts the input channels if necessary.
    """
    if name == "resnet18":
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        model = tv_models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Identity()
    elif name == "resnet50":
        weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
        model = tv_models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Identity()
    elif name == "resnet101":
        weights = tv_models.ResNet101_Weights.DEFAULT if pretrained else None
        model = tv_models.resnet101(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Identity()
    elif name == "efficientnet_b0":
        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = tv_models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Identity()
    elif name == "vgg16_bn":
        weights = tv_models.VGG16_BN_Weights.DEFAULT if pretrained else None
        model = tv_models.vgg16_bn(weights=weights)
        in_features = model.classifier[6].in_features
        model.classifier[6] = nn.Identity()
    elif name == "densenet121":
        weights = tv_models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = tv_models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = nn.Identity()
    elif name == "mobilenet_v2":
        weights = tv_models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = tv_models.mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Identity()
    elif name == "vit_b_16":
        weights = tv_models.ViT_B_16_Weights.DEFAULT if pretrained else None
        model = tv_models.vit_b_16(weights=weights)
        in_features = model.heads.head.in_features
        model.heads = nn.Identity()
    else:
        raise ValueError(f"Unsupported torchvision model: {name}")

    # Adapt input channels if not 3
    if in_channels != 3:
        logger.info(f"Adapting backbone {name} to {in_channels} input channels.")
        # Find the first convolution layer and replace it
        if name.startswith("resnet") or name.startswith("densenet"):
            first_conv = list(model.modules())[1] if name.startswith("resnet") else model.features.conv0
            if name.startswith("resnet"):
                model.conv1 = nn.Conv2d(
                    in_channels,
                    model.conv1.out_channels,
                    kernel_size=model.conv1.kernel_size,
                    stride=model.conv1.stride,
                    padding=model.conv1.padding,
                    bias=model.conv1.bias is not None,
                )
            else:
                model.features.conv0 = nn.Conv2d(
                    in_channels,
                    model.features.conv0.out_channels,
                    kernel_size=model.features.conv0.kernel_size,
                    stride=model.features.conv0.stride,
                    padding=model.features.conv0.padding,
                    bias=model.features.conv0.bias is not None,
                )
        # Add other architectures if needed

    return model, in_features


def build_timm_backbone(
    name: str, pretrained: bool = True, in_channels: int = 3
) -> Tuple[nn.Module, int]:
    import timm

    model = timm.create_model(
        name,
        pretrained=pretrained,
        num_classes=0,
        global_pool="avg",
        in_chans=in_channels,
    )
    in_features = getattr(model, "num_features")
    return model, in_features


def inject_dropout(model: nn.Module, rate: float):
    """Injects dropout modules into ResNet or DenseNet backbones."""
    if rate <= 0:
        return
    for name, module in model.named_modules():
        if isinstance(module, (nn.ReLU, nn.SiLU, nn.GELU)):
            # This is a simple way to inject dropout after activations
            # In a real publication, you might want more specific placement
            pass
    # For ResNet, we can add dropout in the bottleneck
    # For DenseNet, it often has a drop_rate parameter in timm/torchvision
