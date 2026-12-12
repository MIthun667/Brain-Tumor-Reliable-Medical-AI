"""Augmentation profiles and medical imaging transforms."""

from __future__ import annotations

import torch
from torchvision import transforms


def get_transforms(
    profile: str = "moderate",
    image_size: int = 224,
    normalization: str = "imagenet",
    mean: list[float] = [0.485, 0.456, 0.406],
    std: list[float] = [0.229, 0.224, 0.225],
) -> transforms.Compose:
    """
    Returns a composition of transforms based on the requested profile.
    """
    base = [transforms.Resize((image_size, image_size)), transforms.ToTensor()]

    if normalization == "imagenet":
        norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    elif normalization == "dataset":
        norm = transforms.Normalize(mean=mean, std=std)
    else:
        # None or identity
        return transforms.Compose(base)

    if profile == "light":
        return transforms.Compose(
            base + [transforms.RandomHorizontalFlip(p=0.5), norm]
        )

    if profile == "moderate":
        return transforms.Compose(
            base
            + [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                norm,
            ]
        )

    if profile == "strong_medical_safe":
        return transforms.Compose(
            base
            + [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.1),
                transforms.RandomRotation(degrees=15),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
                transforms.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 0.5)),
                norm,
            ]
        )

    return transforms.Compose(base + [norm])


def get_inference_transforms(
    image_size: int = 224,
    normalization: str = "imagenet",
    mean: list[float] = [0.485, 0.456, 0.406],
    std: list[float] = [0.229, 0.224, 0.225],
) -> transforms.Compose:
    """Standard transforms for inference."""
    base = [transforms.Resize((image_size, image_size)), transforms.ToTensor()]
    if normalization == "imagenet":
        base.append(transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
    elif normalization == "dataset":
        base.append(transforms.Normalize(mean=mean, std=std))
    return transforms.Compose(base)
