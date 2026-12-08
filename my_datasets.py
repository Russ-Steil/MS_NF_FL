"""
PyTorch datasets for Federated Learning.

Two paths:
  - UniversalOCTDataset reads images with ImageFolder and does crop/resize on
    the fly. Kept for reference and for uncached runs.
  - CachedOCTDataset reads the uint8 tensors written by cache_images.py, where
    crop and resize have already been applied.

The cached transforms reproduce the on-the-fly ones exactly: uint8 -> float in
[0,1] is what ToTensor did, and rotation, flip, jitter and normalization all
operate on tensors identically.
"""
from pathlib import Path
import json
import os
from typing import Optional, Callable

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms, datasets


# ---------------------------------------------------------------- on the fly

def _target_hw(image_size, input_hw):
    """Model input size. input_hw wins when given, else the (h, 2h) default."""
    return tuple(input_hw) if input_hw is not None else (image_size, 2 * image_size)

def get_train_transform(image_size: int = 224, crop_img = True, input_hw=None):
    return transforms.Compose([
        transforms.Lambda(lambda img: transforms.functional.crop(img, top=0, left=400, height=img.height, width=img.width - 400)) if crop_img else transforms.Lambda(lambda img: img),
        transforms.Resize(_target_hw(image_size, input_hw)),
        transforms.ToTensor(),
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def get_val_transform(image_size: int = 224, crop_img = True, input_hw=None):
    return transforms.Compose([
        transforms.Lambda(lambda img: transforms.functional.crop(img, top=0, left=400, height=img.height, width=img.width - 400)) if crop_img else transforms.Lambda(lambda img: img),
        transforms.Resize(_target_hw(image_size, input_hw)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

class UniversalOCTDataset(datasets.ImageFolder):
    def __init__(self, img_dir: str, image_size: int = 224, transform=None, **kwargs):
        super().__init__(root=img_dir, transform=transform)
        print(f"Dataset caricato: {len(self)} immagini, classi: {self.class_to_idx}")

UniPD_Dataset = UniversalOCTDataset
UCD_Dataset = UniversalOCTDataset


# ---------------------------------------------------------------- cached

def _load_cached_tensor(path: str) -> torch.Tensor:
    return torch.load(path, map_location="cpu", weights_only=True)


def get_cached_train_transform(input_hw=None):
    """Crop and the cache-time resize are already baked into the cache.

    input_hw is the *model* input (H, W), not the cache size: the cache is
    512x1024 and RETFound wants 224x448, so that second resize happens here.
    Pass None (the ResNet case) to feed the cache through at its native size.
    The resize goes before the augmentations, so rotation and jitter run on the
    smaller tensor, and before Normalize, so interpolation sees [0,1] pixels
    rather than normalized values.
    """
    ops = [transforms.ConvertImageDtype(torch.float32)]  # uint8 -> [0,1], as ToTensor did
    if input_hw is not None:
        ops.append(transforms.Resize(tuple(input_hw), antialias=True))
    ops += [
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    return transforms.Compose(ops)


def get_cached_val_transform(input_hw=None):
    ops = [transforms.ConvertImageDtype(torch.float32)]
    if input_hw is not None:
        ops.append(transforms.Resize(tuple(input_hw), antialias=True))
    ops.append(
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    )
    return transforms.Compose(ops)


class CachedOCTDataset(datasets.DatasetFolder):
    """Reads .pt tensors written by cache_images.py. Exposes .targets like ImageFolder."""

    def __init__(self, img_dir: str, transform=None, **kwargs):
        super().__init__(
            root=img_dir,
            loader=_load_cached_tensor,
            extensions=(".pt",),
            transform=transform,
        )
        print(f"Cached dataset loaded: {len(self)} tensors, classes: {self.class_to_idx}")


class FlipTestDataset(Dataset):
    """
    Debug task (run-config flip-test = true): the site's MS/control labels are
    ignored and every other image is flipped vertically; label 1 = flipped,
    0 = not flipped. The model can only learn this if training works end to end.
    Flipping by index keeps the classes 50/50 (within each original class too,
    as ImageFolder lists files class by class) and fixed, so the val subset is
    the same images with the same labels every round.
    """

    classes = ["not_flipped", "flipped"]
    class_to_idx = {"not_flipped": 0, "flipped": 1}

    def __init__(self, base):
        self.base = base
        self.targets = [i % 2 for i in range(len(base))]

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, _ = self.base[i]
        flipped = i % 2
        if flipped:
            img = torch.flip(img, dims=[-2])   # upside down (H axis)
        return img, flipped


def read_cache_manifest(cache_path):
    """Returns the manifest dict, or raises if the cache is missing or incomplete."""
    path = Path(cache_path) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"no manifest.json in {cache_path} — run cache_images.py first"
        )
    with open(path) as f:
        return json.load(f)
