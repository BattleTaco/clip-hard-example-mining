"""Classifier training and prediction.

Every strategy uses this exact recipe, and every round retrains from the same
starting weights. The only thing allowed to differ between strategies is which
images are in the labeled set.
"""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(pref: str = "cuda") -> str:
    return "cuda" if pref == "cuda" and torch.cuda.is_available() else "cpu"


class ImageList(Dataset):
    def __init__(self, paths: list[str], labels: list[int] | None, transform):
        self.paths, self.labels, self.transform = paths, labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = self.transform(Image.open(self.paths[i]).convert("RGB"))
        return img, (self.labels[i] if self.labels is not None else -1)


def make_transforms(image_size: int):
    train = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    evaluate = transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train, evaluate


class TinyNet(nn.Module):
    """Small CNN for tests and CPU smoke runs. Not for real results."""

    def __init__(self, n_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(32, n_classes)

    def forward(self, x):
        return self.fc(self.features(x).flatten(1))


def build_model(backbone: str, n_classes: int, pretrained: bool) -> nn.Module:
    if backbone == "tiny":
        return TinyNet(n_classes)
    if backbone in {"resnet18", "resnet50"}:
        weights = "DEFAULT" if pretrained else None
        m = getattr(models, backbone)(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        return m
    if backbone == "vit_b_16":
        m = models.vit_b_16(weights="DEFAULT" if pretrained else None)
        m.heads.head = nn.Linear(m.heads.head.in_features, n_classes)
        return m
    raise ValueError(f"unknown backbone {backbone}")


def train_classifier(
    paths: list[str], labels: list[int], n_classes: int, cfg: dict, seed: int, device: str
) -> nn.Module:
    set_seed(seed)
    model = build_model(cfg["backbone"], n_classes, cfg.get("pretrained", True)).to(device)
    train_tf, _ = make_transforms(cfg["image_size"])
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        ImageList(paths, labels, train_tf), batch_size=cfg["batch_size"], shuffle=True,
        num_workers=cfg.get("num_workers", 4), generator=g, drop_last=len(paths) > cfg["batch_size"],
        pin_memory=device == "cuda",
        # Keep workers alive across epochs. On Windows each new worker re-imports torch,
        # which cost more than the training itself on the pilot.
        persistent_workers=cfg.get("num_workers", 4) > 0,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg.get("weight_decay", 0.05)))
    total = max(1, cfg["epochs"] * len(loader))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(cfg["lr"]), total_steps=total, pct_start=0.1)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=float(cfg.get("label_smoothing", 0.0)))
    model.train()
    for _ in range(cfg["epochs"]):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=use_amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
    model.eval()
    return model


@torch.no_grad()
def predict_proba(model: nn.Module, paths: list[str], cfg: dict, device: str) -> np.ndarray:
    _, eval_tf = make_transforms(cfg["image_size"])
    loader = DataLoader(
        ImageList(paths, None, eval_tf), batch_size=cfg.get("eval_batch_size", cfg["batch_size"] * 2),
        num_workers=cfg.get("num_workers", 4), pin_memory=device == "cuda",
    )
    out = []
    model.eval()
    for x, _ in loader:
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            logits = model(x.to(device, non_blocking=True))
        out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), dtype=np.float32)
