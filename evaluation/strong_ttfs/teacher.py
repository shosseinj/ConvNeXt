"""Small training-only CIFAR-10 teacher. The validation partition is never used for updates."""

import math
import time
import json
from pathlib import Path
import copy
import torch
from torch import nn
import torch.nn.functional as F
from evaluation.compact_ttfs.finish import data
from evaluation.compact_ttfs.train import write_json

ROOT = Path("results/cifar10/strong_ttfs/seed_42")
BASE = Path("results/cifar10/depth_ttfs/seed_42/refined/best.pth")


def crop(rgb):
    n = len(rgb)
    axis = torch.arange(32, device=rgb.device)
    offsets = torch.randint(-4, 5, (n, 2, 1), device=rgb.device)
    j = torch.where(torch.rand(n, 1, device=rgb.device) < 0.5, axis, 31 - axis)
    rows = 31 - (31 - (axis + offsets[:, 0]).abs()).abs()
    cols = 31 - (31 - (j + offsets[:, 1]).abs()).abs()
    return rgb[
        torch.arange(n, device=rgb.device)[:, None, None], rows[:, :, None], cols[:, None, :]
    ]


def box(n, size, device):
    axis = torch.arange(32, device=device)
    origins = torch.randint(0, 33 - size, (n, 2, 1), device=device)
    region = (axis >= origins) & (axis < origins + size)
    return (region[:, 0, :, None] & region[:, 1, None, :])[..., None]


class Group(nn.Module):
    def __init__(self, src, dst):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(src, dst, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(dst),
            nn.GELU(),
        )
        self.branch = nn.Sequential(
            nn.Conv2d(dst, dst, 3, padding=1, bias=False),
            nn.BatchNorm2d(dst),
            nn.GELU(),
            nn.Conv2d(dst, dst, 3, padding=1, bias=False),
            nn.BatchNorm2d(dst),
            nn.GELU(),
        )

    def forward(self, x):
        x = self.down(x)
        return x + self.branch(x)


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, bias=False).requires_grad_(False)
        self.body = nn.Sequential(
            nn.BatchNorm2d(24),
            nn.GELU(),
            Group(24, 64),
            Group(64, 224),
            Group(224, 384),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.BatchNorm1d(384),
            nn.Linear(384, 10),
        )

    @torch.no_grad()
    def calibrate(self, rgb):
        patches = (
            F.unfold((rgb.permute(0, 3, 1, 2).float() / 255 - 0.5) * 4, 2)
            .transpose(1, 2)
            .reshape(-1, 12)
        )
        eig, v = torch.linalg.eigh((patches.T @ patches) / len(patches))
        w = v.T / (eig[:, None] + 0.01).sqrt()
        self.whiten.weight.copy_(torch.cat((w, -w)).reshape(24, 3, 2, 2))

    def forward(self, rgb):
        x = (rgb.permute(0, 3, 1, 2).float() / 255 - 0.5) * 4
        return self.body(self.whiten(F.pad(x, (0, 1, 0, 1), mode="reflect")))


def build():
    return Teacher().to(device="cuda", memory_format=torch.channels_last)


@torch.no_grad()
def update(ema, model, decay):
    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - decay)
    for a, b in zip(ema.buffers(), model.buffers()):
        if a.is_floating_point():
            a.lerp_(b, 1 - decay)


@torch.inference_mode()
def validate(model, rgb, labels):
    with torch.autocast("cuda"):
        z = torch.cat([model(x) for x in rgb.split(512)]).float()
    if not z.isfinite().all():
        raise FloatingPointError("Nonfinite teacher logits")
    return (z.argmax(1) == labels).sum().item() / 50


def train(epochs=32):
    torch.manual_seed(173)
    torch.backends.cudnn.benchmark = True
    images, labels = data(True)
    model = build()
    model.calibrate(images[5000:6000])
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.003, weight_decay=0.045, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    out = ROOT / "teacher"
    out.mkdir(parents=True, exist_ok=False)
    config = dict(
        seed=173,
        split_seed=42,
        epochs=epochs,
        batch_size=512,
        lr=0.003,
        validation_samples=5000,
        training_samples=45000,
        training_only=True,
        augmentation="reflect crop, flip, cutout",
        label_smoothing=0.1,
        ema_decay=0.95,
    )
    write_json(out / "config.json", config)
    best = 0
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        for step, ids in enumerate((torch.randperm(45000, device="cuda") + 5000).split(512)):
            t = epoch - 1 + step / 88
            ratio = min(
                0.1 + 0.9 * t / 3,
                0.01 + 0.99 * (1 + math.cos(math.pi * max(0, t - 3) / (epochs - 3))) / 2,
            )
            opt.param_groups[0]["lr"] = 0.003 * ratio
            x = crop(images[ids])
            if epoch <= epochs - 3:
                x = x.masked_fill(box(len(x), 10, x.device), 128)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                z = model(x)
                loss = F.cross_entropy(z, labels[ids], label_smoothing=0.1)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite teacher loss")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            update(ema, model, 0.95)
        acc = validate(ema, images[:5000], labels[:5000])
        row = dict(epoch=epoch, accuracy=acc, seconds=round(time.monotonic() - start, 2))
        if acc > best:
            best = acc
            torch.save(dict(model=ema.state_dict(), config=config, **row), out / "best.tmp")
            (out / "best.tmp").replace(out / "best.pth")
        print(json.dumps(row), flush=True)
        with (out / "history.jsonl").open("a") as f:
            print(json.dumps(row), file=f)


if __name__ == "__main__":
    train()
