"""Refine the best candidate on fresh augmentations. Evaluate one selected checkpoint."""

import argparse
import json
import math
import time
import torch
from torch.nn import functional as F
from torchvision.datasets import CIFAR10
from models.convnext import configure_ttfs_surrogate
from evaluate_ttfs_cifar10_tta import build_model
from train_continuous_ttfs_cifar10_32x32_stem1 import ModelEMA, distillation_kl_loss
from prepare_fpga_compression import model_cost
from .cache import SOURCE, ROOT
from .train import save, write_json

BATCH = 256


def load(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    model, _ = build_model(checkpoint)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval().cuda(), checkpoint


def select():
    candidates = []
    for p in ROOT.glob("*/best.pth"):
        c = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
        n = sum(t.numel() for t in c["model"].values())
        assert n == c["training"]["parameters"] and n < 4000000
        assert sum(c["architecture"]["depths"]) in (5, 6)
        candidates.append((c["best_val_accuracy"], -n, p))
    return max(candidates)[2]


def data(train):
    ds = CIFAR10("dataset/_canonical", train=train, download=False)
    order = (
        torch.randperm(len(ds), generator=torch.Generator().manual_seed(42))
        if train
        else torch.arange(len(ds))
    )
    rgb = torch.from_numpy(ds.data)[order].cuda()
    y = torch.tensor(ds.targets)[order].cuda()
    return rgb, y


def augment(rgb):
    # A new random crop, horizontal flip and 6x6 cutout for each training image.
    n = len(rgb)
    axis = torch.arange(32, device="cuda")
    offsets = torch.randint(-4, 5, (n, 2, 1), device="cuda")
    j = torch.where(torch.rand(n, 1, device="cuda") < 0.5, axis, 31 - axis)

    def reflect(a):
        return 31 - (31 - a.abs()).abs()

    rows = reflect(axis + offsets[:, 0])
    cols = reflect(j + offsets[:, 1])
    out = rgb[torch.arange(n, device="cuda")[:, None, None], rows[:, :, None], cols[:, None, :]]
    origins = torch.randint(0, 27, (n, 2, 1), device="cuda")
    region = (axis >= origins) & (axis < origins + 6)
    return out.masked_fill((region[:, 0, :, None] & region[:, 1, None, :])[..., None], 128)


def times(rgb):
    return 1.0 - rgb.permute(0, 3, 1, 2).contiguous().float() / 255.0


@torch.inference_mode()
def evaluate(model, images, labels, amp=True):
    model.eval()
    with torch.autocast("cuda", enabled=amp):
        z = torch.cat([model(times(b)) for b in images.split(128)]).float()
    if not z.isfinite().all():
        raise FloatingPointError("Nonfinite logits")
    correct = (z.argmax(1) == labels).sum().item()
    return dict(
        correct=correct,
        samples=len(labels),
        accuracy=100 * correct / len(labels),
        loss=F.cross_entropy(z, labels).item(),
    )


def refine(epochs, *, path=None, out=None, rates=(0.000025, 0.0001), ema_decay=None):
    torch.manual_seed(42)
    path = path or select()
    model, checkpoint = load(path)
    teacher, _ = load(SOURCE)
    teacher.requires_grad_(False)
    model.head_dropout.p = 0.1
    configure_ttfs_surrogate(model, 0.05)
    ema = ModelEMA(model, ema_decay) if ema_decay else None
    images, labels = data(True)
    ref = evaluate(model, images[:5000], labels[:5000])
    print("Selected", path, ref, flush=True)
    assert abs(ref["accuracy"] - checkpoint["best_val_accuracy"]) < 0.1
    out = out or ROOT / "refined"
    out.mkdir(exist_ok=False)
    groups = [[], []]
    for name, p in model.named_parameters():
        early = name.startswith(
            ("stages.0.", "stages.1.", "downsample_layers.0.", "downsample_layers.1.")
        )
        groups[0 if early else 1].append(p)
    optimizer = torch.optim.AdamW(
        [dict(params=g, lr=r) for g, r in zip(groups, rates)], weight_decay=0.03, fused=True
    )
    scaler = torch.amp.GradScaler("cuda")
    info = dict(checkpoint["training"])
    for k in ("channels", "final", "calibration", "views", "frozen_through"):
        info.pop(k, None)
    info.update(
        parent=str(path),
        teacher=str(SOURCE),
        batch_size=BATCH,
        lr=rates,
        epochs=epochs,
        augmentation="reflection crop, flip, 6x6 cutout",
        distillation_alpha=0.8,
        temperature=2.0,
        phase="Full fine-tuning",
        ema_decay=ema_decay,
        weight_source="ema" if ema else "model",
    )
    write_json(out / "config.json", info)
    best = -1.0
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        model.train()
        train_correct = torch.zeros((), device="cuda")
        ratio = 0.05 + 0.95 * (1 + math.cos(math.pi * (epoch - 1) / epochs)) / 2
        for group, base in zip(optimizer.param_groups, rates):
            group["lr"] = base * ratio
        for ids in (5000 + torch.randperm(45000, device="cuda")).split(BATCH):
            x = times(augment(images[ids]))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                with torch.no_grad():
                    t = teacher(x)
                z = model(x)
                loss = 0.2 * F.cross_entropy(z, labels[ids]) + 0.8 * distillation_kl_loss(z, t, 2.0)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            if ema:
                ema.update(model)
            train_correct += (z.detach().argmax(1) == labels[ids]).sum()
        candidate = ema.module if ema else model
        val = evaluate(candidate, images[:5000], labels[:5000])
        row = dict(
            epoch=epoch,
            accuracy=val["accuracy"],
            train=train_correct.item() / 450,
            loss=val["loss"],
            seconds=round(time.monotonic() - start, 2),
            lr=rates[-1] * ratio,
        )
        if val["accuracy"] > best:
            save(out / "best.pth", candidate, checkpoint["architecture"], info, row)
            best = val["accuracy"]
        print(json.dumps(row), flush=True)
        with (out / "history.jsonl").open("a") as f:
            print(json.dumps(row), file=f)


def verify(*, path=None, root=ROOT):
    path = path or select()
    model, c = load(path)
    images, labels = data(True)
    val = evaluate(model, images[:5000], labels[:5000])
    print("Selected by validation", path, val, flush=True)
    assert abs(val["accuracy"] - c["best_val_accuracy"]) < 0.1
    test_images, test_labels = data(False)
    test = evaluate(model, test_images, test_labels, amp=False)
    cost = model_cost(model)
    result = dict(
        path=str(path),
        epoch=c["epoch"],
        dims=c["architecture"]["dims"],
        depths=cost["stage_depths"],
        parameters=cost["parameters"],
        macs=cost["dense_macs_per_image"],
        validation=val,
        validation_precision="cuda_amp",
        test=test,
        test_precision="FP32",
        tta=False,
        selection="best validation accuracy then smallest parameter count",
        target_met=test["accuracy"] > 92.0 and cost["parameters"] < 4000000,
    )
    print(json.dumps(result, indent=2))
    write_json(root / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["refine", "verify"])
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.action == "refine":
        refine(args.epochs)
    else:
        verify()
