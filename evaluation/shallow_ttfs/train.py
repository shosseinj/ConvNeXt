"""Matched training runs for shallow TTFS. No official test images are accessed here."""

import argparse
import copy
import json
import math
from pathlib import Path
import time
import torch
import torch.nn.functional as F
from evaluation.strong_ttfs.teacher import build, update, crop, box, ROOT as STRONG
from evaluation.compact_ttfs.finish import data
from evaluation.compact_ttfs.train import write_json
from train_continuous_ttfs_cifar10_32x32_stem1 import distillation_kl_loss
from .model import encode, cost, SpikeNet, spec, LAYOUTS

ROOT = Path("results/cifar10/shallow_ttfs/seed_42")
BATCH = 512
TEACHER = STRONG / "teacher/best.pth"


@torch.inference_mode()
def evaluate(model, images, labels, amp=False):
    model.eval()
    with torch.autocast("cuda", enabled=amp):
        z = torch.cat([model(encode(b)) for b in images.split(256)]).float()
    if not z.isfinite().all():
        raise FloatingPointError("Nonfinite logits")
    n = (z.argmax(1) == labels).sum().item()
    return dict(
        correct=n,
        accuracy=100 * n / len(labels),
        loss=F.cross_entropy(z, labels).item(),
        samples=len(labels),
    )


def fit(name, epochs, teacher, images, labels):
    torch.manual_seed(42)
    depths, dims, expansion = spec(name)
    model = SpikeNet(depths, dims, expansion).to(device="cuda", memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.045, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    info = dict(
        depths=depths,
        dims=dims,
        expansion=expansion,
        **cost(ema.folded()),
        training_parameters=sum(p.numel() for p in model.parameters()),
        epochs=epochs,
        seed=42,
        split_seed=42,
        phase="Foldable TTFS",
        batch_size=BATCH,
        lr=0.004,
        augmentation="reflect crop, horizontal flip, 10px cutout except last 3 epochs",
        ema_decay=0.95,
        distillation_alpha=0.6,
        temperature=2.0,
        teacher=str(TEACHER),
        inference="u = t-1; u0 = -RGB/255; u_out = clamp(conv(u)+offset,-1,0); residual min; head(-mean(u))"
    )
    out = ROOT / name
    out.mkdir(exist_ok=False, parents=True)
    write_json(out / "config.json", info)
    print(name, info, flush=True)
    best = 0
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        model.train()
        hit = torch.zeros((), device="cuda")
        batches = (torch.randperm(45000, device="cuda") + 5000).split(BATCH)
        for step, ids in enumerate(batches):
            t = epoch - 1 + step / len(batches)
            ratio = min(
                0.1 + 0.9 * t / 3,
                0.01 + 0.99 * (1 + math.cos(math.pi * max(0, t - 3) / (epochs - 3))) / 2,
            )
            opt.param_groups[0]["lr"] = 0.004 * ratio
            x = crop(images[ids])
            if epoch <= epochs - 3:
                x = x.masked_fill(box(len(x), 10, x.device), 128)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                with torch.no_grad():
                    target = teacher(x)
                z = model(encode(x))
                loss = 0.4 * F.cross_entropy(z, labels[ids]) + 0.6 * distillation_kl_loss(
                    z, target, 2.0
                )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            update(ema, model, 0.95)
            hit += (z.detach().argmax(1) == labels[ids]).sum()
        val = evaluate(ema, images[:5000], labels[:5000], True)
        row = dict(
            epoch=epoch,
            **val,
            seconds=round(time.monotonic() - start, 2),
            train=hit.item() / 450,
            lr=0.004 * ratio
        )
        if val["accuracy"] > best:
            best = val["accuracy"]
            torch.save(
                dict(model=ema.state_dict(), config=info, validation=val, epoch=epoch),
                out / "best.tmp",
            )
            (out / "best.tmp").replace(out / "best.pth")
        print(name, json.dumps(row), flush=True)
        with (out / "history.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=list(LAYOUTS))
    parser.add_argument("--epochs", type=int, default=32)
    args = parser.parse_args()
    images, labels = data(True)
    teacher = build()
    tc = torch.load(TEACHER, map_location="cpu", weights_only=True)
    assert tc["config"]["split_seed"] == 42
    teacher.load_state_dict(tc["model"], strict=True)
    teacher.eval().requires_grad_(False)
    for name in args.names:
        fit(name, args.epochs, teacher, images, labels)
