"""Continue the eight-block TTFS model. Select on validation, then test once."""

import argparse
import json
import math
import random
import time

import torch
import torch.nn.functional as F

from evaluation.compact_ttfs.finish import data, evaluate, load, times, verify
from evaluation.compact_ttfs.train import save, write_json
from models.convnext import configure_ttfs_surrogate
from train_continuous_ttfs_cifar10_32x32_stem1 import ModelEMA, distillation_kl_loss
from .teacher import BASE, ROOT, box, build, crop, validate

OUT = ROOT / "student"
TEACHER = ROOT / "teacher/best.pth"
BATCH = 256
RATES = (0.000065, 0.00032)
EPOCHS = 32


def augment(x, y, strength):
    """Use a shared, augmented view for both networks. Fade masking in the final epochs."""
    x = crop(x).float()
    n = len(x)
    sat, contrast, brightness = (torch.rand(3, n, 1, 1, 1, device=x.device) - 0.5) * strength
    x = x + (x - x.mean(-1, keepdim=True)) * (0.5 * sat)
    x = ((x - 128) * (1 + 0.32 * contrast) + 128 + 32 * brightness).clamp_(0, 255)
    if random.random() < 0.25 * strength:
        side = random.randint(9, 20)
        perm = torch.randperm(n, device=x.device)
        x = torch.where(box(n, side, x.device), x[perm], x)
        return x, y[perm], (side / 32) ** 2
    if random.random() < 0.8 * strength:
        x.masked_fill_(box(n, random.randint(7, 11), x.device), 128)
    return x, y, 0.0


def run(resume=False):
    torch.manual_seed(42)
    random.seed(42)
    student, c = load(BASE)
    assert list(c["architecture"]["depths"]) == [0, 2, 4, 2]
    assert sum(p.numel() for p in student.parameters()) == 3907123
    student.head_dropout.p = 0.1
    configure_ttfs_surrogate(student, 0.05)
    ema = ModelEMA(student, 0.992)
    teacher = build()
    tc = torch.load(TEACHER, weights_only=True, map_location="cpu")
    assert tc["config"]["split_seed"] == 42
    teacher.load_state_dict(tc["model"], strict=True)
    teacher.eval().requires_grad_(False)
    images, labels = data(True)
    ref = evaluate(ema.module, images[:5000], labels[:5000])
    acc = validate(teacher, images[:5000], labels[:5000])
    print("Initial validation", ref, "teacher", acc, flush=True)
    assert abs(ref["accuracy"] - c["best_val_accuracy"]) < 0.1
    assert abs(acc - tc["accuracy"]) < 0.1 and acc > ref["accuracy"]
    groups = [[], []]
    for name, p in student.named_parameters():
        early = name.startswith(
            ("downsample_layers.0.", "downsample_layers.1.", "stages.0.", "stages.1.")
        )
        groups[0 if early else 1].append(p)
    opt = torch.optim.AdamW(
        [dict(params=g, lr=r) for g, r in zip(groups, RATES)], weight_decay=0.03, fused=True
    )
    scaler = torch.amp.GradScaler("cuda")
    info = dict(c["training"])
    info.update(
        parent=str(BASE),
        teacher=str(TEACHER),
        teacher_epoch=tc["epoch"],
        teacher_validation=acc,
        teacher_views="mean logits over augmented image and horizontal flip",
        baseline=ref,
        epochs=EPOCHS,
        batch_size=BATCH,
        lr=list(RATES),
        warmup=2,
        ema_decay=0.992,
        temperature=2.0,
        distillation_alpha=0.8,
        phase="Stronger distillation",
        augmentation="reflection crop, flip, color jitter, 25% CutMix (9-20 px), otherwise 80% cutout (7-11 px), fade in last 8 epochs",
    )
    best = ref["accuracy"]
    start_epoch = 1
    if resume:
        state = torch.load(OUT / "last.pth", map_location="cpu", weights_only=True)
        assert info == state["config"]
        student.load_state_dict(state["model"])
        ema.module.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        random.setstate(state["random"])
        start_epoch = state["epoch"] + 1
        best = state["best"]
        history = state["history"]
        (OUT / "history.jsonl").write_text("".join(json.dumps(r) + "\n" for r in history))
    else:
        OUT.mkdir(exist_ok=False)
        history = []
        write_json(OUT / "config.json", info)
        save(OUT / "best.pth", ema.module, c["architecture"], info, dict(epoch=0, **ref))

    for epoch in range(start_epoch, EPOCHS + 1):
        start = time.monotonic()
        student.train()
        train_correct = torch.zeros((), device="cuda")
        strength = min(1.0, (EPOCHS - epoch) / 8)
        batches = (5000 + torch.randperm(45000, device="cuda")).split(BATCH)
        for step, ids in enumerate(batches):
            t = epoch - 1 + step / len(batches)
            ratio = min(
                0.15 + 0.85 * t / 2,
                0.03 + 0.97 * (1 + math.cos(math.pi * max(0, t - 2) / (EPOCHS - 2))) / 2,
            )
            for g, r in zip(opt.param_groups, RATES):
                g["lr"] = r * ratio
            y = labels[ids]
            x, y2, area = augment(images[ids], y, strength)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                with torch.no_grad():
                    a, b = teacher(torch.cat([x, x.flip(2)])).float().chunk(2)
                    target = (a + b) / 2
                z = student(times(x))
                ce = (1 - area) * F.cross_entropy(z, y) + area * F.cross_entropy(z, y2)
                loss = 0.2 * ce + 0.8 * distillation_kl_loss(z, target, 2.0)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite student loss")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            ema.update(student)
            pred = z.detach().argmax(1)
            train_correct += (1 - area) * (pred == y).sum() + area * (pred == y2).sum()
        val = evaluate(ema.module, images[:5000], labels[:5000])
        row = dict(
            epoch=epoch,
            accuracy=val["accuracy"],
            train=train_correct.item() / 450,
            loss=val["loss"],
            seconds=round(time.monotonic() - start, 2),
            lr=RATES[-1] * ratio,
            strength=strength,
        )
        if val["accuracy"] > best:
            save(OUT / "best.pth", ema.module, c["architecture"], info, row)
            best = val["accuracy"]
        history.append(row)
        torch.save(
            dict(
                model=student.state_dict(),
                ema=ema.module.state_dict(),
                optimizer=opt.state_dict(),
                scaler=scaler.state_dict(),
                epoch=epoch,
                best=best,
                config=info,
                history=history,
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
                random=random.getstate(),
            ),
            OUT / "last.tmp",
        )
        (OUT / "last.tmp").replace(OUT / "last.pth")
        with (OUT / "history.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--test", action="store_true", help="Evaluate the completed run on official test images"
    )
    args = parser.parse_args()
    if args.test:
        rows = [json.loads(line) for line in (OUT / "history.jsonl").read_text().splitlines()]
        assert [r["epoch"] for r in rows] == list(range(1, EPOCHS + 1))
        assert not (ROOT / "summary.json").exists()
        verify(path=OUT / "best.pth", root=ROOT)
    else:
        run(args.resume)
