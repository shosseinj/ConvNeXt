"""Fit narrow final stages on cached TTFS features. Run from the repository root."""

import argparse
import json
import math
import time
import torch
from torch.nn import functional as F
from models.w167 import w167_args
from train_continuous_ttfs_cifar10_32x32_stem1 import (
    architecture_metadata,
    make_model,
    distillation_kl_loss,
)
from prepare_fpga_compression import model_cost
from .cache import SOURCE, ROOT, CACHE


def build(width, depth):
    args = w167_args()
    args.dims = (96, 192, 384, width)
    args.depths = (0, 2, 1, depth)
    args.layernorm_blocks = tuple(
        f"stages.{i}.{j}" for i, n in enumerate(args.depths) for j in range(n)
    )
    model = make_model(args)
    cost = model_cost(model)
    assert cost["parameters"] < 4_000_000 and sum(args.depths) in (5, 6)
    return model, architecture_metadata(args), cost


@torch.no_grad()
def initialize(model):
    source = torch.load(SOURCE, map_location="cpu", weights_only=True, mmap=True)["model"]
    for name, p in model.named_parameters():
        if name.startswith(("downsample_layers.", "stages.")) and int(name.split(".")[1]) < 3:
            p.copy_(source[name])
            p.requires_grad_(False)
    width = model.head.in_features
    # Preserve a subset of the teacher's input filters. Fit new pointwise layers.
    keep = torch.randperm(768)[:width]
    for name, p in model.downsample_layers[3].named_parameters():
        p.copy_(source["downsample_layers.3." + name][keep])
    for block in model.stages[3]:
        block.dwconv.conv.weight.normal_(0, 0.06)
        block.norm.weight.fill_(10.0)
        block.norm.bias.fill_(4.35)
        block.pw1.weight.normal_(0, 1 / math.sqrt(width))
        block.pw2.weight.normal_(0, 0.4 / math.sqrt(width))
        block.pw2.weight.sub_(block.pw2.weight.mean(1, keepdim=True))
    model.final_norm.alpha.fill_(0.35)
    model.final_norm.weight.fill_(2.0)


def tail(model, x):
    x = model.stages[3](model.downsample_layers[3](x))
    return model.head(model.head_dropout(model.final_norm(-x.mean((-1, -2)))))


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def save(path, model, arch, info, row):
    tmp = path.with_suffix(".tmp")
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    assert all(t.isfinite().all() for t in state.values())
    torch.save(
        dict(
            model=state,
            architecture=arch,
            args=dict(
                dataset="cifar10",
                t_min=0.0,
                t_max=1.0,
                seed=42,
                split_seed=42,
                val_size=5000,
                head_dropout=0.1,
                dims=arch["dims"],
                depths=arch["depths"],
            ),
            best_val_accuracy=row["accuracy"],
            epoch=row["epoch"],
            training=info,
        ),
        tmp,
    )
    tmp.replace(path)


def inputs(views):
    groups = []
    for i in views:
        c = torch.load(CACHE / f"view{i}.pth", map_location="cpu", mmap=True, weights_only=True)
        start = 0 if i else 5000
        if not i:
            val = (c["features"][:5000].cuda(), c["labels"][:5000].cuda())
            train_ids = c["indices"][start:]
        assert torch.equal(train_ids, c["indices"][start:])
        groups.append(tuple(c[k][start:].cuda() for k in ("features", "labels", "logits")))
    return groups, val


def run(width, depth, epochs, views, bs, lr):
    torch.manual_seed(42)
    model, arch, cost = build(width, depth)
    initialize(model)
    model.cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.03, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    out = ROOT / f"b{3+depth}_c{width}"
    out.mkdir(parents=True, exist_ok=False)
    info = dict(
        dims=arch["dims"],
        depths=arch["depths"],
        parent=str(SOURCE),
        parameters=cost["parameters"],
        macs=cost["dense_macs_per_image"],
        frozen_through="stages.2.0",
        seed=42,
        epochs=epochs,
        batch_size=bs,
        lr=lr,
        views=views,
        teacher="parent",
        temperature=2.0,
        distillation_alpha=0.7,
    )
    print(info, flush=True)
    write_json(out / "config.json", info)
    groups, (xv, yv) = inputs(views)
    best = -1.0
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        model.train()
        train_correct = torch.zeros((), device="cuda")
        rate = lr * (0.05 + 0.95 * (1 + math.cos(math.pi * (epoch - 1) / epochs)) / 2)
        optimizer.param_groups[0]["lr"] = rate
        for ids in torch.randperm(45000, device="cuda").split(bs):
            x, y, t = groups[(epoch - 1) % len(groups)]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                z = tail(model, x[ids])
                loss = 0.3 * F.cross_entropy(z, y[ids]) + 0.7 * distillation_kl_loss(z, t[ids], 2.0)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(optimizer)
            scaler.update()
            train_correct += (z.detach().argmax(1) == y[ids]).sum()
        model.eval()
        with torch.no_grad(), torch.autocast("cuda"):
            logits = torch.cat([tail(model, b) for b in xv.split(128)])
            assert logits.isfinite().all()
            acc = (logits.argmax(1) == yv).sum().item() / 50
            row = dict(
                epoch=epoch,
                accuracy=acc,
                train=train_correct.item() / 450,
                loss=F.cross_entropy(logits, yv).item(),
                seconds=round(time.monotonic() - start, 2),
                lr=rate,
            )
        if acc > best:
            save(out / "best.pth", model, arch, info, row)
            best = acc
        print(json.dumps(row), flush=True)
        with (out / "history.jsonl").open("a") as f:
            print(json.dumps(row), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("width", type=int)
    parser.add_argument("depth", type=int)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--views", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--bs", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.001)
    run(**vars(parser.parse_args()))
