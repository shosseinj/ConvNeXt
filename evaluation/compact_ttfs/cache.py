"""Generate frozen-prefix features and logit targets on CIFAR-10 training data only."""

import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10
from evaluate_ttfs_cifar10_tta import build_model, encode

SOURCE = Path("results/cifar10/fpga_block_recovery/seed_42/best_checkpoint.pth")
ROOT = Path("results/cifar10/compact_ttfs/seed_42")
CACHE = ROOT / "cache"


@torch.no_grad()
def cache(view):
    torch.manual_seed(42 + view)
    source = torch.load(SOURCE, map_location="cpu", weights_only=True, mmap=True)
    assert source["args"]["split_seed"] == 42 and source["args"]["val_size"] == 5000
    teacher, _ = build_model(source)
    teacher.load_state_dict(source["model"], strict=True)
    teacher.cuda().eval()
    ops = []
    if view == 1:
        ops = [transforms.RandomHorizontalFlip(1.0)]
    elif view >= 2:
        ops = [
            transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
            transforms.RandomHorizontalFlip(),
        ]
    dataset = CIFAR10(
        "dataset/_canonical",
        train=True,
        download=False,
        transform=transforms.Compose(ops + [transforms.ToTensor()]),
    )
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(42))
    if view:
        order = order[5000:]
    loader = DataLoader(
        Subset(dataset, order.tolist()), batch_size=128, num_workers=3, pin_memory=True
    )
    features = torch.empty((len(order), 384, 8, 8), dtype=torch.float16)
    labels = torch.tensor(dataset.targets)[order]
    logits = torch.empty((len(order), 10))
    inputs = torch.empty_like(features)
    pooled = torch.empty((len(order), 384, 2, 2), dtype=torch.float16)
    readout = torch.empty((len(order), 768), dtype=torch.float16)
    start = 0

    def capture(dest, pool=False):
        def store(module, args, output):
            dest[part] = torch.nn.functional.avg_pool2d(output, 4) if pool else output

        return store

    hooks = [
        teacher.downsample_layers[2].register_forward_hook(capture(inputs)),
        teacher.stages[2][0].register_forward_hook(capture(features)),
        teacher.stages[2].register_forward_hook(capture(pooled, pool=True)),
        teacher.final_norm.register_forward_hook(capture(readout)),
    ]
    for images, target in loader:
        part = slice(start, start + len(images))
        assert torch.equal(target, labels[part])
        with torch.autocast("cuda"):
            logits[part] = teacher(encode(images.cuda(), 0.0, 1.0))
        start += len(images)
    for hook in hooks:
        hook.remove()
    assert start == len(order) and torch.isfinite(logits).all()
    if view == 0:
        print(
            "Parent validation accuracy",
            float((logits[:5000].argmax(1) == labels[:5000]).sum()) / 50,
        )
    CACHE.mkdir(exist_ok=True, parents=True)
    shared = dict(labels=labels, logits=logits, indices=order)
    for name, payload in (
        ("view", dict(features=features)),
        ("inputs", dict(features=inputs, pooled=pooled, readout=readout)),
    ):
        path = CACHE / f"{name}{view}.pth"
        tmp = path.with_suffix(".tmp")
        torch.save({**shared, **payload}, tmp)
        tmp.replace(path)
    print("Cached", view, len(order))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("views", type=int, nargs="+")
    for v in parser.parse_args().views:
        cache(v)
