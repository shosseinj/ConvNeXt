"""Nonpersistent batch timing and held-out screening. Run from the repository root with -m."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch
from torch import nn
from torchvision.datasets import CIFAR10

from evaluate_ttfs_cifar10_tta import build_model
from prepare_fpga_compression import model_cost
from calibrate_no_layernorm import validation_accuracy
from train_continuous_ttfs_cifar10_32x32_stem1 import (
    build_optimizer, configure_ttfs_surrogate, load_distillation_teacher, run_epoch,
)

ROOT = Path("results/cifar10")
DEVICE = torch.device("cuda")


def load(name, file="best_checkpoint.pth"):
    ckpt = torch.load(ROOT / name / "seed_42" / file, weights_only=True,
                      map_location="cpu", mmap=True)
    model, _ = build_model(ckpt)
    model.load_state_dict(ckpt["model"], strict=True)
    return model.to(DEVICE), SimpleNamespace(**ckpt["args"])


def batches(data, indices, size):
    images = torch.from_numpy(data.data)[indices].permute(0, 3, 1, 2).contiguous()
    images = images.float().div_(255).to(DEVICE)
    labels = torch.tensor(data.targets)[indices].to(DEVICE)
    return list(zip(images.split(size), labels.split(size)))


def benchmark(data, idx):
    # All updates go to a disposable student. No checkpoints or optimizer states are written.
    model, args = load("variant_d", "last_checkpoint.pth")
    model.head_dropout.p = args.head_dropout
    configure_ttfs_surrogate(model, args.ttfs_surrogate_slope)
    teacher, _ = load_distillation_teacher(args, DEVICE)
    optimizer = build_optimizer(model, args)
    scaler = torch.amp.GradScaler("cuda")
    criterion = nn.CrossEntropyLoss()
    args.print_freq = 10000
    loaders = {size: batches(data, idx[5000:6536], size) for size in (128, 256)}
    results = {128: [], 256: []}
    for size in (128, 256, 256, 128, 128, 256):
        loader = loaders[size]
        run_epoch(model, loader[:2], criterion, DEVICE, args, optimizer, scaler, teacher=teacher)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        stats = run_epoch(model, loader, criterion, DEVICE, args, optimizer, scaler, teacher=teacher)
        torch.cuda.synchronize()
        rate = stats["samples"] / (perf_counter()-start)
        results[size].append(rate)
        print(json.dumps(dict(batch=size, samples_per_second=round(rate, 1),
                              peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20))))
    print(json.dumps(dict(median_images_per_second={k:round(median(v),1) for k,v in results.items()})))


def screen(data, idx):
    validation = batches(data, idx[:5000], 128)
    model, args = load("fpga_block_recovery")
    assert args.split_seed == 42 and args.val_size == 5000
    model.requires_grad_(False).eval()

    def score(name, subset):
        metrics = validation_accuracy(model, subset, DEVICE, args.t_min, args.t_max)
        cost = model_cost(model)
        print(json.dumps(dict(removed=name, depths=cost['stage_depths'], parameters=cost['parameters'],
                              macs=cost['dense_macs_per_image'], **metrics)))
        return metrics['accuracy']

    score(None, validation)
    candidates = {}
    for i, stage in enumerate(model.stages):
        for j, block in enumerate(stage):
            name = f"stages.{i}.{j}"
            model.set_submodule(name, nn.Identity())
            candidates[name] = score(name, validation[:8])
            model.set_submodule(name, block)
    for name in sorted(candidates, key=candidates.get, reverse=True)[:2]:
        original = model.get_submodule(name)
        model.set_submodule(name, nn.Identity())
        score(name, validation)
        model.set_submodule(name, original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['benchmark','screen'])
    opt = parser.parse_args()
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction(0.54)
    data = CIFAR10('dataset/_canonical', train=True, download=False)
    idx = torch.randperm(len(data), generator=torch.Generator().manual_seed(42))
    if opt.action == 'benchmark':
        benchmark(data, idx)
    else:
        screen(data, idx)
