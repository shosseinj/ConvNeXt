#!/usr/bin/env python3
"""Replace a trained TTFS model's LayerNorm sites with DyT and fine-tune.

DyT definition: https://github.com/jiachenzhu/DyT/blob/main/dynamic_tanh.py
Calibration uses training images only. Validation selects the checkpoint; the
unchanged CIFAR-10 test set is evaluated once, without TTA, after training.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor

from calibrate_no_layernorm import validation_accuracy
from evaluate_ttfs_cifar10_tta import build_model, encode
from models.convnext import DynamicTanh, configure_ttfs_surrogate
from search_layernorm_tradeoff import active_layernorms, make_training_args
from train_continuous_ttfs_cifar10_32x32_stem1 import (
    architecture_metadata, build_loaders, build_optimizer,
    load_distillation_teacher, run_epoch,
)


def validate_training_configuration(saved, requested):
    """Allow a longer run while keeping the data and optimization unchanged."""
    budgets = {"epochs", "patience"}
    previous = {key: value for key, value in saved.items() if key not in budgets}
    current = {key: value for key, value in requested.items() if key not in budgets}
    if previous != current:
        raise RuntimeError("Training settings changed; use a new output directory")
    if any(requested[key] < saved[key] for key in budgets):
        raise RuntimeError("Continuation can only increase the epoch and patience budgets")


def convert_checkpoint(source):
    """Copy every existing weight; only DyT alpha parameters are new."""
    if source["architecture"].get("normalization_type") == "dyt":
        model, _ = build_model(source)
        model.load_state_dict(source["model"], strict=True)
        if active_layernorms(model) or not any(isinstance(m, DynamicTanh) for m in model.modules()):
            raise ValueError("A DyT source must contain DyT and zero LayerNorms")
        return model
    architecture = dict(source["architecture"], normalization_type="dyt")
    model, _ = build_model({**source, "architecture": architecture})
    result = model.load_state_dict(source["model"], strict=False)
    expected = {f"{name}.alpha" for name, module in model.named_modules()
                if isinstance(module, DynamicTanh)}
    if set(result.missing_keys) != expected or result.unexpected_keys:
        raise ValueError(f"Unexpected checkpoint transfer: {result}")
    if not expected or active_layernorms(model):
        raise ValueError("Conversion requires LayerNorms and must leave zero LayerNorms")
    return model


def fit_affine(module, inputs, targets, steps):
    """Initialize affine by least squares, then fit all DyT parameters locally."""
    with torch.no_grad():
        z = torch.tanh(module.alpha * inputs).double()
        y = targets.double()
        z_mean, y_mean = z.mean(0), y.mean(0)
        covariance = ((z - z_mean) * (y - y_mean)).mean(0)
        variance = (z - z_mean).square().mean(0)
        weight = torch.where(variance > 1e-12, covariance / variance.clamp_min(1e-12), 0.0)
        module.weight.copy_(weight.float())
        module.bias.copy_((y_mean - weight * z_mean).float())
        before = nn.functional.mse_loss(module(inputs), targets).item()
    optimizer = torch.optim.Adam(module.parameters(), lr=0.003)
    for _ in range(steps):
        index = torch.randint(len(inputs), (min(1024, len(inputs)),), device=inputs.device)
        loss = nn.functional.mse_loss(module(inputs[index]), targets[index])
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite DyT calibration loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        after = nn.functional.mse_loss(module(inputs), targets).item()
    return {"mse_before_optimization": before, "mse_after": after,
            "alpha": module.alpha.item(), "tokens": len(inputs)}


def calibrate(model, reference, loader, device, args, steps, emit):
    """Fit to reference LayerNorm outputs at the same training-only inputs."""
    cache = {name: [[], []] for name, module in model.named_modules()
             if isinstance(module, DynamicTanh)}
    hooks = []
    for name in cache:
        def capture(module, inputs, output, name=name):
            x, y = inputs[0].detach().float(), output.detach().float()
            x, y = x.reshape(-1, x.shape[-1]), y.reshape(-1, y.shape[-1])
            indices = torch.randperm(len(x), device=x.device)[:1024]
            cache[name][0].append(x[indices].cpu())
            cache[name][1].append(y[indices].cpu())
        hooks.append(reference.get_submodule(name).register_forward_hook(capture))
    try:
        with torch.no_grad():
            for images, _ in loader:
                reference(encode(images.to(device), args.t_min, args.t_max))
    finally:
        for hook in hooks:
            hook.remove()
    rows = {}
    for name, (inputs, targets) in cache.items():
        rows[name] = fit_affine(model.get_submodule(name), torch.cat(inputs).to(device),
                                torch.cat(targets).to(device), steps)
        emit("calibration_layer", module=name, **rows[name])
    return rows


def save_checkpoint(path, model, args, optimizer, scheduler, scaler, epoch,
                    best, best_epoch, stale, configuration, initialization):
    checkpoint = {
        "model": model.state_dict(), "architecture": architecture_metadata(args),
        "args": vars(args), "epoch": epoch, "best_epoch": best_epoch,
        "best_val_accuracy": best["accuracy"], "best_validation": best,
        "epochs_without_improvement": stale, "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
        "ema": None, "ema_decay": None, "dyt_configuration": configuration,
        "dyt_initialization": initialization,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    temporary = path.with_suffix(".pth.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--checkpoint", default="./results/cifar10/five_layernorms/seed_42/best_checkpoint.pth")
    parser.add_argument("--teacher_checkpoint", default="./best_checkpoint.pth")
    parser.add_argument("--data_path", default="./dataset/_canonical")
    parser.add_argument("--output_dir", default="./results/cifar10/five_dyt/seed_42")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--calibration_images", type=int, default=1024)
    parser.add_argument("--calibration_steps", type=int, default=300)
    options = parser.parse_args()
    if (min(options.epochs, options.patience, options.batch_size, options.calibration_images) < 1
            or options.calibration_steps < 0 or options.num_workers < 0
            or not math.isfinite(options.lr) or options.lr <= 0):
        parser.error("Invalid training or calibration budget")
    output = Path(options.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    configuration = vars(options)
    config_path = output / "dyt_config.json"
    previous_configuration = None
    if config_path.exists():
        previous_configuration = json.loads(config_path.read_text())
        validate_training_configuration(previous_configuration, configuration)
    summary_path = output / "training_summary.json"
    if summary_path.exists():
        if previous_configuration == configuration:
            print(summary_path.read_text(), flush=True)
            return
        summary_path.replace(output / f"training_summary.before_extension_{time.time_ns()}.json")
    temporary_config = config_path.with_suffix(".json.tmp")
    temporary_config.write_text(json.dumps(configuration, indent=2) + "\n")
    temporary_config.replace(config_path)
    started = time.time()
    best = {"accuracy": 0.0, "correct": 0, "samples": 5000}
    best_epoch = 0
    initialization = {}

    def emit(event, **details):
        row = {"event": event, "seconds_this_session": time.time() - started,
               "layernorm_count": 0, "dyt_count": len(sites),
               "best_validation_accuracy": best["accuracy"], **details}
        temporary = output / "status.json.tmp"
        temporary.write_text(json.dumps(row, indent=2) + "\n")
        temporary.replace(output / "status.json")
        with (output / "train_log.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    source = torch.load(options.checkpoint, map_location="cpu", weights_only=True)
    if source["args"].get("dataset") != "cifar10":
        raise ValueError("This experiment requires a CIFAR-10 checkpoint")
    seed = int(source["args"].get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
    reference, _ = build_model(source)
    reference.load_state_dict(source["model"], strict=True)
    sites = active_layernorms(reference)
    source_is_dyt = source["architecture"].get("normalization_type") == "dyt"
    if source_is_dyt:
        sites = tuple(name for name, module in reference.named_modules()
                      if isinstance(module, DynamicTanh))
    args = make_training_args(source, sites, options, output)
    args.normalization_type = "dyt"
    args.head_dropout = 0.1
    args.epochs = options.epochs
    args.experiment_name = f"cifar10_{len(sites)}_dyt_seed{seed}"
    train_loader, val_loader, test_loader = build_loaders(args)
    model = convert_checkpoint(source).to(device)
    converted_sites = tuple(name for name, module in model.named_modules()
                            if isinstance(module, DynamicTanh))
    if converted_sites != sites:
        raise RuntimeError("DyT sites must exactly match the source LayerNorm sites")
    model.head_dropout.p = args.head_dropout
    configure_ttfs_surrogate(model, args.ttfs_surrogate_slope)
    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=4, factor=0.5, min_lr=1e-6,
        threshold=0.02, threshold_mode="abs")
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    last_path = output / "last_checkpoint.pth"
    start_epoch, stale = 1, 0
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        validate_training_configuration(checkpoint["dyt_configuration"], configuration)
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        best, best_epoch = checkpoint["best_validation"], checkpoint["best_epoch"]
        stale = checkpoint["epochs_without_improvement"]
        initialization = checkpoint["dyt_initialization"]
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
        emit("resumed", next_epoch=start_epoch, best_epoch=best_epoch,
             previous_epoch_budget=checkpoint["dyt_configuration"]["epochs"],
             epochs=options.epochs, patience=options.patience)
    else:
        emit("initializing", active_dyt_modules=sites, epochs=options.epochs,
             training_samples=len(train_loader.dataset), validation_samples=len(val_loader.dataset))
        reference.to(device).requires_grad_(False).eval()
        baseline = validation_accuracy(reference, val_loader, device, args.t_min, args.t_max)
        if abs(baseline["accuracy"] - source["best_val_accuracy"]) > 0.5:
            raise RuntimeError("Source validation split was not reproduced")
        indices, fitted = [], {}
        if not source_is_dyt:
            clean_train = CIFAR10(options.data_path, train=True, transform=ToTensor(), download=False)
            indices = train_loader.dataset.indices[:options.calibration_images]
            calibration_loader = DataLoader(Subset(clean_train, indices), batch_size=64,
                                            num_workers=options.num_workers)
            emit("calibration_start", source_validation=baseline, calibration_images=len(indices))
            fitted = calibrate(model, reference, calibration_loader, device, args,
                               options.calibration_steps, emit)
        best = validation_accuracy(model, val_loader, device, args.t_min, args.t_max)
        scheduler.best = best["accuracy"]
        initialization = {"source_checkpoint": str(Path(options.checkpoint).resolve()),
                          "source_validation": baseline, "calibrated_validation": best,
                          "training_only_calibration_images": len(indices), "modules": fitted}
        initialization["method"] = "resume_existing_dyt_weights" if source_is_dyt else "fit_layernorm_outputs"
        (output / "calibration_summary.json").write_text(json.dumps(initialization, indent=2) + "\n")
        for name in ("initial_checkpoint.pth", "best_checkpoint.pth", "last_checkpoint.pth"):
            save_checkpoint(output / name, model, args, optimizer, scheduler, scaler,
                            0, best, 0, 0, configuration, initialization)
        emit("calibration_complete", validation=best)
    del reference
    if device.type == "cuda":
        torch.cuda.empty_cache()
    teacher, _ = load_distillation_teacher(args, device)
    criterion = nn.CrossEntropyLoss()
    emit("training_start", next_epoch=start_epoch, epochs=options.epochs,
         teacher_checkpoint=args.teacher_checkpoint, lr=optimizer.param_groups[0]["lr"])
    stop_reason = "epoch_budget_completed"
    for epoch in range(start_epoch, options.epochs + 1):
        if stale >= options.patience:
            stop_reason = "validation_early_stopping"
            break
        metrics = run_epoch(model, train_loader, criterion, device, args, optimizer, scaler, teacher=teacher)
        validation = validation_accuracy(model, val_loader, device, args.t_min, args.t_max)
        scheduler.step(validation["accuracy"])
        improved = validation["accuracy"] > best["accuracy"]
        if improved:
            best, best_epoch, stale = validation, epoch, 0
        else:
            stale += 1
        if improved:
            save_checkpoint(output / "best_checkpoint.pth", model, args, optimizer, scheduler,
                            scaler, epoch, best, best_epoch, stale, configuration, initialization)
        save_checkpoint(last_path, model, args, optimizer, scheduler, scaler, epoch,
                        best, best_epoch, stale, configuration, initialization)
        emit("epoch_complete", epoch=epoch, validation=validation, training=metrics,
             best_epoch=best_epoch, epochs_without_improvement=stale, lr=optimizer.param_groups[0]["lr"])
    checkpoint = torch.load(output / "best_checkpoint.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    test = validation_accuracy(model, test_loader, device, args.t_min, args.t_max)
    summary = {"stop_reason": stop_reason, "layernorm_count": 0, "dyt_count": len(sites),
               "active_dyt_modules": sites, "validation": best, "test": test,
               "best_epoch": best_epoch, "tta": False,
               "best_checkpoint": str((output / "best_checkpoint.pth").resolve()),
               "source_validation_accuracy": initialization["source_validation"]["accuracy"]}
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    emit("complete", **summary)


if __name__ == "__main__":
    main()
