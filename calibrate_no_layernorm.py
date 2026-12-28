#!/usr/bin/env python3
"""Bounded, training-only calibration of silent TTFS pointwise branches."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from torchvision.transforms import ToTensor

from evaluate_ttfs_cifar10_tta import CIFAR10_CLASSES, build_model, encode, selected_state
from train_continuous_ttfs_cifar10_32x32_stem1 import build_optimizer
from ttfs_features import balanced_feature_loss, branch_activity


def calibration_parameters(model, block_names):
    model.requires_grad_(False)
    parameters = []
    for name in block_names:
        block = model.get_submodule(name)
        if block.pw2_mode != "ttfs":
            raise ValueError("Calibration requires TTFS pointwise outputs")
        for parameter in (block.pw1.weight, block.pw2.weight, block.D_mid, block.D_out):
            parameter.requires_grad_(True)
            parameters.append(parameter)
    if not parameters:
        raise ValueError("No calibration parameters selected")
    return parameters


def pointwise_calibration_loss(student, teacher, block_names):
    """Fit detached local inputs: neither cutoff nor min can mask this loss."""
    losses = []
    for name in block_names:
        block, target = student.get_submodule(name), teacher.get_submodule(name)
        mid_input = block.t_pw1_input_spike.detach()
        out_input = block.t_mid_spike.detach()
        mid_delay = block._bounded_delay(block.D_mid, mid_input.device, mid_input.dtype)
        out_delay = block._bounded_delay(block.D_out, out_input.device, out_input.dtype)
        raw_mid = F.linear(
            mid_input - block.t_min, block.effective_pointwise_weight(block.pw1.weight)
        ) + block.t_max - mid_delay
        raw_out = F.linear(
            out_input - block.t_min, block.effective_pointwise_weight(block.pw2.weight)
        ) + block.t_max - out_delay
        losses.extend((
            balanced_feature_loss(raw_mid, target.t_mid_spike, block.t_max),
            balanced_feature_loss(raw_out, target.t_out_spike, block.t_max),
        ))
    return torch.stack(losses).mean()


def split_indices(size, val_size, seed):
    if not 0 < val_size < size:
        raise ValueError("Validation size must leave nonempty training and validation splits")
    indices = torch.randperm(size, generator=torch.Generator().manual_seed(seed)).tolist()
    return indices[val_size:], indices[:val_size]


@torch.inference_mode()
def validation_accuracy(model, loader, device, t_min, t_max):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            output = model(encode(images, t_min, t_max))
        if not torch.isfinite(output).all():
            raise FloatingPointError("Non-finite validation logits")
        correct += int(output.argmax(-1).eq(labels).sum())
        total += labels.numel()
    return {"accuracy": 100.0 * correct / total, "correct": correct, "samples": total}


def choose_blocks(activity):
    return [
        name for name, row in activity["blocks"].items()
        if row["silent_fraction"] > 0.999 and row["branch_wins_fraction"] < 0.0001
    ]


def save_candidate(path, source, model, validation, metadata):
    checkpoint = copy.copy(source)
    checkpoint["model"] = model.state_dict()
    checkpoint["ema"] = None
    checkpoint["ema_decay"] = None
    checkpoint["best_val_accuracy"] = validation["accuracy"]
    checkpoint["epochs_without_improvement"] = 0
    checkpoint["args"] = dict(source["args"])
    checkpoint["args"]["output_dir"] = str(path.parent)
    checkpoint["args"]["experiment_name"] = "cifar10_fully_ttfs_no_layernorm_calibrated_seed42"
    checkpoint["calibration"] = metadata
    checkpoint["args"]["calibration"] = metadata
    # Reset moments after changing the optimization objective and selected weights.
    optimizer = build_optimizer(model, SimpleNamespace(**checkpoint["args"]))
    checkpoint["optimizer"] = optimizer.state_dict()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=8, factor=0.7, min_lr=1e-6,
        threshold=0.02, threshold_mode="abs",
    )
    scheduler.best = validation["accuracy"]
    checkpoint["scheduler"] = scheduler.state_dict()
    temporary = path.with_suffix(".pth.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--student_checkpoint", required=True)
    parser.add_argument("--teacher_checkpoint", required=True)
    parser.add_argument("--data_path", default="./dataset")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    options = parser.parse_args()
    if min(options.steps, options.batch_size, options.eval_every) < 1 or options.lr <= 0:
        parser.error("Steps, batch size, evaluation interval and learning rate must be positive")
    output_dir = Path(options.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "calibration_metrics.jsonl").exists():
        raise RuntimeError("Calibration metrics already exist; use a new output directory")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = torch.load(options.student_checkpoint, map_location="cpu", weights_only=True)
    teacher_source = torch.load(options.teacher_checkpoint, map_location="cpu", weights_only=True)
    student, architecture = build_model(source)
    teacher, teacher_architecture = build_model(teacher_source)
    student.load_state_dict(source["model"], strict=True)
    teacher_state, teacher_weights = selected_state(teacher_source, "auto")
    teacher.load_state_dict(teacher_state, strict=True)
    if any("layernorm" in type(m).__name__.lower() for m in student.modules()):
        raise ValueError("Student must contain no LayerNorm")
    for key in ("dims", "depths", "num_classes", "input_resolution"):
        if architecture[key] != teacher_architecture[key]:
            raise ValueError(f"Teacher and student must match {key}")
    saved_args = source["args"]
    if saved_args["dataset"] != "cifar10":
        raise ValueError("This pilot uses CIFAR-10 image folders")
    t_min, t_max = saved_args.get("t_min", 0.0), saved_args.get("t_max", 1.0)
    for key, value in (("t_min", t_min), ("t_max", t_max)):
        if teacher_source["args"].get(key, value) != value:
            raise ValueError("Teacher and student must use identical TTFS time ranges")
    seed = saved_args.get("split_seed", saved_args["seed"])
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
    dataset = ImageFolder(Path(options.data_path) / "train", transform=ToTensor())
    if tuple(dataset.classes) != CIFAR10_CLASSES:
        raise ValueError("Unexpected CIFAR-10 class order")
    train_indices, val_indices = split_indices(len(dataset), saved_args["val_size"], seed)
    loader_options = {
        "num_workers": options.num_workers, "pin_memory": device.type == "cuda",
        "persistent_workers": options.num_workers > 0,
    }
    train_loader = DataLoader(
        Subset(dataset, train_indices), batch_size=options.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed), **loader_options,
    )
    val_loader = DataLoader(Subset(dataset, val_indices), batch_size=128, **loader_options)
    activity_loader = DataLoader(Subset(dataset, train_indices[:64]), batch_size=32)
    student.to(device).eval()
    teacher.to(device).requires_grad_(False).eval()
    baseline_validation = validation_accuracy(student, val_loader, device, t_min, t_max)
    baseline_activity = branch_activity(student, activity_loader, device, t_min, t_max)
    names = choose_blocks(baseline_activity)
    parameters = calibration_parameters(student, names)
    optimizer = torch.optim.Adam(parameters, lr=options.lr)
    configuration = {
        **vars(options), "selected_blocks": names, "teacher_weights": teacher_weights,
        "source_epoch": source["epoch"], "training_samples": len(train_indices),
        "validation_samples": len(val_indices), "test_used": False,
        "baseline_validation": baseline_validation, "baseline_activity": baseline_activity,
        "criterion_to_continue": "validation gain >=0.2 points and at least one branch wins min on >=0.01% of diagnostic elements",
    }
    (output_dir / "config.json").write_text(json.dumps(configuration, indent=2) + "\n")
    print(json.dumps({"event": "baseline", **configuration}), flush=True)
    best_validation = baseline_validation
    best_activity = baseline_activity
    best_step = 0
    metadata = {"source_checkpoint": str(Path(options.student_checkpoint).resolve()), "steps": 0}
    save_candidate(output_dir / "best_checkpoint.pth", source, student, best_validation, metadata)
    iterator = iter(train_loader)
    started = time.time()
    for step in range(1, options.steps + 1):
        try:
            images, _ = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            images, _ = next(iterator)
        images = encode(images.to(device), t_min, t_max)
        # Fixed hard forward operations; direct raw-time losses supply local gradients.
        with torch.no_grad():
            teacher(images)
            student(images)
        optimizer.zero_grad(set_to_none=True)
        loss = pointwise_calibration_loss(student, teacher, names)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite calibration loss")
        loss.backward()
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters):
            raise FloatingPointError("Missing or non-finite calibration gradients")
        torch.nn.utils.clip_grad_norm_(parameters, 5.0)
        optimizer.step()
        if step % 25 == 0:
            print(json.dumps({"event": "calibration", "step": step, "loss": loss.item(), "seconds": time.time() - started}), flush=True)
        if step % options.eval_every == 0 or step == options.steps:
            validation = validation_accuracy(student, val_loader, device, t_min, t_max)
            activity = branch_activity(student, activity_loader, device, t_min, t_max)
            row = {"step": step, "loss": loss.item(), "validation": validation, "activity": activity}
            with (output_dir / "calibration_metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            print(json.dumps({"event": "validation", **row}), flush=True)
            metadata = {"source_checkpoint": str(Path(options.student_checkpoint).resolve()), "steps": step, "selected_blocks": names, "validation": validation, "activity": activity}
            if validation["accuracy"] > best_validation["accuracy"]:
                best_validation, best_activity, best_step = validation, activity, step
                save_candidate(output_dir / "best_checkpoint.pth", source, student, best_validation, metadata)
    save_candidate(output_dir / "last_calibrated_checkpoint.pth", source, student, validation, metadata)
    recovered = [name for name in names if best_activity["blocks"][name]["branch_wins_fraction"] >= 0.0001]
    improved = best_validation["accuracy"] - baseline_validation["accuracy"] >= 0.2 - 1e-8
    summary = {
        "steps": options.steps, "selected_blocks": names, "seconds": time.time() - started,
        "baseline_validation": baseline_validation, "best_validation": best_validation,
        "last_validation": validation, "best_step": best_step,
        "baseline_activity": baseline_activity, "best_activity": best_activity,
        "last_activity": activity, "recovered_blocks_at_best_step": recovered,
        "continue_training": improved and bool(recovered),
        "best_checkpoint": str(output_dir / "best_checkpoint.pth"),
        "student_layernorm_modules": 0, "test_used": False,
    }
    (output_dir / "calibration_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"event": "complete", **summary}), flush=True)


if __name__ == "__main__":
    main()
