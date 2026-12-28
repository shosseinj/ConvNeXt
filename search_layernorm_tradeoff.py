#!/usr/bin/env python3
"""Automatically prune LayerNorms, validate each change, and try bounded recovery."""

import argparse
import copy
import json
import math
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor

from calibrate_no_layernorm import validation_accuracy
from evaluate_ttfs_cifar10_tta import build_model
from models.convnext import configure_ttfs_surrogate
from train_continuous_ttfs_cifar10_32x32_stem1 import (
    architecture_metadata, args_parser, build_loaders, build_optimizer, run_epoch,
)


def active_layernorms(model):
    return tuple(name for name, module in model.named_modules() if isinstance(module, nn.LayerNorm))


def remove_layernorm(model, name):
    """Physically remove one normalization operation and return a restore callback."""
    if name == "final_norm":
        old = model.final_norm
        if not isinstance(old, nn.LayerNorm):
            raise ValueError(f"{name} is not an active LayerNorm")
        model.final_norm = nn.Identity()
        def restore():
            model.final_norm = old
    else:
        parent, child = name.rsplit(".", 1)
        block = model.get_submodule(parent)
        if child != "norm" or not isinstance(block.norm, nn.LayerNorm):
            raise ValueError(f"{name} is not an active block LayerNorm")
        old, old_mode = block.norm, block.ttfs_norm_mode
        block.norm = None
        block.ttfs_norm_mode = "none"
        def restore():
            block.norm, block.ttfs_norm_mode = old, old_mode
    return restore


@contextmanager
def temporarily_remove_layernorm(model, name):
    restore = remove_layernorm(model, name)
    try:
        yield
    finally:
        restore()


def choose_removal(candidates, target):
    qualifying = [row for row in candidates if row["accuracy"] >= target]
    return max(qualifying, key=lambda row: row["accuracy"]) if qualifying else None


def make_training_args(source, active, options, output):
    args = args_parser(["--experiment_name", "auto_layernorm_search"])
    architecture = source["architecture"]
    saved = source["args"]
    args.dataset = "cifar10"
    args.data_path = options.data_path
    args.output_dir = str(output)
    args.seed = int(saved.get("seed", 42))
    args.split_seed = int(saved.get("split_seed") or args.seed)
    args.val_size = int(saved.get("val_size", 5000))
    args.num_classes = int(architecture["num_classes"])
    args.dims, args.depths = tuple(architecture["dims"]), tuple(architecture["depths"])
    args.dw_kernel_size = int(architecture["depthwise_kernel_size"])
    for field in ("dwconv_mode", "downsample_mode", "residual_operator", "pw2_mode"):
        setattr(args, field, architecture[field])
    args.stage_delays = ",".join(str(x) for x in architecture["stage_delays"])
    args.t_min, args.t_max = float(saved.get("t_min", 0.0)), float(saved.get("t_max", 1.0))
    args.ttfs_norm_mode = "none"
    args.layernorm_blocks = tuple(name.removesuffix(".norm") for name in active if name != "final_norm")
    args.final_score_norm = "final_norm" in active
    args.lr = options.lr
    args.batch_size, args.num_workers = options.batch_size, options.num_workers
    args.ema = False
    args.mixup_alpha = args.cutmix_alpha = args.random_erasing = args.label_smoothing = 0.0
    args.randaugment, args.randaugment_magnitude = True, 5
    args.teacher_checkpoint = str(Path(getattr(options, "teacher_checkpoint", None) or options.checkpoint).resolve())
    args.ttfs_surrogate_slope = 0.05
    return args


def export_checkpoint(path, source, model, args, accuracy, epoch, metadata,
                      optimizer=None, scheduler=None, scaler=None):
    checkpoint = {
        "model": model.state_dict(), "architecture": architecture_metadata(args),
        "args": {**vars(args), "layernorm_search": metadata},
        "epoch": epoch, "best_epoch": epoch, "best_val_accuracy": accuracy,
        "epochs_without_improvement": 0, "ema": None, "ema_decay": None,
        "layernorm_search": metadata,
    }
    optimizer = optimizer or build_optimizer(model, args)
    if scheduler is None:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", patience=3, factor=0.7, min_lr=1e-6,
        )
        scheduler.best = accuracy
    checkpoint["optimizer"] = optimizer.state_dict()
    checkpoint["scheduler"] = scheduler.state_dict()
    checkpoint["scaler"] = scaler.state_dict() if scaler is not None else source["scaler"]
    temporary = path.with_suffix(".pth.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--checkpoint", default="./best_checkpoint.pth")
    parser.add_argument("--teacher_checkpoint", default=None)
    parser.add_argument("--data_path", default="./dataset/_canonical")
    parser.add_argument("--output_dir", default="./results/cifar10/automatic_layernorm_search/seed_42")
    parser.add_argument("--target_validation", type=float, default=91.0)
    parser.add_argument("--max_finetune_attempts", type=int, default=3)
    parser.add_argument("--finetune_epochs", type=int, default=5)
    parser.add_argument("--final_finetune_epochs", type=int, default=None)
    parser.add_argument("--target_layernorms", type=int, default=None,
                        help="Force pruning to this exact count, allowing recovery below the accuracy floor.")
    parser.add_argument("--max_candidate_drop", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    options = parser.parse_args()
    if (not 0.0 < options.target_validation <= 100.0 or options.finetune_epochs < 1
            or options.max_finetune_attempts < 0 or options.batch_size < 1
            or options.num_workers < 0 or not math.isfinite(options.lr) or options.lr <= 0.0
            or not math.isfinite(options.max_candidate_drop) or options.max_candidate_drop < 0.0
            or (options.final_finetune_epochs is not None and options.final_finetune_epochs < 1)
            or (options.target_layernorms is not None and options.target_layernorms < 0)):
        parser.error("Invalid accuracy target or recovery budget")
    output = Path(options.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "search_summary.json").exists():
        print((output / "search_summary.json").read_text(), flush=True)
        return
    configuration = vars(options)
    config_path = output / "search_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != configuration:
        raise RuntimeError("Search settings changed; use a new output directory")
    config_path.write_text(json.dumps(configuration, indent=2) + "\n")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = torch.load(options.checkpoint, map_location="cpu", weights_only=True)
    if source["args"].get("dataset") != "cifar10":
        raise ValueError("Automatic search currently requires a CIFAR-10 source checkpoint")
    torch.manual_seed(int(source["args"].get("seed", 42)))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.benchmark = True
    original, _ = build_model(source)
    original.load_state_dict(source["model"], strict=True)
    if options.target_layernorms is not None and options.target_layernorms > len(active_layernorms(original)):
        raise ValueError("Target LayerNorm count exceeds the source model's count")
    if options.teacher_checkpoint:
        teacher_source = torch.load(options.teacher_checkpoint, map_location="cpu", weights_only=True)
        for field in ("num_classes", "dims", "depths"):
            if teacher_source["architecture"][field] != source["architecture"][field]:
                raise ValueError(f"Teacher and student must match {field}")
        teacher, _ = build_model(teacher_source)
        teacher.load_state_dict(teacher_source["model"], strict=True)
    else:
        teacher = copy.deepcopy(original)
    teacher.to(device).requires_grad_(False).eval()
    current = original.to(device).eval()
    args = make_training_args(source, active_layernorms(current), options, output)
    # Canonical CIFAR batch order reproduces the original checkpoint's split.
    train_loader, val_loader, _ = build_loaders(args)
    state_path, status_path = output / "search_state.json", output / "status.json"
    state = {"attempts_used": 0, "attempted_recoveries": [], "accepted": [], "epoch": int(source["epoch"])}
    if state_path.exists():
        state = json.loads(state_path.read_text())
        checkpoint = torch.load(output / "best_checkpoint.pth", map_location="cpu", weights_only=True)
        current, _ = build_model(checkpoint)
        current.load_state_dict(checkpoint["model"], strict=True)
        current.to(device).eval()
    started = time.time()

    def emit(event, **details):
        row = {
            "event": event, "seconds": time.time() - started,
            "best_layernorm_count": len(active_layernorms(current)),
            "target_layernorm_count": options.target_layernorms,
            "best_validation_accuracy": score["accuracy"], **details,
        }
        with (output / "search_events.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        temporary = status_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(row, indent=2) + "\n")
        temporary.replace(status_path)
        print(json.dumps(row), flush=True)

    def validate(model):
        return validation_accuracy(model, val_loader, device, args.t_min, args.t_max)

    def save_current(score, metadata):
        active = active_layernorms(current)
        current_args = make_training_args(source, active, options, output)
        metadata = {"validation": score, "active_layernorms": active, **metadata}
        export_checkpoint(output / "best_checkpoint.pth", source, current, current_args,
                          score["accuracy"], state["epoch"], metadata)
        (output / "frontier").mkdir(exist_ok=True)
        export_checkpoint(output / "frontier" / f"layernorms_{len(active):02d}.pth",
                          source, current, current_args, score["accuracy"], state["epoch"], metadata)
        state_path.write_text(json.dumps(state, indent=2) + "\n")

    score = validate(current)
    if not state_path.exists():
        recorded = float(source["best_val_accuracy"])
        if abs(score["accuracy"] - recorded) > 0.5:
            raise RuntimeError(f"Original split was not reproduced: recorded={recorded}, measured={score['accuracy']}")
        if score["accuracy"] < options.target_validation and options.target_layernorms is None:
            raise RuntimeError("Starting model does not meet the declared validation target")
        save_current(score, {"method": "original"})
    emit("start", layernorm_count=len(active_layernorms(current)), validation=score,
         target_validation=options.target_validation, attempts_used=state["attempts_used"])
    stop_reason = "all_layernorms_removed"
    force_count = options.target_layernorms is not None
    while active_layernorms(current) and (
        not force_count or len(active_layernorms(current)) > options.target_layernorms
    ):
        active = active_layernorms(current)
        candidates = []
        for name in active:
            with temporarily_remove_layernorm(current, name):
                result = validate(current)
            row = {"removed": name, **result, "layernorm_count": len(active) - 1}
            candidates.append(row)
            emit("candidate", current_layernorm_count=len(active), **row)
        chosen = choose_removal(candidates, options.target_validation)
        if chosen:
            remove_layernorm(current, chosen["removed"])
            score = {key: chosen[key] for key in ("accuracy", "correct", "samples")}
            state["accepted"].append({"method": "direct_removal", **chosen})
            save_current(score, {"method": "direct_removal", "removed": chosen["removed"]})
            emit("accepted", layernorm_count=len(active_layernorms(current)), validation=score,
                 removed=chosen["removed"], active_layernorms=active_layernorms(current))
            continue
        if state["attempts_used"] >= options.max_finetune_attempts:
            stop_reason = "recovery_budget_exhausted"
            break
        base_key = ",".join(active)
        remaining = [
            row for row in candidates
            if (force_count or row["accuracy"] >= options.target_validation - options.max_candidate_drop)
            and {"base": base_key, "removed": row["removed"]} not in state["attempted_recoveries"]
        ]
        if not remaining:
            stop_reason = "no_near_target_candidate_within_bounded_recovery_policy"
            break
        chosen = max(remaining, key=lambda row: row["accuracy"])
        state["attempts_used"] += 1
        state["attempted_recoveries"].append({"base": base_key, "removed": chosen["removed"]})
        state_path.write_text(json.dumps(state, indent=2) + "\n")
        parent = torch.load(output / "best_checkpoint.pth", map_location="cpu", weights_only=True)
        candidate, _ = build_model(parent)
        candidate.load_state_dict(parent["model"], strict=True)
        candidate.to(device).requires_grad_(True)
        remove_layernorm(candidate, chosen["removed"])
        configure_ttfs_surrogate(candidate, 0.05)
        candidate.head_dropout.p = 0.1
        attempt_dir = output / f"recovery_attempt_{state['attempts_used']:02d}"
        attempt_dir.mkdir(exist_ok=True)
        candidate_args = make_training_args(source, active_layernorms(candidate), options, attempt_dir)
        optimizer = build_optimizer(candidate, candidate_args)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=3, factor=0.7, min_lr=1e-6)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        best_recovery = {key: chosen[key] for key in ("accuracy", "correct", "samples")}
        export_checkpoint(attempt_dir / "best_checkpoint.pth", source, candidate, candidate_args,
                          best_recovery["accuracy"], state["epoch"], {"method": "recovery_start"})
        recovery_epochs = options.finetune_epochs
        if force_count and len(active_layernorms(candidate)) == options.target_layernorms:
            recovery_epochs = options.final_finetune_epochs or recovery_epochs
        emit("recovery_start", attempt=state["attempts_used"], removed=chosen["removed"],
             layernorm_count=len(active_layernorms(candidate)), validation=best_recovery,
             epochs=recovery_epochs)
        criterion = nn.CrossEntropyLoss()
        for epoch in range(1, recovery_epochs + 1):
            metrics = run_epoch(candidate, train_loader, criterion, device, candidate_args,
                                optimizer, scaler, teacher=teacher)
            result = validate(candidate)
            scheduler.step(result["accuracy"])
            row = {"epoch": epoch, "validation": result, "training": metrics}
            with (attempt_dir / "train_log.jsonl").open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            emit("recovery_epoch", attempt=state["attempts_used"], epoch=epoch,
                 layernorm_count=len(active_layernorms(candidate)), validation=result,
                 best_validation=max(best_recovery["accuracy"], result["accuracy"]))
            if result["accuracy"] > best_recovery["accuracy"]:
                best_recovery = result
                export_checkpoint(attempt_dir / "best_checkpoint.pth", source, candidate, candidate_args,
                                  result["accuracy"], state["epoch"] + epoch,
                                  {"method": "recovery", "removed": chosen["removed"], "recovery_epoch": epoch},
                                  optimizer, scheduler, scaler)
        if force_count or best_recovery["accuracy"] >= options.target_validation:
            recovered = torch.load(attempt_dir / "best_checkpoint.pth", map_location="cpu", weights_only=True)
            current, _ = build_model(recovered)
            current.load_state_dict(recovered["model"], strict=True)
            current.to(device).eval()
            state["epoch"] = recovered["epoch"]
            state["accepted"].append({"method": "forced_count_recovery" if force_count else "recovery", "removed": chosen["removed"], "accuracy": best_recovery["accuracy"], "layernorm_count": len(active_layernorms(current))})
            score = best_recovery
            save_current(score, {"method": "recovery", "attempt": state["attempts_used"]})
            emit("accepted_recovery", layernorm_count=len(active_layernorms(current)), validation=score,
                 forced_count=force_count, validation_target_met=score["accuracy"] >= options.target_validation)
        else:
            emit("rejected_recovery", attempt=state["attempts_used"], validation=best_recovery,
                 retained_layernorm_count=len(active_layernorms(current)), retained_validation=score)
        del candidate, optimizer, scheduler, scaler
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if force_count and len(active_layernorms(current)) == options.target_layernorms:
        stop_reason = "target_layernorm_count_reached"
    # Test labels are used once, after selection ends, and never guide the search.
    test_loader = DataLoader(CIFAR10(options.data_path, train=False, transform=ToTensor(), download=False),
                             batch_size=options.batch_size, num_workers=options.num_workers, pin_memory=device.type == "cuda")
    test = validation_accuracy(current, test_loader, device, args.t_min, args.t_max)
    summary = {
        "stop_reason": stop_reason, "layernorm_count": len(active_layernorms(current)),
        "active_layernorms": active_layernorms(current), "validation": score, "test": test,
        "test_above_90_percent": test["accuracy"] > 90.0,
        "target_layernorm_count": options.target_layernorms,
        "target_count_met": not force_count or len(active_layernorms(current)) == options.target_layernorms,
        "validation_target_met": score["accuracy"] >= options.target_validation,
        "finetune_attempts_used": state["attempts_used"], "accepted_steps": state["accepted"],
        "best_checkpoint": str((output / "best_checkpoint.pth").resolve()),
        "global_minimum_proven": False,
    }
    (output / "search_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    emit("complete", **summary)


if __name__ == "__main__":
    main()
