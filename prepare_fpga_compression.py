#!/usr/bin/env python3
"""Physically prune validated TTFS blocks and prepare a smaller recovery model.

Uses validation for pruning choices, then tests the retained compact model once.
MAC counts are dense software operation estimates, not synthesized FPGA costs.
"""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor

from calibrate_no_layernorm import validation_accuracy
from evaluate_ttfs_cifar10_tta import build_model
from models.convnext import ContinuousTTFSConv2d, DynamicTanh, SpikingBlock
from train_continuous_ttfs_cifar10_32x32_stem1 import build_optimizer


def compact_checkpoint(model, source):
    """Omit identity blocks and renumber surviving blocks, preserving all weights."""
    remap, selected, depths = {}, [], []
    for i, stage in enumerate(model.stages):
        count = 0
        for j, block in enumerate(stage):
            if isinstance(block, nn.Identity):
                continue
            if not isinstance(block, SpikingBlock):
                raise ValueError(f"Unsupported block: stages.{i}.{j}")
            previous, current = f"stages.{i}.{j}", f"stages.{i}.{count}"
            remap[previous] = current
            if isinstance(block.norm, (DynamicTanh, nn.LayerNorm)):
                selected.append(current)
            count += 1
        depths.append(count)
    if not sum(depths):
        raise ValueError("Keep at least one residual block")
    final_norm = isinstance(model.final_norm, (DynamicTanh, nn.LayerNorm))
    architecture = {**source["architecture"], "depths": depths,
                    "ttfs_norm_mode": "none", "layernorm_blocks": selected,
                    "final_score_norm": final_norm}
    args = {**source["args"], "depths": tuple(depths), "ttfs_norm_mode": "none",
            "layernorm_blocks": tuple(selected), "final_score_norm": final_norm}
    state = {}
    for key, value in model.state_dict().items():
        if key.startswith("stages."):
            parts = key.split(".")
            prefix = ".".join(parts[:3])
            key = remap[prefix] + "." + ".".join(parts[3:])
        state[key] = value.detach().cpu().clone()
    checkpoint = {"model": state, "architecture": architecture, "args": args,
                  "epoch": int(source.get("epoch", 0)), "ema": None, "ema_decay": None,
                  "block_index_mapping": remap}
    # Strict reconstruction catches missing, extra, and accidentally renamed weights.
    restored, _ = build_model(checkpoint)
    restored.load_state_dict(state, strict=True)
    return checkpoint, restored


def model_cost(model, resolution=32):
    """Count dense convolution/pointwise MACs for one image, plus DyT elements."""
    h = w = resolution
    macs, dyt_elements, rows = 0, 0, []
    for i, stage in enumerate(model.stages):
        down = model.downsample_layers[i][0]
        conv = down.conv if isinstance(down, ContinuousTTFSConv2d) else down
        kh, kw = conv.kernel_size
        h = (h + 2 * conv.padding[0] - conv.dilation[0] * (kh - 1) - 1) // conv.stride[0] + 1
        w = (w + 2 * conv.padding[1] - conv.dilation[1] * (kw - 1) - 1) // conv.stride[1] + 1
        macs += h * w * conv.out_channels * (conv.in_channels // conv.groups) * kh * kw
        for j, block in enumerate(stage):
            if isinstance(block, nn.Identity):
                continue
            dw = block.dwconv.conv if isinstance(block.dwconv, ContinuousTTFSConv2d) else block.dwconv
            cost = h * w * (dw.out_channels * (dw.in_channels // dw.groups)
                            * math.prod(dw.kernel_size) + block.pw1.weight.numel()
                            + block.pw2.weight.numel())
            macs += cost
            elements = h * w * dw.out_channels if isinstance(block.norm, DynamicTanh) else 0
            dyt_elements += elements
            rows.append({"name": f"stages.{i}.{j}", "dense_macs": cost,
                         "parameters": sum(p.numel() for p in block.parameters()),
                         "dyt_elements": elements})
    macs += model.head.weight.numel()
    if isinstance(model.final_norm, DynamicTanh):
        dyt_elements += model.head.in_features
    parameters = sum(p.numel() for p in model.parameters())
    return {"blocks": len(rows), "stage_depths": [sum(isinstance(b, SpikingBlock) for b in s) for s in model.stages],
            "dyt_count": sum(isinstance(m, DynamicTanh) for m in model.modules()),
            "layernorm_count": sum(isinstance(m, nn.LayerNorm) for m in model.modules()),
            "parameters": parameters, "dense_macs_per_image": macs,
            "dyt_elements_per_image": dyt_elements,
            "parameter_storage_mib": {str(bits): parameters * bits / 8 / 2**20 for bits in (32, 16, 8)},
            "storage_note": "16/8-bit sizes are estimates only; quantization accuracy has not been verified.",
            "cost_note": "Dense MAC proxy; excludes DyT, comparisons, additions, data movement, and FPGA scheduling.",
            "per_block": rows}


def save_compact(path, model, source, score, metadata):
    checkpoint, restored = compact_checkpoint(model, source)
    args = SimpleNamespace(**checkpoint["args"])
    args.output_dir = str(path.parent)
    args.experiment_name = f"fpga_{sum(checkpoint['architecture']['depths'])}_blocks"
    args.lr = 3e-5
    optimizer = build_optimizer(restored, args)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=4, factor=0.5)
    scheduler.best = score["accuracy"]
    checkpoint.update({"args": vars(args), "optimizer": optimizer.state_dict(),
                       "scheduler": scheduler.state_dict(), "scaler": source.get("scaler", {}),
                       "best_val_accuracy": score["accuracy"], "best_validation": score,
                       "best_epoch": checkpoint["epoch"], "epochs_without_improvement": 0,
                       "fpga_compression": metadata})
    temporary = path.with_suffix(".pth.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)
    return checkpoint, restored


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--checkpoint", default="results/cifar10/thirteen_dyt/seed_42/best_checkpoint.pth")
    parser.add_argument("--data_path", default="dataset/_canonical")
    parser.add_argument("--output_dir", default="results/cifar10/fpga_compression/seed_42")
    parser.add_argument("--ablation", default="evaluation/fpga_compression/initial_ablation.json")
    parser.add_argument("--baseline_test_accuracy", type=float, default=93.13)
    options = parser.parse_args()
    output = Path(options.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "compression_summary.json").exists() and (output / "recovery_initial_checkpoint.pth").exists():
        print((output / "compression_summary.json").read_text(), flush=True)
        return
    torch.set_num_threads(2)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    source = torch.load(options.checkpoint, map_location="cpu", weights_only=True)
    model, _ = build_model(source)
    model.load_state_dict(source["model"], strict=True)
    model.to(device).requires_grad_(False).eval()
    baseline_cost = model_cost(model)
    a = source["args"]
    seed = int(a.get("split_seed") or a.get("seed", 42))
    dataset = CIFAR10(options.data_path, train=True, transform=ToTensor(), download=False)
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed)).tolist()[:int(a.get("val_size", 5000))]
    loader = DataLoader(Subset(dataset, indices), batch_size=128, num_workers=4, pin_memory=device.type == "cuda")
    def validate(candidate):
        return validation_accuracy(candidate, loader, device, float(a.get("t_min", 0)), float(a.get("t_max", 1)))
    baseline = validate(model)
    if abs(baseline["accuracy"] - source["best_val_accuracy"]) > 0.02:
        raise RuntimeError("Could not reproduce source validation accuracy")
    def emit(event, **details):
        row = {"event": event, **details}
        temporary = output / "status.json.tmp"
        temporary.write_text(json.dumps(row, indent=2) + "\n")
        temporary.replace(output / "status.json")
        print(json.dumps(row), flush=True)
    ablation = json.loads(Path(options.ablation).read_text())
    if ablation["source_epoch"] != source["epoch"] or Path(ablation["source"]).resolve() != Path(options.checkpoint).resolve():
        raise RuntimeError("Ablation does not describe this source checkpoint")
    safe = [row for row in ablation["candidates"] if row["kind"] == "block" and row["accuracy"] >= baseline["accuracy"]]
    removed, score = [], baseline
    for row in safe:
        name = row["removed"]
        old = model.get_submodule(name)
        model.set_submodule(name, nn.Identity())
        candidate_score = validate(model)
        if candidate_score["accuracy"] >= baseline["accuracy"]:
            removed.append(name)
            score = candidate_score
            emit("accepted_removal", removed=removed, validation=score)
        else:
            model.set_submodule(name, old)
    checkpoint, compact = save_compact(output / "best_checkpoint.pth", model, source, score,
                                     {"source": str(Path(options.checkpoint).resolve()), "removed_blocks": removed})
    compact.to(device).requires_grad_(False).eval()
    verified = validate(compact)
    if verified != score:
        raise RuntimeError("Compacted checkpoint changed validation results")
    test_loader = DataLoader(CIFAR10(options.data_path, train=False, transform=ToTensor(), download=False),
                             batch_size=128, num_workers=4, pin_memory=device.type == "cuda")
    test = validation_accuracy(compact, test_loader, device, float(a.get("t_min", 0)), float(a.get("t_max", 1)))
    cost = model_cost(compact)
    summary = {"baseline_validation": baseline, "baseline_test_accuracy": options.baseline_test_accuracy,
               "validation": verified, "test": test, "tta": False,
               "no_observed_accuracy_loss": verified["accuracy"] >= baseline["accuracy"] and test["accuracy"] >= options.baseline_test_accuracy,
               "removed_blocks": removed, "baseline_cost": baseline_cost, "compact_cost": cost,
               "mac_reduction_percent": 100 * (1 - cost["dense_macs_per_image"] / baseline_cost["dense_macs_per_image"]),
               "parameter_reduction_percent": 100 * (1 - cost["parameters"] / baseline_cost["parameters"]),
               "checkpoint": str((output / "best_checkpoint.pth").resolve()),
               "fpga_synthesis_completed": False, "quantization_verified": False}
    (output / "compression_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    emit("compact_model_verified", **{k: v for k, v in summary.items() if k not in {"baseline_cost", "compact_cost"}}, cost=cost)
    # Rank the next whole-block removal on validation only. This candidate is
    # separate from the accuracy-preserving checkpoint and must recover accuracy.
    candidates = []
    for name, block in tuple(compact.named_modules()):
        if not isinstance(block, SpikingBlock):
            continue
        compact.set_submodule(name, nn.Identity())
        try:
            result = validate(compact)
            candidates.append({"removed": name, **result})
            emit("recovery_candidate", **candidates[-1])
        finally:
            compact.set_submodule(name, block)
    if candidates:
        chosen = max(candidates, key=lambda row: row["accuracy"])
        compact.set_submodule(chosen["removed"], nn.Identity())
        candidate_score = {key: chosen[key] for key in ("accuracy", "correct", "samples")}
        recovery_path = output / "recovery_initial_checkpoint.pth"
        recovery, recovery_model = save_compact(recovery_path, compact, checkpoint, candidate_score,
                                               {"parent": str((output / 'best_checkpoint.pth').resolve()),
                                                "removed_for_recovery": chosen["removed"], "validation_target": baseline["accuracy"]})
        summary["recovery_candidate"] = {"checkpoint": str(recovery_path.resolve()), "validation": candidate_score,
                                         "cost": model_cost(recovery_model), "validation_target": baseline["accuracy"]}
        (output / "compression_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        emit("prepared", safe_validation=verified, safe_test=test, recovery=summary["recovery_candidate"])


if __name__ == "__main__":
    main()
