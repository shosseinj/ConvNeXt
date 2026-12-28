#!/usr/bin/env python3
"""Compare compact variants under matched inference settings and retain accuracy."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor

from calibrate_no_layernorm import validation_accuracy
from evaluate_ttfs_cifar10_tta import build_model, encode
from prepare_fpga_compression import model_cost, save_compact


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--checkpoint", default="results/cifar10/thirteen_dyt/seed_42/best_checkpoint.pth")
    parser.add_argument("--output_dir", default="results/cifar10/fpga_compression/seed_42")
    parser.add_argument("--data_path", default="dataset/_canonical")
    options = parser.parse_args()
    root = Path(options.output_dir)
    deployment_path = root / "deployment_summary.json"
    if deployment_path.exists():
        print(deployment_path.read_text(), flush=True)
        return
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    source = torch.load(options.checkpoint, map_location="cpu", weights_only=True)
    original, _ = build_model(source)
    original.load_state_dict(source["model"], strict=True)
    one, _ = build_model(source)
    one.load_state_dict(source["model"], strict=True)
    one.stages[0][0] = nn.Identity()
    one_path = root / "eleven_blocks_checkpoint.pth"
    _, one = save_compact(one_path, one, source, source["best_validation"],
                          {"source": str(Path(options.checkpoint).resolve()), "removed_blocks": ["stages.0.0"]})
    ten_path = root / "best_checkpoint.pth"
    compact_source = torch.load(ten_path, map_location="cpu", weights_only=True)
    ten, _ = build_model(compact_source)
    ten.load_state_dict(compact_source["model"], strict=True)
    models = {"original_12_blocks": original, "compact_11_blocks": one, "compact_10_blocks": ten}
    paths = {"original_12_blocks": Path(options.checkpoint), "compact_11_blocks": one_path,
             "compact_10_blocks": ten_path}
    device = torch.device("cuda")
    for model in models.values():
        model.to(device).requires_grad_(False).eval()
    a = source["args"]
    t_min, t_max = float(a.get("t_min", 0)), float(a.get("t_max", 1))
    train = CIFAR10(options.data_path, train=True, transform=ToTensor(), download=False)
    indices = torch.randperm(len(train), generator=torch.Generator().manual_seed(
        int(a.get("split_seed") or a.get("seed", 42)))).tolist()[:int(a.get("val_size", 5000))]
    val_loader = DataLoader(Subset(train, indices), batch_size=16, num_workers=2, pin_memory=True)
    validation = {name: validation_accuracy(model, val_loader, device, t_min, t_max)
                  for name, model in models.items()}
    loader = DataLoader(CIFAR10(options.data_path, train=False, transform=ToTensor(), download=False),
                        batch_size=16, num_workers=2, pin_memory=True)
    correct, disagreements = dict.fromkeys(models, 0), dict.fromkeys(models, 0)
    samples = 0
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = encode(images.to(device), t_min, t_max), labels.to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                predictions = {name: model(images).argmax(-1) for name, model in models.items()}
            for name, prediction in predictions.items():
                correct[name] += int(prediction.eq(labels).sum())
                disagreements[name] += int(prediction.ne(predictions["original_12_blocks"]).sum())
            samples += len(labels)
    rows = {name: {"test_accuracy": 100 * correct[name] / samples, "correct": correct[name],
                   "prediction_disagreements_with_original": disagreements[name],
                   "validation": validation[name], "cost": model_cost(model)}
            for name, model in models.items()}
    summary = json.loads((root / "compression_summary.json").read_text())
    required_val = max(source["best_val_accuracy"], validation["original_12_blocks"]["accuracy"])
    required_test = max(summary["baseline_test_accuracy"], rows["original_12_blocks"]["test_accuracy"])
    eligible = [name for name in rows if rows[name]["test_accuracy"] >= required_test
                and validation[name]["accuracy"] >= required_val]
    selected = min(eligible, key=lambda name: rows[name]["cost"]["blocks"]) if eligible else "original_12_blocks"
    destination = root / "accuracy_preserved_checkpoint.pth"
    temporary = destination.with_suffix(".pth.tmp")
    shutil.copyfile(paths[selected], temporary)
    temporary.replace(destination)
    matched = {"test_samples": samples, "amp": True, "batch_size": 16, "tta": False,
               "cudnn_benchmark": False, "models": rows, "selected_model": selected,
               "selected_checkpoint": str(destination.resolve())}
    report_path = Path("evaluation/fpga_compression/matched_test.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(matched, indent=2) + "\n")
    def row(name):
        return {"validation": validation[name], "cost": rows[name]["cost"],
                "test": {"accuracy": rows[name]["test_accuracy"], "correct": correct[name], "samples": samples}}
    report = {"baseline": row("original_12_blocks"),
              "approved_model": {**row(selected), "checkpoint": str(destination.resolve()),
                                 "prediction_disagreements_with_original": disagreements[selected]},
              "no_observed_accuracy_loss": selected in eligible, "tta": False,
              "fpga_synthesis_completed": False, "quantization_verified": False}
    for key in ("dense_macs_per_image", "parameters", "dyt_elements_per_image"):
        report[key + "_reduction_percent"] = 100 * (1 - rows[selected]["cost"][key] / rows["original_12_blocks"]["cost"][key])
    deployment_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
