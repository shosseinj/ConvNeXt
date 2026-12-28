#!/usr/bin/env python3
"""Promote a smaller recovery checkpoint only after its final accuracy check."""

import argparse
import fcntl
import json
import shutil
import time
from pathlib import Path

import torch

from evaluate_ttfs_cifar10_tta import build_model
from prepare_fpga_compression import model_cost


def meets_accuracy_requirement(summary, required_validation, required_test):
    return (summary.get("tta") is False
            and summary.get("validation", {}).get("samples") == 5000
            and summary.get("test", {}).get("samples") == 10000
            and summary["validation"]["accuracy"] >= required_validation
            and summary["test"]["accuracy"] >= required_test)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--compression_dir", default="results/cifar10/fpga_compression/seed_42")
    parser.add_argument("--recovery_dir", default="results/cifar10/fpga_block_recovery/seed_42")
    parser.add_argument("--wait", action="store_true")
    options = parser.parse_args()
    output, recovery = Path(options.compression_dir), Path(options.recovery_dir)
    summary_path = recovery / "training_summary.json"
    deadline = time.monotonic() + 6 * 3600
    while not summary_path.exists():
        if not options.wait:
            raise RuntimeError("Recovery training has not finished")
        if time.monotonic() >= deadline:
            raise TimeoutError("Recovery training did not finish within six hours; retained model unchanged")
        time.sleep(30)
    summary = json.loads(summary_path.read_text())
    # The launcher and an optional background watcher can finish together.
    # Serialize promotion and make an already finalized checkpoint idempotent.
    lock = (output / "recovery_acceptance.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    result_path = output / "recovery_acceptance.json"
    if result_path.exists():
        previous = json.loads(result_path.read_text())
        if previous.get("best_epoch") == summary["best_epoch"]:
            print(json.dumps(previous, indent=2), flush=True)
            return
    deployment = json.loads((output / "deployment_summary.json").read_text())
    required_validation = deployment["baseline"]["validation"]["accuracy"]
    required_test = deployment["baseline"]["test"]["accuracy"]
    checkpoint = torch.load(summary["best_checkpoint"], map_location="cpu", weights_only=True)
    model, _ = build_model(checkpoint)
    model.load_state_dict(checkpoint["model"], strict=True)
    cost = model_cost(model)
    accepted = (meets_accuracy_requirement(summary, required_validation, required_test)
                and cost["blocks"] < deployment["approved_model"]["cost"]["blocks"]
                and cost["dyt_count"] < deployment["approved_model"]["cost"]["dyt_count"]
                and int(checkpoint["epoch"]) == int(summary["best_epoch"]))
    result = {"accepted": accepted, "required_validation_accuracy": required_validation,
              "required_test_accuracy": required_test, "validation": summary["validation"],
              "test": summary["test"], "recovery_cost": cost,
              "checkpoint": summary["best_checkpoint"], "best_epoch": summary["best_epoch"], "tta": False}
    if accepted:
        destination = output / "accuracy_preserved_checkpoint.pth"
        temporary = destination.with_suffix(".pth.tmp")
        shutil.copyfile(summary["best_checkpoint"], temporary)
        temporary.replace(destination)
        deployment["approved_model"] = {"checkpoint": str(destination.resolve()),
                                         "validation": summary["validation"], "test": summary["test"],
                                         "cost": cost, "best_epoch": summary["best_epoch"]}
        deployment["recovery_accepted"] = True
        temporary = output / "deployment_summary.json.tmp"
        temporary.write_text(json.dumps(deployment, indent=2) + "\n")
        temporary.replace(output / "deployment_summary.json")
    (output / "recovery_acceptance.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
