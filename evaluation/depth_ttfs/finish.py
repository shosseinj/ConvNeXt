"""Refine and verify one architecture selected from the matched depth trials."""

import argparse
import json
import torch

from evaluation.compact_ttfs.finish import refine, verify
from evaluation.compact_ttfs.train import write_json
from .screen import LAYOUTS, OUT


def select():
    results = {}
    for name, (depths, dims) in LAYOUTS.items():
        path = OUT / name
        history = [json.loads(line) for line in (path / "history.jsonl").read_text().splitlines()]
        assert [row["epoch"] for row in history] == list(range(1, 6))
        best = max(history, key=lambda r: r["accuracy"])
        checkpoint = torch.load(path / "best.pth", weights_only=True, map_location="cpu", mmap=True)
        assert tuple(checkpoint["architecture"]["depths"]) == depths
        assert tuple(checkpoint["architecture"]["dims"]) == dims
        assert checkpoint["best_val_accuracy"] == best["accuracy"]
        params = sum(t.numel() for t in checkpoint["model"].values())
        assert params == checkpoint["training"]["parameters"] < 4_000_000
        results[name] = dict(
            depths=depths,
            dims=dims,
            params=params,
            macs=checkpoint["training"]["macs"],
            val_accuracy=best["accuracy"],
            epoch=best["epoch"],
        )
    # The control already had a full training run. Select among changed layouts.
    winner = max(
        (k for k in results if k != "control"),
        key=lambda k: (results[k]["val_accuracy"], -results[k]["params"]),
    )
    write_json(OUT / "comparison.json", dict(screen=results, selected=winner))
    print(json.dumps(results, indent=2), flush=True)
    return OUT / winner / "best.pth"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["refine", "verify"])
    parser.add_argument("--epochs", type=int, default=14)
    options = parser.parse_args()
    best = select()
    if options.action == "refine":
        refine(
            options.epochs, path=best, out=OUT / "refined", rates=(0.000035, 0.0002), ema_decay=0.99
        )
    else:

        def score(path):
            return torch.load(path, weights_only=True, map_location="cpu", mmap=True)[
                "best_val_accuracy"
            ]

        verify(path=max((best, OUT / "refined/best.pth"), key=score), root=OUT)
