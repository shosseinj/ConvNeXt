"""Measure local PyTorch inference latency at batch size one, after training ends."""

import json
import statistics
import time
from pathlib import Path
import torch

from evaluation.compact_ttfs.cache import ROOT
from evaluation.compact_ttfs.finish import load
from evaluation.compact_ttfs.train import write_json
from .screen import OUT


@torch.inference_mode()
def measure():
    torch.manual_seed(42)
    selected = json.loads((OUT / "summary.json").read_text())
    paths = dict(baseline=ROOT / "refined/best.pth", selected=Path(selected["path"]))
    models = {k: load(path)[0] for k, path in paths.items()}
    # Synthetic encoded RGB times. No transfers, teacher, encoding or TTA.
    x = torch.rand(1, 3, 32, 32, device="cuda")
    records = {k: [] for k in models}
    for model in models.values():
        for _ in range(40):
            y = model(x)
        assert y.shape == (1, 10) and y.isfinite().all()
    torch.cuda.synchronize()
    for i in range(200):
        for name in (list(models) if i % 2 else list(reversed(models))):
            start = time.perf_counter_ns()
            models[name](x)
            torch.cuda.synchronize()
            records[name].append((time.perf_counter_ns() - start) / 1e6)
    result = dict(
        device=torch.cuda.get_device_name(),
        precision="FP32",
        batch_size=1,
        warmup=40,
        samples_per_model=200,
        units="ms",
        inputs="synthetic times on device",
        timing="synchronized wall clock, alternating, PyTorch eager mode",
    )
    for name, times in records.items():
        result[name] = dict(
            path=str(paths[name]),
            median=statistics.median(times),
            p90=statistics.quantiles(times, n=10)[8],
        )
    print(json.dumps(result, indent=2))
    write_json(OUT / "latency.json", result)


if __name__ == "__main__":
    measure()
