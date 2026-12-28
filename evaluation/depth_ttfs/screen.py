"""Estimate the accuracy cost of reallocating the compact model's depth."""

from pathlib import Path
import torch
from evaluation.compact_ttfs.narrow import main as fit

OUT = Path("results/cifar10/depth_ttfs/seed_42")

# First compare at unchanged widths and parameter count. Deeper trials exchange
# width for more blocks to preserve the strict four-million-parameter budget.
LAYOUTS = {
    "six": ((0, 2, 4, 0), (96, 192, 256, 256)),
    "nine": ((0, 2, 5, 2), (96, 192, 208, 208)),
    "seven": ((0, 2, 4, 1), (96, 192, 240, 224)),
    "eight": ((0, 2, 4, 2), (96, 192, 224, 208)),
    "control": ((0, 2, 3, 1), (96, 192, 256, 256)),
}


def sweep():
    for name, (depths, dims) in LAYOUTS.items():
        path = OUT / name
        if path.exists():
            raise FileExistsError(path)
        print(name, depths, dims, flush=True)
        fit(epochs=5, depths=depths, dims=dims, out=path)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    sweep()
