"""Sensitivity of the original 8-block checkpoint to reduced precision.
DyT, delays, biases and accumulation stay FP32. Not a fixed-point deployment.
"""

import torch
import torch.nn.functional as F
from evaluation.compact_ttfs.finish import data, evaluate, load, times
from evaluation.compact_ttfs.train import write_json
from .teacher import ROOT


class Study:
    def __init__(self, m):
        self.model = m
        self.ranges = {}
        self.bits = 0

    def feature(self, name, x):
        if not self.bits:
            lo, hi = torch.aminmax(x)
            bounds = torch.stack([-lo, hi]).clamp_min(0)
            self.ranges[name] = torch.maximum(self.ranges.get(name, bounds), bounds)
            return x
        neg, pos = self.ranges[name]
        levels = 2**self.bits - 1
        scale = (neg + pos).clamp_min(1e-8) / levels
        zero = (neg / scale).round()
        return ((x / scale).round() + zero).clamp_(0, levels).sub_(zero).mul_(scale)

    def eval(self):
        return self

    def __call__(self, x):
        m = self.model
        for i, stage in enumerate(m.stages):
            x = self.feature(f"down{i}", m.downsample_layers[i](x))
            for j, b in enumerate(stage):
                key = f"{i}.{j}."
                t = self.feature(key + "dw", b.dwconv(x)).permute(0, 2, 3, 1)
                t = self.feature(key + "norm", -b.norm(-t))
                for label, layer, d in [("mid", b.pw1, b.D_mid), ("out", b.pw2, b.D_out)]:
                    t = F.linear(t, layer.weight) + (1.0 - b.max_delay * d.sigmoid())
                    t = self.feature(key + label, t.clamp_max(1.0))
                x = self.feature(key + "min", torch.minimum(x, t.permute(0, 3, 1, 2).contiguous()))
        scores = self.feature("head", m.final_norm(-x.mean((-1, -2))))
        return m.head(scores)


@torch.inference_mode()
def trial(w, a, ranges):
    model, _ = load(ROOT / "student/best.pth")
    levels = 2 ** (w - 1) - 1
    count = 0
    for layer in model.modules():
        if isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear)):
            t = layer.weight
            count += t.numel()
            scale = t.abs().amax(tuple(range(1, t.ndim)), keepdim=True).clamp_min(1e-9) / levels
            t.copy_((t / scale).round().clamp(-levels, levels) * scale)
    q = Study(model)
    q.ranges = ranges
    q.bits = a
    return q, count


@torch.inference_mode()
def run():
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model, _ = load(ROOT / "student/best.pth")
    images, labels = data(True)
    study = Study(model)
    for batch in images[5000:6024].split(128):
        x = times(batch)
        torch.testing.assert_close(study(x), model(x), rtol=1e-5, atol=1e-5)
    results = {}
    options = [(8, 8), (8, 16), (16, 16)]
    for w, a in options:
        q, count = trial(w, a, study.ranges)
        row = dict(
            weights=w,
            activations=a,
            kernel_elements=count,
            validation=evaluate(q, images[:5000], labels[:5000], amp=False),
        )
        results[f"w{w}a{a}"] = row
        print(row, flush=True)
    # Fixed precision comparisons. No tuning on the test images.
    images, labels = data(False)
    baseline = evaluate(model, images, labels, amp=False)
    print("FP32 without TF32", baseline, flush=True)
    for w, a in options:
        q, _ = trial(w, a, study.ranges)
        row = results[f"w{w}a{a}"]
        row["test"] = evaluate(q, images, labels, amp=False)
        print(row, flush=True)
    write_json(
        ROOT / "precision.json",
        dict(
            fp32=baseline,
            method="FP32 simulation, symmetric per-output-channel kernel quantization, per-tensor affine activations. FP32 tanh, delays, biases, accumulators. Ranges from 1024 training images.",
            results=results,
        ),
    )


if __name__ == "__main__":
    run()
