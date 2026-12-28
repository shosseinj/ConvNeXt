"""Pack signed 8-bit kernels and calibration ranges for mixed-precision simulation."""

import json
import torch
from evaluate_ttfs_cifar10_tta import build_model
from evaluation.compact_ttfs.finish import data, evaluate, load, times
from .teacher import ROOT
from .precision import Study

PATH = ROOT / "student/mixed_w8.pth"


def restore(bits=16, path=PATH):
    assert bits in (8, 16)
    ck = torch.load(path, weights_only=True, map_location="cpu")
    state = ck.pop("storage")
    for key, scale in ck["kernel_scales"].items():
        state[key] = state[key].float() * scale
    ck["model"] = state
    model, _ = build_model(ck)
    model.load_state_dict(state, strict=True)
    net = Study(model.eval().cuda())
    net.ranges = {k: v.cuda() for k, v in ck["activation_ranges"].items()}
    net.bits = bits
    return net


@torch.inference_mode()
def run():
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model, c = load(ROOT / "student/best.pth")
    images, labels = data(True)
    study = Study(model)
    for batch in images[5000:6024].split(128):
        study(times(batch))
    storage = {k: t.cpu() for k, t in model.state_dict().items()}
    scales = {}
    for name, layer in model.named_modules():
        if isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear)):
            t = layer.weight
            scale = t.abs().amax(tuple(range(1, t.ndim)), keepdim=True).clamp_min(1e-9) / 127
            key = name + ".weight"
            storage[key] = (t / scale).round().clamp(-127, 127).to(torch.int8).cpu()
            scales[key] = scale.cpu()
    ranges = {k: v.cpu() for k, v in study.ranges.items()}
    size = sum(
        t.numel() * t.element_size() for group in [ranges, scales, storage] for t in group.values()
    )
    torch.save(
        dict(
            architecture=c["architecture"],
            args=c["args"],
            epoch=c["epoch"],
            storage=storage,
            kernel_scales=scales,
            activation_ranges=ranges,
            payload_bytes=size,
            note="Mixed precision reference. Conv/linear weights = INT8 kernel times FP32 channel scale. Other parameters, DyT and accumulation stay FP32. See evaluation.strong_ttfs.precision.Study.",
        ),
        PATH,
    )
    print(PATH, PATH.stat().st_size, size, flush=True)
    for bits in (8, 16):
        net = restore(bits)
        val = evaluate(net, images[:5000], labels[:5000], amp=False)
        expected = json.loads((ROOT / "precision.json").read_text())["results"][f"w8a{bits}"][
            "validation"
        ]
        print(bits, val, flush=True)
        assert val["correct"] == expected["correct"] and abs(val["loss"] - expected["loss"]) < 1e-6


if __name__ == "__main__":
    run()
