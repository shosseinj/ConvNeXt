"""Simulate fixed-point time inference for a folded shallow TTFS checkpoint.

q = 255 * (1 - t), so the earliest spike wins a max comparison, silence is
zero and the input is raw uint8 RGB. Each layer stores signed INT8 kernels,
one fixed-point multiplier and one fixed-point offset per output channel.
Use wide integers for the multiply and shift after the dot product.
"""

import torch
import torch.nn.functional as F

SHIFT = 20
SCALE = 1 << SHIFT


def pack_layer(layer, head=False):
    w = layer.weight.detach().cpu().double()
    scale = w.flatten(1).abs().amax(1).clamp_min(1e-10) / 127
    kernel = (w / scale.view(-1, *([1] * (w.ndim - 1)))).round().clamp(-127, 127).to(torch.int8)
    multiplier = (scale * SCALE).round()
    # The classifier acts on the sum of 16 positive early-spike codes.
    offset = (layer.bias.detach().cpu().double() * SCALE * 255 * (16 if head else -1)).round()
    for item in (multiplier, offset):
        assert item.abs().max() < 2**31
    bound = kernel.to(torch.int64).flatten(1).abs().sum(1) * 255 * (16 if head else 1)
    assert bound.max() < 2**31 and (bound.double() * multiplier + offset.abs()).max() < 2**63
    return dict(kernel=kernel.contiguous(), multiplier=multiplier.int(), offset=offset.int())


def pack(model, config):
    layers = {}
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Conv2d):
            layers[name] = pack_layer(m)
    layers["head"] = pack_layer(model.head, True)
    size = sum(t.numel() * t.element_size() for layer in layers.values() for t in layer.values())
    return dict(
        layers=layers,
        depths=config["depths"],
        dims=config["dims"],
        expansion=config["expansion"],
        shift=SHIFT,
        payload_bytes=size,
        encoding="q=round(255*(1-t)); input=uint8 RGB; silence=0",
    )


def conv_accum(x, w, stride, groups):
    # Simulate integer dot products with exact-valued FP32 chunks. At most
    # 512 terms per chunk keeps all sums below 2**24. No AMP or TF32.
    _, c, k, _ = w.shape
    part = 512 // (k * k)
    if c <= part:
        return F.conv2d(x, w, stride=stride, padding=k // 2, groups=groups).round().int()
    assert groups == 1
    return sum(
        F.conv2d(a, b, stride=stride, padding=k // 2).round().int()
        for a, b in zip(x.split(part, 1), w.split(part, 1))
    )


class Simulator:
    def __init__(self, packed, device="cuda"):
        assert packed["shift"] == SHIFT
        self.depths = packed["depths"]
        self.params = {
            name: (
                p["kernel"].to(device).float(),
                p["multiplier"].to(device).long(),
                p["offset"].to(device).long(),
            )
            for name, p in packed["layers"].items()
        }

    def spike(self, x, name, stride=1, dw=False):
        w, m, b = self.params[name + ".conv"]
        acc = conv_accum(x, w, stride, x.shape[1] if dw else 1)
        raw = acc * m[None, :, None, None] + b[None, :, None, None]
        return ((raw + SCALE // 2) >> SHIFT).clamp_(0, 255).float()

    @torch.inference_mode()
    def __call__(self, rgb):
        assert rgb.dtype == torch.uint8
        q = rgb.permute(0, 3, 1, 2).float()
        for i, d in enumerate(self.depths):
            q = self.spike(q, f"stages.{i}.0", stride=2 if i else 1)
            for block in range(1, d + 1):
                y = q
                for j in range(3):
                    y = self.spike(y, f"stages.{i}.{block}.branch.{j}", dw=j == 0)
                q = torch.maximum(q, y)
        w, m, b = self.params["head"]
        # Each pixel dot product has <=256 terms. Sum 16 results as integers.
        assert w.shape[1] <= 512 and q.shape[-2:] == (4, 4)
        scores = F.linear(q.permute(0, 2, 3, 1), w).round().int().sum((1, 2)) * m + b
        return scores


@torch.inference_mode()
def accuracy(packed, images, labels):
    net = Simulator(packed)
    scores = torch.cat([net(x) for x in images.split(128)])
    correct = (scores.argmax(1) == labels).sum().item()
    return dict(accuracy=100 * correct / len(labels), correct=correct, samples=len(labels))
