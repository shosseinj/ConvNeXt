"""ConvNeXt-style TTFS using u=t-1 so a silent pixel is zero, including padding."""

import copy
import math
import torch
from torch import nn

WIDTHS = (48, 96, 192, 256)
EXPAND = (2, 3, 4, 4)
LAYOUTS = {"four": (1, 1, 1, 1), "five": (1, 1, 2, 1), "shift": (0, 2, 2, 1), "small": (1, 1, 2, 1)}


def spec(name):
    if name == "small":
        return LAYOUTS[name], (32, 64, 96, 128), (2, 2, 2, 2)
    return LAYOUTS[name], WIDTHS, EXPAND


class TimeConv(nn.Module):
    """u_out = clip(BN(W*u_in) - delay, -1, 0). Earlier times are more negative."""

    def __init__(self, src, dst, k, stride=1, groups=1, deploy=False):
        super().__init__()
        self.conv = nn.Conv2d(src, dst, k, stride, padding=k // 2, groups=groups, bias=deploy)
        self.deploy = deploy
        if not deploy:
            self.norm = nn.BatchNorm2d(dst, bias=False)
            nn.init.constant_(self.norm.weight, 0.235)
            self.raw_delay = nn.Parameter(torch.full((dst,), math.log(0.06 / 0.84)))

    def forward(self, u):
        y = self.conv(u)
        if not self.deploy:
            delay = 0.9 * self.raw_delay.sigmoid()
            y = self.norm(y) - delay.to(y.dtype)[None, :, None, None]
        return y.clamp(-1.0, 0.0)

    @torch.no_grad()
    def fold(self):
        assert not self.training and not self.deploy
        bn = self.norm
        gain = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        self.conv.weight.mul_(gain[:, None, None, None])
        self.conv.bias = nn.Parameter(
            -bn.running_mean * gain - 0.9 * self.raw_delay.sigmoid(), requires_grad=False
        )
        del self.norm, self.raw_delay
        self.deploy = True


class Block(nn.Module):
    def __init__(self, c, e, deploy):
        super().__init__()
        self.branch = nn.Sequential(
            TimeConv(c, c, 3, groups=c, deploy=deploy),
            TimeConv(c, e * c, 1, deploy=deploy),
            TimeConv(e * c, c, 1, deploy=deploy),
        )

    def forward(self, u):
        return torch.minimum(u, self.branch(u))


class SpikeNet(nn.Module):
    """Input is NCHW encoded spike times 1-RGB/255. All hidden layers operate on t-1."""

    def __init__(self, depths, dims=WIDTHS, expansion=EXPAND, deploy=False):
        super().__init__()
        self.stages = nn.ModuleList()
        assert len(depths) == len(dims) == len(expansion) == 4
        channels = 3
        for i, (d, c, e) in enumerate(zip(depths, dims, expansion)):
            self.stages.append(
                nn.Sequential(
                    TimeConv(channels, c, 3, 2 if i else 1, deploy=deploy),
                    *(Block(c, e, deploy) for _ in range(d))
                )
            )
            channels = c
        self.head = nn.Linear(channels, 10)

    def forward(self, t):
        u = t - 1.0
        for stage in self.stages:
            u = stage(u)
        return self.head(-u.mean((2, 3)))

    def folded(self):
        out = copy.deepcopy(self).eval()
        for layer in list(out.modules()):
            if isinstance(layer, TimeConv):
                layer.fold()
        return out


def encode(rgb):
    return 1.0 - rgb.permute(0, 3, 1, 2).float() / 255.0


@torch.no_grad()
def cost(model):
    """Dense MAC and largest individual tensor. A streaming engine may tile the latter."""
    records = []

    def profile(layer, inputs, output):
        records.append(
            dict(elements=output.numel(), macs=layer.weight.numel() * math.prod(output.shape[2:]))
        )

    hooks = [
        m.register_forward_hook(profile)
        for m in model.modules()
        if isinstance(m, (nn.Conv2d, nn.Linear))
    ]
    try:
        model.eval()(torch.ones(1, 3, 32, 32, device=next(model.parameters()).device))
    finally:
        for h in hooks:
            h.remove()
    return dict(
        macs=sum(r["macs"] for r in records),
        largest_tensor=max(r["elements"] for r in records),
        parameters=sum(p.numel() for p in model.parameters()),
        layers=len(records),
    )


if __name__ == "__main__":
    torch.manual_seed(42)
    for name, d in LAYOUTS.items():
        model = SpikeNet(*spec(name))
        x = torch.rand(12, 3, 32, 32)
        model(x).square().mean().backward()
        delays = [p for k, p in model.named_parameters() if "raw_delay" in k]
        assert len(delays) == 4 + 3 * sum(d) and all(
            p.grad.isfinite().all() and p.grad.abs().max() > 0 for p in delays
        )
        model.eval()
        folded = model.folded()
        torch.testing.assert_close(folded(x), model(x), atol=2e-6, rtol=2e-6)
        print(name, d, cost(folded), sum(p.numel() for p in model.parameters()))
