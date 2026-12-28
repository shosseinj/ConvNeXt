"""Fit narrower models to the larger checkpoint using training data."""

import json
import math
import time

import torch
from torch.nn import functional as F
from evaluate_ttfs_cifar10_tta import build_model
from models.w167 import w167_args
from prepare_fpga_compression import model_cost
from train_continuous_ttfs_cifar10_32x32_stem1 import (
    architecture_metadata,
    make_model,
    distillation_kl_loss,
)
from .cache import SOURCE, ROOT, CACHE
from .train import write_json, save

OUT = ROOT / "b6_c256"


def regression(x, y, penalty=0.02):
    # Regularized linear prediction. No free intercept in the TTFS projections.
    xx = x.T @ x
    xx.diagonal().add_(xx.diagonal().mean() * penalty)
    return torch.linalg.solve(xx, x.T @ y).T.contiguous()


def project_block(student, teacher, x, keep):
    teacher(x)
    a = teacher.t_pw1_input_spike
    b = teacher.t_mid_spike
    rank = b.std(0) * teacher.pw2.weight[keep].norm(dim=0)
    hidden = rank.topk(student.pw1.out_features).indices
    for name, p in student.named_parameters():
        src = teacher.get_parameter(name)
        if name in ("pw1.weight", "pw2.weight"):
            continue
        if name in ("D_mid", "pw1.bias"):
            p.copy_(src[hidden])
        elif name == "norm.alpha":
            p.copy_(src)
        else:
            p.copy_(src[keep])
    student.pw1.weight.copy_(regression(a[:, keep], F.linear(a, teacher.pw1.weight[hidden])))
    student(x[:, keep])
    student.pw2.weight.copy_(regression(student.t_mid_spike, F.linear(b, teacher.pw2.weight[keep])))


@torch.no_grad()
def initialize(teacher, model, x):
    # Fit with images from the training partition only.
    for i in range(2):
        model.downsample_layers[i].load_state_dict(teacher.downsample_layers[i].state_dict())
        model.stages[i].load_state_dict(teacher.stages[i].state_dict())
    xs = [x]
    for b in teacher.stages[2]:
        xs.append(b(xs[-1]))
    width = model.downsample_layers[2][0].out_channels
    keep = (xs[0].std((0, 2, 3)) * xs[-1].std((0, 2, 3))).topk(width).indices.sort().values
    for k, p in model.downsample_layers[2].named_parameters():
        p.copy_(teacher.downsample_layers[2].get_parameter(k)[keep])
    # Keep both early blocks. Block 2 was least sensitive in the 9-block ablation.
    mapping = {3: [0, 1, 4], 4: [0, 1, 3, 4], 5: [0, 1, 2, 3, 4]}
    for i, src in enumerate(mapping[len(model.stages[2])]):
        project_block(model.stages[2][i], teacher.stages[2][src], xs[src], keep)
    wide = teacher.downsample_layers[3](xs[-1])
    last = teacher.stages[3][0](wide)
    target = teacher.stages[3][1](last)
    readout = teacher.final_norm(-target.mean((-1, -2)))
    final = (
        (teacher.head.weight.norm(dim=0) * readout.std(0))
        .topk(model.head.in_features)
        .indices.sort()
        .values
    )
    # The TTFS convolution pads with time 1. Its input neighbors are correlated.
    patches = (
        F.unfold(F.pad(xs[-1], (1, 1, 1, 1), value=1.0), 3, stride=2)
        .transpose(1, 2)
        .reshape(-1, 384 * 9)
    )
    down = model.downsample_layers[3][0]
    ref = teacher.downsample_layers[3][0]
    down.D_conv.copy_(ref.D_conv[final])
    down.conv.bias.copy_(ref.conv.bias[final])
    pred = F.linear(patches, ref.conv.weight[final].flatten(1))
    w = regression(patches.view(-1, 384, 9)[:, keep].flatten(1), pred, 0.05)
    down.conv.weight.copy_(w.view_as(down.conv.weight))
    for i, student in enumerate(model.stages[3]):
        src = 2 - len(model.stages[3]) + i
        project_block(student, teacher.stages[3][src], (wide, last)[src], final)
    model.final_norm.alpha.copy_(teacher.final_norm.alpha)
    model.final_norm.weight.copy_(teacher.final_norm.weight[final])
    model.final_norm.bias.copy_(teacher.final_norm.bias[final])
    model.head.weight.copy_(regression(readout[:, final], teacher.head(readout), 0.05))
    model.head.bias.copy_(teacher.head.bias)
    return keep, final


def narrow_model(depths=(0, 2, 3, 1), dims=(96, 192, 256, 256)):
    a = w167_args()
    a.depths = depths
    a.dims = dims
    a.layernorm_blocks = tuple(f"stages.{i}.{j}" for i, n in enumerate(a.depths) for j in range(n))
    model = make_model(a)
    for i in range(3):
        model.downsample_layers[i].requires_grad_(False)
        if i < 2:
            model.stages[i].requires_grad_(False)
    return model, architecture_metadata(a)


def predict(model, x):
    x = model.stages[2](x)
    y = model.stages[3](model.downsample_layers[3](x))
    r = model.final_norm(-y.mean((-1, -2)))
    return model.head(model.head_dropout(r)), x, r


def inputs(i, keep, final):
    data = torch.load(CACHE / f"inputs{i}.pth", weights_only=True, map_location="cpu", mmap=True)
    split = torch.randperm(50000, generator=torch.Generator().manual_seed(42))
    start = 0 if i else 5000
    assert torch.equal(split[5000:], data["indices"][start:])
    x = data["features"].index_select(1, keep.cpu()).cuda()
    return (
        x[start:],
        data["labels"][start:].cuda(),
        data["logits"][start:].cuda(),
        data["pooled"][start:].index_select(1, keep.cpu()).cuda(),
        data["readout"][start:].index_select(1, final.cpu()).cuda(),
    ), (x[:start], data["labels"][:start].cuda())


def main(epochs=16, *, depths=(0, 2, 3, 1), dims=(96, 192, 256, 256), out=OUT):
    torch.manual_seed(42)
    model, arch = narrow_model(depths, dims)
    cost = model_cost(model)
    assert cost["parameters"] < 4_000_000
    print(cost["parameters"], flush=True)
    ckpt = torch.load(SOURCE, map_location="cpu", weights_only=True, mmap=True)
    teacher, _ = build_model(ckpt)
    teacher.load_state_dict(ckpt["model"], strict=True)
    data = torch.load(CACHE / "inputs0.pth", weights_only=True, map_location="cpu", mmap=True)
    keep, final = initialize(
        teacher.cuda().eval(), model.cuda().eval(), data["features"][5000:5768].cuda().float()
    )
    del teacher, ckpt, data
    torch.cuda.empty_cache()
    info = dict(
        dims=arch["dims"],
        depths=arch["depths"],
        parent=str(SOURCE),
        parameters=cost["parameters"],
        macs=cost["dense_macs_per_image"],
        frozen_through="downsample_layers.2",
        seed=42,
        epochs=epochs,
        batch_size=256,
        lr=0.00045,
        views=[0, 1, 2],
        teacher="parent",
        temperature=2.0,
        distillation_alpha=0.8,
        calibration="ridge on 768 training images",
        channels=keep.tolist(),
        final=final.tolist(),
    )
    out.mkdir(exist_ok=False, parents=True)
    write_json(out / "config.json", info)
    groups = []
    for i in info["views"]:
        group, v = inputs(i, keep, final)
        groups.append(group)
        if not i:
            xv, yv = v
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=info["lr"], weight_decay=0.03, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    best = -1
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        model.train()
        train_correct = torch.zeros((), device="cuda")
        rate = info["lr"] * (0.06 + 0.94 * (1 + math.cos(math.pi * (epoch - 1) / epochs)) / 2)
        opt.param_groups[0]["lr"] = rate
        for step, ids in enumerate(torch.randperm(45000, device="cuda").split(info["batch_size"])):
            x, y, t, pooled, readout = groups[(step + epoch - 1) % len(groups)]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                z, mid, r = predict(model, x[ids])
                loss = 0.2 * F.cross_entropy(z, y[ids]) + 0.8 * distillation_kl_loss(z, t[ids], 2.0)
                loss += 0.25 * F.smooth_l1_loss(
                    F.avg_pool2d(mid, 4), pooled[ids]
                ) + 0.2 * F.smooth_l1_loss(r, readout[ids])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(opt)
            scaler.update()
            train_correct += (z.detach().argmax(1) == y[ids]).sum()
        model.eval()
        with torch.no_grad(), torch.autocast("cuda"):
            logits = torch.cat([predict(model, b)[0] for b in xv.split(128)])
            assert logits.isfinite().all()
            acc = (logits.argmax(1) == yv).sum().item() / 50
            row = dict(
                epoch=epoch,
                accuracy=acc,
                train=train_correct.item() / 450,
                loss=F.cross_entropy(logits, yv).item(),
                seconds=round(time.monotonic() - start, 2),
                lr=rate,
            )
        if acc > best:
            save(out / "best.pth", model, arch, info, row)
            best = acc
        print(json.dumps(row), flush=True)
        with (out / "history.jsonl").open("a") as f:
            print(json.dumps(row), file=f)


if __name__ == "__main__":
    main()
