"""Run CPU checks and report W167 storage without starting a training run."""

import io
import tempfile
from pathlib import Path

import torch

from evaluate_ttfs_cifar10_tta import build_model
from models.convnext import ContinuousTTFSConv2d, DynamicTanh
from train_continuous_ttfs_cifar10_32x32_stem1 import (
    architecture_metadata, build_optimizer, encode,
)
from . import convnext_w167, load_spec, w167_args


def validate_state(snapshot, spec):
    if snapshot["architecture"] != spec["architecture"]:
        raise ValueError("Unexpected W167 architecture")
    state, expected = snapshot["model"], spec["model_shapes"]
    if len(state) != 81 or state.keys() != expected.keys():
        raise ValueError(f"Unexpected W167 state keys: {state.keys() ^ expected.keys()}")
    for name, value in state.items():
        if list(value.shape) != expected[name] or value.dtype != torch.float32:
            raise ValueError(f"{name}: unexpected shape {value.shape} or dtype {value.dtype}")
        if not torch.isfinite(value).all():
            raise ValueError(f"{name}: non-finite tensor")
    if sum(t.numel() for t in state.values() if t.ndim in (2, 4)) != 495648:
        raise ValueError("Incorrect convolution/linear weight count")


def check_initialization(model, args):
    if [len(stage) for stage in model.stages] != list(args.depths):
        raise ValueError("Unexpected stage depths")
    sites = {name for name, m in model.named_modules() if isinstance(m, DynamicTanh)}
    if sites != {f"{block}.norm" for block in args.layernorm_blocks} | {"final_norm"}:
        raise ValueError(f"Unexpected DyT sites: {sites}")
    if any(isinstance(m, torch.nn.LayerNorm) for m in model.modules()):
        raise ValueError("Unexpected LayerNorm")
    for block in args.layernorm_blocks:
        dw = model.get_submodule(block).dwconv
        if not isinstance(dw, ContinuousTTFSConv2d) or dw.groups != dw.in_channels:
            raise ValueError(f"{block} is missing depthwise TTFS")

    optimizer = build_optimizer(model, args)
    registered = {id(p) for group in optimizer.param_groups for p in group["params"]}
    delays = {k: p for k, p in model.named_parameters()
              if k.endswith((".D_conv", ".D_mid", ".D_out"))}
    if len(delays) != 18:
        raise ValueError("Expected 18 raw delay tensors")
    for name, raw in delays.items():
        if not raw.requires_grad or id(raw) not in registered:
            raise ValueError(f"{name} is frozen or missing from the optimizer")
        stage = int(name.split(".")[1])
        owner = model.get_submodule(name.rsplit(".", 1)[0])
        if owner.max_delay != 0.9:
            raise ValueError(f"{name}: incorrect maximum delay")
        torch.testing.assert_close(owner.max_delay * raw.sigmoid(),
                                   torch.full_like(raw, model.stage_delays[stage]))


@torch.no_grad()
def main():
    spec, args = load_spec(), w167_args()
    torch.manual_seed(args.seed)
    model = convnext_w167().eval()
    check_initialization(model, args)
    snapshot = {"architecture": architecture_metadata(args), "args": vars(args),
                "model": model.state_dict()}
    validate_state(snapshot, spec)

    inputs = encode(torch.rand(2, 3, 32, 32), args)
    shapes = []
    hooks = [stage.register_forward_hook(
        lambda module, inputs, output: shapes.append(tuple(output.shape)))
        for stage in model.stages]
    try:
        logits = model(inputs)
    finally:
        for hook in hooks:
            hook.remove()
    if shapes != [(2, 32, 32, 32), (2, 64, 16, 16), (2, 64, 8, 8), (2, 128, 4, 4)]:
        raise ValueError(f"Unexpected stage shapes: {shapes}")
    if logits.shape != (2, 10) or not torch.isfinite(logits).all():
        raise ValueError("Invalid W167 logits")

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "smoke.pth"
        torch.save(snapshot, path)
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        validate_state(saved, spec)
        restored, _ = build_model(saved)
        restored.load_state_dict(saved["model"], strict=True)
        after = restored.eval()(inputs)
        torch.testing.assert_close(after, logits, rtol=0, atol=1e-6)

    buffer = io.BytesIO()
    torch.save(snapshot["model"], buffer)
    print("Stage shapes (NCHW):", shapes)
    print("Max logit difference after strict reload:", (after - logits).abs().max().item())
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    print("Requires grad:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    print("FP32 parameter bytes:", sum(p.nbytes for p in model.parameters()))
    print("Serialized state_dict bytes:", buffer.tell())


if __name__ == "__main__":
    main()
