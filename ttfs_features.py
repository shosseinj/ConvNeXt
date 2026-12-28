"""Training feature targets and diagnostics for hard-forward TTFS models."""

import torch
import torch.nn.functional as F


def balanced_feature_loss(raw_times, teacher_times, t_max):
    """Give firing and silent teacher targets equal weight before student clipping."""
    target = teacher_times.detach().float()
    errors = F.smooth_l1_loss(raw_times.float(), target, reduction="none")
    firing = target < t_max
    silent = ~firing
    firing_count, silent_count = firing.sum(), silent.sum()
    firing_loss = (errors * firing).sum() / firing_count.clamp_min(1)
    silent_loss = (errors * silent).sum() / silent_count.clamp_min(1)
    groups = (firing_count > 0).to(errors.dtype) + (silent_count > 0).to(errors.dtype)
    return (firing_loss + silent_loss) / groups.clamp_min(1)


def configure_feature_capture(model, block_names):
    selected = set(block_names)
    available = {name for name, module in model.named_modules() if hasattr(module, "capture_raw_times")}
    if not selected or selected - available:
        raise ValueError(f"Invalid feature-distillation blocks: {sorted(selected - available)}")
    for name in available:
        block = model.get_submodule(name)
        if name in selected and block.pw2_mode != "ttfs":
            raise ValueError("Raw-time feature distillation requires TTFS PW2")
        block.capture_raw_times = name in selected
        block.raw_mid = block.raw_out = None


def clear_feature_capture(model, block_names):
    for name in block_names:
        block = model.get_submodule(name)
        block.raw_mid = block.raw_out = None


def intermediate_feature_loss(student, teacher, block_names):
    losses = []
    for name in block_names:
        block, target = student.get_submodule(name), teacher.get_submodule(name)
        if block.raw_mid is None or block.raw_out is None:
            raise RuntimeError(f"Training features were not captured for {name}")
        losses.extend((
            balanced_feature_loss(block.raw_mid, target.t_mid_spike, block.t_max),
            balanced_feature_loss(block.raw_out, target.t_out_spike, block.t_max),
        ))
    return torch.stack(losses).mean()


@torch.no_grad()
def branch_activity(model, loader, device, t_min, t_max):
    model.eval()
    inputs, counts, handles = {}, {}, []
    for i, stage in enumerate(model.stages):
        for j, block in enumerate(stage):
            name = f"stages.{i}.{j}"
            def capture(module, values, name=name):
                inputs[name] = values[0].detach()
            handles.append(block.register_forward_pre_hook(capture))
            counts[name] = {"wins": 0, "silent": 0, "elements": 0}
    samples = 0
    try:
        for images, _ in loader:
            times = t_min + (1.0 - images.to(device)) * (t_max - t_min)
            model(times)
            samples += len(images)
            for name, count in counts.items():
                block, identity = model.get_submodule(name), inputs[name]
                n, c, h, w = identity.shape
                branch = block.t_out_spike.reshape(n, h, w, c).permute(0, 3, 1, 2)
                count["wins"] += int((branch < identity).sum())
                count["silent"] += int((branch >= t_max).sum())
                count["elements"] += branch.numel()
    finally:
        for handle in handles:
            handle.remove()
    return {
        "samples": samples,
        "blocks": {
            name: {
                "branch_wins_fraction": count["wins"] / count["elements"],
                "silent_fraction": count["silent"] / count["elements"],
            }
            for name, count in counts.items()
        },
    }
