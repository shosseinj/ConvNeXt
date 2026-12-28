"""Shorten the 9-block DyT model. Screen on validation only, with a frozen prefix."""
import json
from pathlib import Path
import time

import torch
from torch import nn
from torchvision.datasets import CIFAR10

from evaluate_ttfs_cifar10_tta import build_model, encode
from models.convnext import configure_ttfs_surrogate
from prepare_fpga_compression import compact_checkpoint, model_cost
from train_continuous_ttfs_cifar10_32x32_stem1 import distillation_kl_loss

OUT = Path("results/cifar10/variant_d_alternatives/seed_42")
SOURCE = Path("results/cifar10/fpga_block_recovery/seed_42/best_checkpoint.pth")
BS = 256


@torch.no_grad()
def cache(model):
    # All candidates share the same prefix through stages.2.1.
    dataset = CIFAR10('dataset/_canonical', train=True, download=False)
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(42))
    labels = torch.tensor(dataset.targets)[indices].cuda()
    features = torch.empty((len(indices), 384, 8, 8), device='cuda', dtype=torch.float16)
    targets = torch.empty((len(indices), 10), device='cuda')
    handle = model.stages[2][1].register_forward_hook(lambda m, x, y: captured.append(y))
    images = torch.from_numpy(dataset.data)
    for start in range(0, len(indices), 128):
        part = slice(start, start + 128)
        captured = []
        rgb = images[indices[part]].permute(0, 3, 1, 2).contiguous().cuda().float()/255
        with torch.autocast('cuda'):
            targets[part] = model(encode(rgb, 0., 1.))
        features[part] = captured[0]
    handle.remove()
    print('Parent validation', (targets[:5000].argmax(1)==labels[:5000]).sum().item()/50)
    return features, targets, labels


def forward_tail(model, x):
    for block in list(model.stages[2])[2:]:
        x = block(x)
    x = model.stages[3](model.downsample_layers[3](x))
    return model.head(model.head_dropout(model.final_norm(-x.mean((-1, -2)))))


def screen(source, tensors, keep2, keep3, epochs):
    features, targets, labels = tensors
    model, _ = build_model(source)
    model.load_state_dict(source['model'], strict=True)
    for stage, keep in ((2,keep2),(3,keep3)):
        for j in range(len(model.stages[stage])):
            if j not in keep:
                model.stages[stage][j] = nn.Identity()
    checkpoint, model = compact_checkpoint(model, source)
    model.cuda()
    model.head_dropout.p = 0.1
    configure_ttfs_surrogate(model, 0.05)
    for i in range(3):
        model.downsample_layers[i].requires_grad_(False)
        model.stages[i][:2].requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.00006, weight_decay=.05)
    scaler = torch.amp.GradScaler("cuda")
    cost = model_cost(model)
    best = -1
    for epoch in range(epochs+1):
        start = time.monotonic()
        if epoch:
            model.train()
            for index in (torch.randperm(45000, device='cuda')+5000).split(BS):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda'):
                    pred = forward_tail(model, features[index])
                    loss = .3*nn.functional.cross_entropy(pred,labels[index]) + .7*distillation_kl_loss(pred, targets[index], 2.)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite loss')
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(),5.)
                scaler.step(opt)
                scaler.update()
        model.eval()
        with torch.inference_mode(), torch.autocast('cuda'):
            val = torch.cat([forward_tail(model,b) for b in features[:5000].split(128)])
            assert torch.isfinite(val).all()
            acc = (val.argmax(1)==labels[:5000]).sum().item()/50
        row = dict(depths=cost['stage_depths'], parameters=cost['parameters'], macs=cost['dense_macs_per_image'],
                   keep2=keep2, keep3=keep3, epoch=epoch, val_accuracy=acc, seconds=round(time.monotonic()-start,2))
        print(json.dumps(row))
        if acc>best:
            best=acc
            meta = dict(parent=str(SOURCE), batch_size=BS, split_seed=42, val_size=5000, teacher='parent',
                        frozen_through='stages.2.1', augmentation='none', lr=0.00006, **row)
            record = dict(model=model.state_dict(), architecture=checkpoint['architecture'],
                          args=dict(dataset='cifar10', t_min=0.,t_max=1.,head_dropout=.1,
                                    dims=checkpoint['architecture']['dims'], depths=cost['stage_depths']),
                          pilot=meta, best_val_accuracy=best, epoch=epoch)
            torch.save(record,OUT / f'pilot_{len(keep2)}_{len(keep3)}.pth')


if __name__ == '__main__':
    torch.manual_seed(42)
    OUT.mkdir(parents=True,exist_ok=True)
    source=torch.load(SOURCE,map_location='cpu',weights_only=True,mmap=True)
    assert source['args']['split_seed']==42 and source['args']['val_size']==5000
    teacher,_=build_model(source)
    teacher.load_state_dict(source['model'],strict=True)
    tensors=cache(teacher.cuda().requires_grad_(False).eval())
    del teacher
    for k2,k3 in [([0,1,3,4],[0,1]),([0,1,3,4],[1]),([0,1,4],[1]),([0,1],[1])]:
        screen(source,tensors,k2,k3,2)
