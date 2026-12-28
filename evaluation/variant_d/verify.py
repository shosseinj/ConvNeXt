"""Recheck the pilot selected on validation and evaluate it on CIFAR-10 test."""
import json
from pathlib import Path
import torch
from torchvision.datasets import CIFAR10
from calibrate_no_layernorm import validation_accuracy
from evaluate_ttfs_cifar10_tta import build_model
from .compare import DEVICE, batches
from .recover import OUT


def main():
    paths = sorted(OUT.glob('pilot_*.pth'))
    assert len(paths) == 4
    candidates = []
    for path in paths:
        checkpoint = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
        candidates.append((checkpoint['best_val_accuracy'], -checkpoint['pilot']['parameters'],path))
    # Use validation accuracy, breaking ties in favor of fewer parameters.
    expected, _, path = max(candidates)
    print('Selected', path, expected, flush=True)
    checkpoint = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    model, _ = build_model(checkpoint)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.to(DEVICE).eval()
    dataset = CIFAR10('dataset/_canonical', train=True, download=False)
    ids = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(42))[:5000]
    val = validation_accuracy(model, batches(dataset,ids,128),DEVICE,0.,1.)
    print('Full model validation',val,flush=True)
    if abs(val['accuracy'] - expected) > .05:
        raise ValueError('Validation did not reproduce from RGB')
    test = CIFAR10('dataset/_canonical', train=False, download=False)
    final = validation_accuracy(model,batches(test,torch.arange(len(test)),128),DEVICE,0.,1.)
    result = dict(path=str(path), selection='highest validation accuracy among four pilots',
                  validation=val, test=final, tta=False, amp=True, pilot=checkpoint['pilot'])
    print(json.dumps(result,indent=2))
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
