# W167 for CIFAR-10

From the repository root, run `python -m models.w167.validate` for a CPU check
with synthetic inputs, a temporary save and strict reload, and size reporting.
It does not load data, fit DyT, update weights, or save a trained checkpoint.

```python
import torch
from models.w167 import convnext_w167, w167_args
from train_continuous_ttfs_cifar10_32x32_stem1 import encode

model = convnext_w167().eval()
rgb = torch.rand(2, 3, 32, 32)  # FP32 RGB in [0, 1]
with torch.inference_mode():
    logits = model(encode(rgb, w167_args()))
```

Importing `models.w167` also registers `convnext_w167` with timm. The preset
passes depths (0, 1, 2, 2) directly to the project builder.
Stage 0 is an identity after the dense stem.
The 64-to-64 transition still halves the spatial resolution.

## Inference and storage

- Input spike times are `1 - rgb`. Each block applies depthwise TTFS, converts
  times to scores for DyT and back, applies both signed TTFS pointwise layers,
  and takes the minimum with the input times. The head averages the final 4×4
  times, negates them, applies final DyT, then projects to ten logits.
- The six DyT units start at alpha 0.5, weight 1 and bias 0, without calibration.
  The 18 raw delays use normalized time units. Each starts at
  `logit(stage_delay / 0.9)` and the forward pass uses `0.9 * sigmoid(raw)`.
  The stage schedule is (0.05, 0.02, 0.01, 0.01). Stage 0 has no delay tensor.
- All 503,184 parameters are preserved. The stem, DyT and classifier biases
  affect inference. TTFS projections omit `*.conv.bias`, `*.pw1.bias` and
  `*.pw2.bias`, and the minimum residual bypasses `*.gamma`. These 3,392
  entries remain registered for compatibility, leaving 499,792 used by the
  forward equations. The FP32 parameter payload is 2,012,736 bytes, excluding
  serialization overhead, activations and optimizer state.
