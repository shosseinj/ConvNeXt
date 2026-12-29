# Time-to-first-spike ConvNeXt experiments

[Read the CIFAR-10 ablation notes](TTFS_CIFAR10_ABLATION_SUMMARY.md) · [Inspect spike counts](evaluate_sparsity_synops.py) · [Discrete-time implementation](https://github.com/shosseinj/SNN-only-Convnext)

## CIFAR-10 reference run

The [ablation log](TTFS_CIFAR10_ABLATION_SUMMARY.md) records 94.40% validation accuracy at epoch 234. The selected model scored approximately 93.83% on the test set and 94.17% with horizontal-flip test-time augmentation.

| Choice | Reference configuration |
| --- | --- |
| Input | 32 × 32 images with a stride-one stem |
| Residual connection | Keep the earlier of the two spike times |
| Normalisation | Score LayerNorm inside the network and final score normalisation |

The [training script](train_continuous_ttfs_cifar10_32x32_stem1.py) uses continuous spike times. The [test-time evaluation](evaluate_ttfs_cifar10_tta.py) separates prediction from augmentation. The operation counts in [the sparsity script](evaluate_sparsity_synops.py) estimate computational work. Energy per image still requires a device measurement.

## Training options

The current code contains CIFAR-oriented experiments with configurable stage dimensions, depths, TTFS normalization, temporal delays, data augmentation, EMA, and regularization. Several scripts are dedicated to ablation studies and evaluation of sparse/event-driven computation.

Relevant files include:

- `train_continuous_ttfs_cifar10_32x32_stem1.py` — main TTFS training path
- `TTFS_CIFAR10_ABLATION_SUMMARY.md` — ablation notes and summaries
- `evaluate_sparsity_synops.py` — spike activity and approximate SynOps analysis
- `evaluate_ttfs_cifar10_tta.py` — evaluation utilities
- `Evaluation/` and result directories — experiment outputs

## Example Training

A typical experiment configures the temporal form of depthwise convolution, downsampling, pointwise layers, residual behavior, stage delays, and the TTFS normalization strategy. Exact commands used for individual runs are kept in the repository for reproducibility.

## Metrics

The evaluation code is designed to inspect both conventional prediction quality and temporal-computation characteristics. Approximate SynOps are used as a computational proxy and should not be interpreted as direct hardware energy measurements.

## Upstream Attribution

The repository retains training utilities and backbone code derived from Meta's [ConvNeXt](https://github.com/facebookresearch/ConvNeXt) implementation. The work here concerns TTFS adaptations and experiments built on that baseline, not authorship of the original ConvNeXt architecture.


## Installation

No pinned environment is supplied. Install a PyTorch build appropriate for the machine, followed by torchvision, timm, and the scientific dependencies imported by the selected script:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision timm numpy
python train_continuous_ttfs_cifar10_32x32_stem1.py --help
```

## Running a local experiment

Choose one training entry point and keep its dataset, dimensions, depths, temporal range, delay configuration, normalization mode, seed, and output directory fixed when comparing an ablation. Evaluation scripts consume the resulting checkpoints and write separate summaries. Do not compare metrics across result directories unless their configuration files establish the same protocol.
