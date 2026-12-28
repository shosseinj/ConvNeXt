# CIFAR-10 depth comparison

The screen uses one seed (42), one 45,000/5,000 train/validation split and five
epochs per candidate. All architectures retain the 96-channel stem, the two
192-channel blocks at 16×16, signed TTFS operators, 4× expansion and DyT.
The screen starts by projecting the same nine-block teacher onto each layout.
The initial layers through downsampling to 8×8 stay frozen during screening.

The two six-block layouts have the same widths and parameter count. In the
0/2/4/0 layout the last stage still downsamples to 4×4 but has no residual block.
The other layouts trade width for depth to stay below four million parameters.
Differences between those models also reflect the different channel widths.

## Run

From the repository root, use a fresh output directory and the same environment
and teacher checkpoint as the compact runs. The cache step uses the training
partition of the canonical CIFAR-10 data and needs about 13.4 GiB temporarily.

```bash
export OMP_NUM_THREADS=2
python -m evaluation.compact_ttfs.cache 0 1 2
python -m evaluation.depth_ttfs.screen
python -m evaluation.depth_ttfs.finish refine --epochs 14
python -m evaluation.depth_ttfs.finish verify
python -m evaluation.depth_ttfs.latency
```

The cache files under `results/cifar10/compact_ttfs/seed_42/cache` are disposable
after the screen. Results are in `results/cifar10/depth_ttfs/seed_42`.

- `comparison.json` records the best validation score for each five-epoch trial.
  The highest-scoring changed layout advances to full fine-tuning.
- `refined/best.pth` contains the evaluated exponential moving average weights
  and metadata. It supports strict inference reload. Optimizer state is omitted.
- `summary.json` records a validation recheck from RGB and the selected
  checkpoint's FP32 score on 10,000 test images without test-time augmentation.
- `latency.json` compares the previously refined six-block model and the selected
  candidate at batch size one. This measures local PyTorch on GPU only.

The earlier full six-block run used ten epochs, different learning rates and no
weight averaging. Use the matched five-epoch trial scores for the controlled
comparison and the final scores to compare the resulting checkpoints.
