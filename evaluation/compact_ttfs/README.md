# Compact CIFAR-10 TTFS runs

The three candidates use the repository's continuous TTFS operators, signed
weights, minimum residual, 4× pointwise expansion, DyT at each block and final
DyT. All counts include the entire student, including frozen weights. The
teacher and feature caches are only used during training.

| Run | Dims | Depths | Parameters |
| --- | --- | --- | ---: |
| b5_c192 | 96,192,384,192 | 0,2,1,2 | 3,886,480 |
| b6_c176 | 96,192,384,176 | 0,2,1,3 | 3,988,017 |
| b6_c256 | 96,192,256,256 | 0,2,3,1 | 3,926,033 |

The source is the pretrained 9-block checkpoint in
`results/cifar10/fpga_block_recovery/seed_42`. The data split uses seed 42,
with 45,000 training and 5,000 validation examples. View 0 stores unaugmented
training and validation data. Views 1 and 2 store training images only, with
a horizontal flip or a random reflected crop and flip, respectively. All
regression fitting and optimizer updates exclude the validation partition.

The first two models use a fixed prefix through block 2.0. The third retains
the input layers through stage 1 and selects 256 output channels from the next
downsampling layer. Ridge regression on 768 training examples initializes the
smaller projections. Three blocks then process 8×8 features before one block
at 4×4. The refinement run updates all layers of the best validation candidate,
using the frozen teacher on the same freshly augmented images.

## Reproduction

Run these commands from the repository root in an environment with PyTorch,
torchvision, timm, the source weights and the canonical CIFAR-10 files.
Use a fresh output directory for a new experiment. Training scripts refuse to
overwrite run directories. The default output root is
`results/cifar10/compact_ttfs/seed_42`. GPU kernels may vary across runs.

```bash
export OMP_NUM_THREADS=2
python -m evaluation.compact_ttfs.cache 0 1 2
python -m evaluation.compact_ttfs.train 192 2 --views 0 1 --epochs 20
python -m evaluation.compact_ttfs.train 176 3 --epochs 24
python -m evaluation.compact_ttfs.narrow
python -m evaluation.compact_ttfs.finish refine --epochs 10
python -m evaluation.compact_ttfs.finish verify
```

The cache needs about 13.4 GiB and can be removed after the first three runs.
Each `best.pth` is a model checkpoint for inference with architecture, weights
and training metadata. It does not contain optimizer state. The final check
selects by best validation accuracy, breaking ties by parameter count. It
strictly reloads the full model, rechecks validation from RGB and tests the
selected model on the official 10,000 images with FP32 and no test-time
augmentation. The results are in `summary.json`.
