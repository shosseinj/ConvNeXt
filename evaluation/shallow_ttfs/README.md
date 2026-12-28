# CIFAR-10 TTFS candidates for Zynq

Run modules from the project root. Data is the local canonical CIFAR-10 dataset. All runs reserve the first 5,000 training indices of the PyTorch seed-42 permutation for validation. No test images enter training, quantization calibration or checkpoint selection. The frozen CNN teacher serves only as a distillation target. All candidates use TTFS inference with signed kernels and earliest-spike residuals.

## Eight blocks

The continued model retains the project's DyT, delay conventions, stem and architecture. The initial weights are from `depth_ttfs/seed_42/refined/best.pth`. That checkpoint omitted optimizer state. The continuation initializes AdamW and uses CutMix with area-weighted labels, reflection crop, random flip, color jitter, cutout, two teacher views, EMA, and a 32-epoch cosine schedule. The last eight epochs reduce augmentation. `last.pth` holds the continuation state and `best.pth` holds the EMA validation winner.

The standard checkpoint and a separate mixed-precision simulation package are under `results/cifar10/strong_ttfs/seed_42/student`. The latter stores signed 8-bit kernels and FP32 channel scales. Training images 5,000 through 6,023 of the shuffled partition order set activation ranges. The simulation quantizes and dequantizes features, with FP32 accumulation, tanh, thresholds and other parameters. No FPGA implementation or timing closure is implied.

```python
from evaluation.strong_ttfs.pack import restore
from evaluation.compact_ttfs.finish import data, evaluate
images, labels = data(True)
mixed = restore(bits=16)  # or 8 for 8-bit activation simulation
print(evaluate(mixed, images[:5000], labels[:5000], amp=False))
```

## Four and five blocks

These are a separate family of continuous spike-time models. Comparisons among the three wider shallow runs isolate depth placement. Comparing them to the eight-block continuation also changes initialization, training, normalization, widths and expansion ratios.

* Input time is `t = 1 - RGB/255`. Layers store `u = t - 1`. No spike is zero in this representation, including at the padded border.
* Each 3×3 transition and each depthwise or pointwise layer uses `u' = clip(BN(W*u) - 0.9 sigmoid(d), -1, 0)`. The first transition has stride one, the other three stride two. The learned bounded delay is per output channel. Both lower and upper time limits apply in this variant.
* A block applies 3×3 depthwise, 1×1 expansion, 1×1 projection, then takes the earlier spike with `minimum(input, branch)`. The head reads the negative global mean of the shifted times.
* Inference folds training normalization and delay into the signed kernel and a constant offset per output channel. The resulting offset includes running-mean correction. It is not a raw delay. This architecture needs its own loader.
* The 8-bit simulator uses `q = round(255 (1 - t))`, so the input is raw RGB, padding is zero and residual merging uses maximum. Signed INT8 kernels, 32-bit multipliers and offsets, an integer dot product, wide rescaling and a 20-bit shift implement the time mapping. The simulator uses bounded FP32 chunks for the dot products and integer arithmetic for rescaling. The head computes integer scores proportional to logits. Use argmax directly.

```python
from evaluation.shallow_ttfs.train import ROOT, data, evaluate
from evaluation.shallow_ttfs.verify import read
from evaluation.shallow_ttfs.model import SpikeNet
from evaluation.shallow_ttfs.quantize import accuracy
folder = ROOT / "small"  # also four, five, shift
ck = read(folder / "folded.pth")
model = SpikeNet(**ck["architecture"], deploy=True)
model.load_state_dict(ck["model"], strict=True)
images, labels = data(True)
print(evaluate(model.eval().cuda(), images[:5000], labels[:5000]))
print(accuracy(read(folder / "int8.pth"), images[:5000], labels[:5000]))
```

## Resource interpretation

Each candidate's `layers.csv` lists dense MACs and map storage per layer. The peak map estimate retains input and output and the residual when distinct. It assumes buffer reuse and 8-bit maps. It excludes banking, port conflicts, padding overhead, line buffers, accumulators, control, I/O and alignment. The aggregated 4 KiB block count assumes an illustrative 32-bit data path per 36 Kb RAM with parity bits unused. Actual memory mapping requires synthesis. The compute-only example assumes 128 useful MACs every cycle at 100 MHz. It excludes transfers, idle lanes, requantization, comparisons and non-convolution operations. The timing benchmark uses 200 synchronized single-image FP32 GPU calls after 40 warmups, pre-encoded input and no augmentation.

## Reproduction in a fresh output tree

The training programs protect existing results by refusing to initialize completed run directories. Preserve the parent checkpoint and use fresh output roots when repeating these commands. On interruption of the eight-block run use `python -m evaluation.strong_ttfs.train --resume` in the same tree.

```bash
export OMP_NUM_THREADS=2
python -m evaluation.strong_ttfs.teacher
python -m evaluation.strong_ttfs.train
python -m evaluation.strong_ttfs.train --test
python -m evaluation.strong_ttfs.precision
python -m evaluation.strong_ttfs.pack
python -m evaluation.shallow_ttfs.model
python -m evaluation.shallow_ttfs.train five four shift small
python -m evaluation.shallow_ttfs.budget
python -m evaluation.shallow_ttfs.verify
```
