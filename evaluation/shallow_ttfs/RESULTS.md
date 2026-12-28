# CIFAR-10 TTFS results for Zynq

**The eight-block model reached 92.22% test accuracy.** The previous checkpoint scored 90.89%. Both use a single forward pass on each of the 10,000 official test images. Epoch 31 of the 32-epoch continuation achieved 92.48% validation. The continuation began with saved EMA weights and a fresh AdamW optimizer. A process interruption after epoch 28 was recovered from the complete continuation state.

| Depths | Widths | Inference parameters | MACs/image | FP32 test | 8-bit simulation | Packed payload | GPU median |
|---|---|---:|---:|---:|---:|---:|---:|
| 0/2/4/2 | 96/192/224/208 | 3,907,123 | 342,897,184 | 92.22% | 92.01%¹ | 4,032,764 B | 2.517 ms |
| 1/1/1/1 | 48/96/192/256 | 1,546,586 | 81,308,160 | 90.60% | 90.60% | 1,574,320 B | 0.593 ms |
| 1/1/2/1 | 48/96/192/256 | 1,844,378 | 100,293,120 | 91.17% | 91.20% | 1,880,176 B | 0.641 ms |
| 0/2/2/1 | 48/96/192/256 | 1,891,178 | 104,790,528 | 90.52% | 90.54% | 1,928,992 B | 0.639 ms |
| 1/1/2/1 | 32/64/96/128 | 351,946 | 25,640,192 | 88.05% | 88.14% | 365,904 B | 0.406 ms |

¹ The eight-block result simulates quantized kernels and activations with floating-point DyT, offsets and accumulation. It clears the target by one correct classification. Keeping activations at 16 bits with 8-bit kernels reached 92.15%. Only the shallow rows simulate fixed-point spike-time inference, including integer rescaling. Shallow counts refer to the folded inference model. Their training counts are 1,550,538, 1,849,482, 1,896,570 and 353,930 respectively. Storage excludes serialization overhead. Timings are batch-one FP32 PyTorch on an RTX 3060, 200 runs after warm-up.

## Design choices

* **Accuracy above 92%.** Keep the eight-block model. Budget for external memory on smaller Zynq devices. Verify fixed-point DyT and accumulation before claiming this accuracy in programmable logic.
* **Lower compute.** The wider 1/1/2/1 model saved 70.8% of the MACs of the eight-block model and reached 91.20% in the fixed-point simulation. Moving the first block to 16×16 reduced peak live map storage from 192 to 120 KiB but increased MACs by 4.5% and lost 0.66 percentage points in the simulation. These are single-seed comparisons.
* **On-chip storage.** On an illustrative Zynq-7020, [AMD DS190, table 1](https://docs.amd.com/api/khub/documents/juMnxca71Tf2gfjmNyjM8A/content#page=3) lists 140 blocks of 36 Kb and 220 DSP slices. Assuming 4 KiB usable per block, the smaller 1/1/2/1 model needs 365,904 bytes of coefficients plus 131,072 bytes of live maps. Ideal packing takes 122 blocks. This leaves 18 for other buffers and overhead. Banking or throughput requirements could exceed that margin. No synthesis, power estimate or board timing has been performed. The exact Zynq part is unspecified.

The three wider shallow runs used matching training and widths. The eight-block model used pre-trained weights and a different TTFS formulation, so the accuracy gap cannot be attributed to depth alone. See [inference and evaluation instructions](README.md).

## Artifacts

* [Eight-block FP32 checkpoint](../../results/cifar10/strong_ttfs/seed_42/student/best.pth) and [mixed-precision package](../../results/cifar10/strong_ttfs/seed_42/student/mixed_w8.pth)
* [Precision evaluation](../../results/cifar10/strong_ttfs/seed_42/precision.json) and [shallow model test results and latency](../../results/cifar10/shallow_ttfs/seed_42/summary.json)
* [Resource estimates](../../results/cifar10/shallow_ttfs/seed_42/budget.json) and per-layer CSVs for [1/1/1/1](../../results/cifar10/shallow_ttfs/seed_42/four/layers.csv), [1/1/2/1](../../results/cifar10/shallow_ttfs/seed_42/five/layers.csv), [0/2/2/1](../../results/cifar10/shallow_ttfs/seed_42/shift/layers.csv), and [narrow 1/1/2/1](../../results/cifar10/shallow_ttfs/seed_42/small/layers.csv)
