# Experiment Report: cifar10_variant_d_seed42

## Experiment Information

| Field | Value |
|---|---|
| Experiment Name | cifar10_variant_d_seed42 |
| Date Time | 2026-12-28T02:46:18-06:00 |
| Output Directory | /home/sharif/Music/ConvNeXt/results/cifar10/variant_d/seed_42 |
| Notes | unknown |
| Seed | 42 |
| Status | paused |
| Updated At | 2026-12-28T03:08:22-06:00 |

## Dataset

| Field | Value |
|---|---|
| Dataset Name | CIFAR-10 |
| Number Of Classes | 10 |
| Input Resolution | [32,32] |
| Train Sample Count | 45000 |
| Validation Sample Count | 5000 |
| Test Sample Count | 10000 |
| Preprocessing | augmentation, ToTensor/RandomErasing, optional Mixup/CutMix, then continuous TTFS encoding |
| Augmentation | training: RandomCrop(32,padding=4), RandomHorizontalFlip, RandAugment(enabled=True,ops=2,magnitude=5), RandomErasing(p=0.0), Mixup(alpha=0.0), CutMix(alpha=0.0); validation/test: ToTensor only |

## Architecture

| Field | Value |
|---|---|
| Dims | [64,128,256,384] |
| Depths | [0,2,2,1] |
| Parameter Count | 3779344 |
| Stem Kernel | 3 |
| Stem Stride | 1 |
| Stem Padding | 1 |
| Depthwise Kernel Size | 3 |
| Depthwise Mode | ttfs |
| Downsample Kernel | 3 |
| Downsample Stride | 2 |
| Downsample Padding | 1 |
| Downsample Mode | ttfs |
| Residual Operator | min |
| Pw1 Mode | continuous TTFS |
| Pw2 Mode | ttfs |
| Pointwise Weight Parameterization | signed |
| Ttfs Norm Mode | none |
| Final Score Norm | true |
| Spike Dropout | 0.0 |
| Delay Enabled | true |
| Stage Delays | [0.05,0.02,0.01,0.01] |
| Delay Parameterization | max_delay * sigmoid(raw_delay) |
| T Min | 0.0 |
| T Max | 1.0 |

## Training

| Field | Value |
|---|---|
| Epochs | 150 |
| Ttfs Surrogate Slope | 0.05 |
| Teacher Checkpoint | results/cifar10/thirteen_dyt/seed_42/best_checkpoint.pth |
| Distillation Alpha | 0.7 |
| Distillation Temperature | 2.0 |
| Feature Distillation Weight | 0.0 |
| Feature Distillation Blocks | unknown |
| Batch Size | 128 |
| Optimizer | AdamW |
| Learning Rate | 0.0001 |
| Convolution Delay Learning Rate | unknown |
| Delay Regularization Weight | 0.0 |
| Delay Regularization Definition | mean effective bounded D_mid/D_out delay |
| Lr Scheduler | ReduceLROnPlateau(mode=max) |
| Lr Scheduler Patience | 6 |
| Lr Scheduler Factor | 0.5 |
| Minimum Learning Rate | 1e-06 |
| Weight Decay | 0.05 |
| Label Smoothing | 0.0 |
| Head Dropout | 0.1 |
| Mixup Alpha | 0.0 |
| Cutmix Alpha | 0.0 |
| Randaugment | true |
| Randaugment Num Ops | 2 |
| Randaugment Magnitude | 5 |
| Random Erasing | 0.0 |
| Early Stopping Patience | 30 |
| Ema Enabled | false |
| Ema Decay | unknown |
| Pretrained Checkpoint | unknown |
| Ann Pretrained Checkpoint | unknown |
| Pretrained Initialization | unknown |
| Constrained Finetune Initialization | unknown |

## Results

| Field | Value |
|---|---|
| Best Epoch | 24 |
| Best Validation Accuracy | 49.66 |
| Final Train Accuracy | 45.022222222222226 |
| Final Validation Accuracy | 49.66 |
| Test Accuracy | unknown |
| Test Loss | unknown |
| Training Time Seconds | 1322.350295305252 |
| Checkpoint Path | /home/sharif/Music/ConvNeXt/results/cifar10/variant_d/seed_42/best_checkpoint.pth |

## Optional Evaluation Results

| Field | Value |
|---|---|
| Activation Sparsity | unknown |
| Dense Macs Per Sample | unknown |
| Theoretical Synops Per Sample | unknown |
