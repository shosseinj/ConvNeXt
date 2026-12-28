# Experiment Report: cifar10_fully_ttfs_no_layernorm_recovery_seed42

## Experiment Information

| Field | Value |
|---|---|
| Experiment Name | cifar10_fully_ttfs_no_layernorm_recovery_seed42 |
| Date Time | 2026-11-04T05:44:38-06:00 |
| Output Directory | /home/sharif/Music/ConvNeXt/results/cifar10/fully_ttfs_no_layernorm_recovery/seed_42 |
| Notes | Ten-epoch full-model recovery from calibrated weights. Label CE + frozen teacher KL + 0.05 raw-time feature loss. No student LayerNorm. |
| Seed | 42 |
| Status | completed |
| Updated At | 2026-11-04T05:59:21-06:00 |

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
| Dims | [96,192,384,768] |
| Depths | [2,2,6,2] |
| Parameter Count | 20846218 |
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
| Final Score Norm | false |
| Spike Dropout | 0.0 |
| Delay Enabled | true |
| Stage Delays | [0.05,0.02,0.01,0.01] |
| Delay Parameterization | max_delay * sigmoid(raw_delay) |
| T Min | 0.0 |
| T Max | 1.0 |

## Training

| Field | Value |
|---|---|
| Epochs | 290 |
| Ttfs Surrogate Slope | 0.05 |
| Teacher Checkpoint | ./best_checkpoint.pth |
| Distillation Alpha | 0.7 |
| Distillation Temperature | 2.0 |
| Feature Distillation Weight | 0.05 |
| Feature Distillation Blocks | stages.2.0,stages.2.1,stages.2.2,stages.2.4 |
| Batch Size | 128 |
| Optimizer | AdamW |
| Learning Rate | 5e-05 |
| Convolution Delay Learning Rate | unknown |
| Delay Regularization Weight | 0.0 |
| Delay Regularization Definition | mean effective bounded D_mid/D_out delay |
| Lr Scheduler | ReduceLROnPlateau(mode=max) |
| Lr Scheduler Patience | 8 |
| Lr Scheduler Factor | 0.7 |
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
| Early Stopping Patience | 10 |
| Ema Enabled | false |
| Ema Decay | unknown |
| Pretrained Checkpoint | unknown |
| Ann Pretrained Checkpoint | unknown |
| Pretrained Initialization | {"initialization_type":"ttfs_remove_layernorm","source_state":"model","transferred_parameter_keys":133,"excluded_source_keys":["final_norm.bias","final_norm.weight","stages.0.0.norm.bias","stages.0.0.norm.weight","stages.0.1.norm.bias","stages.0.1.norm.weight","stages.1.0.norm.bias","stages.1.0.norm.weight","stages.1.1.norm.bias","stages.1.1.norm.weight","stages.2.0.norm.bias","stages.2.0.norm.weight","stages.2.1.norm.bias","stages.2.1.norm.weight","stages.2.2.norm.bias","stages.2.2.norm.weight","stages.2.3.norm.bias","stages.2.3.norm.weight","stages.2.4.norm.bias","stages.2.4.norm.weight","stages.2.5.norm.bias","stages.2.5.norm.weight","stages.3.0.norm.bias","stages.3.0.norm.weight","stages.3.1.norm.bias","stages.3.1.norm.weight"],"missing_keys":[],"unexpected_keys":[],"source_checkpoint":"/home/sharif/Music/ConvNeXt/best_checkpoint.pth"} |
| Constrained Finetune Initialization | unknown |

## Results

| Field | Value |
|---|---|
| Best Epoch | 284 |
| Best Validation Accuracy | 85.76 |
| Final Train Accuracy | 86.49333333333334 |
| Final Validation Accuracy | 85.36 |
| Test Accuracy | 84.8 |
| Test Loss | 0.5202905735015869 |
| Training Time Seconds | 883.2767498493195 |
| Checkpoint Path | /home/sharif/Music/ConvNeXt/results/cifar10/fully_ttfs_no_layernorm_recovery/seed_42/best_checkpoint.pth |
| Delay Regularization Weight | 0.0 |
| Final Effective Delays | {"definition":"mean effective bounded D_mid/D_out delay","overall_mean":0.1371118426322937,"per_stage":[{"stage":0,"mid":0.22217725217342377,"out":0.221530482172966},{"stage":1,"mid":0.1651449277997017,"out":0.1645788922905922},{"stage":2,"mid":0.13110172003507614,"out":0.13012633472681046},{"stage":3,"mid":0.12876106053590775,"out":0.12906911224126816}]} |

## Optional Evaluation Results

| Field | Value |
|---|---|
| Activation Sparsity | unknown |
| Dense Macs Per Sample | unknown |
| Theoretical Synops Per Sample | unknown |
