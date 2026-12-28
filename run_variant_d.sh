#!/usr/bin/env bash
# CIFAR-10 Variant D with logit distillation from the frozen 13-DyT teacher.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
output_dir=results/cifar10/variant_d/seed_42
mkdir -p "$output_dir"
exec 9>"$output_dir/training.lock"
flock -n 9 || { echo "Variant D is already running" >&2; exit 1; }
if [[ -f "$output_dir/training_summary.json" ]]; then
    echo "Variant D already completed in $output_dir" >&2
    exit 1
fi
resume=()
if [[ -f "$output_dir/last_checkpoint.pth" ]]; then
    resume=(--resume "$output_dir/last_checkpoint.pth")
fi
echo "$$" > "$output_dir/training.pid"
exec "${PYTHON_BIN:-python}" -u train_continuous_ttfs_cifar10_32x32_stem1.py \
    --dataset cifar10 --data_path dataset/_canonical --experiment_name variant_d \
    --output_dir "$output_dir" --seed 42 --split_seed 42 --val_size 5000 \
    --dims 64,128,256,384 --depths 0,2,2,1 --dw_kernel_size 3 \
    --dwconv_mode ttfs --downsample_mode ttfs --pw2_mode ttfs --residual_operator min \
    --normalization_type dyt --ttfs_norm_mode none --final_score_norm true \
    --layernorm_blocks stages.1.0,stages.1.1,stages.2.0,stages.2.1,stages.3.0 \
    --stage_delays 0.05,0.02,0.01,0.01 --ttfs_surrogate_slope 0.05 \
    --teacher_checkpoint results/cifar10/thirteen_dyt/seed_42/best_checkpoint.pth \
    --distillation_alpha 0.7 --distillation_temperature 2 \
    --epochs 150 --batch_size 128 --num_workers 4 --device cuda --amp true \
    --lr 0.0001 --warmup_epochs 10 --weight_decay 0.05 --early_stopping_patience 30 \
    --ema false --head_dropout 0.1 --label_smoothing 0 --mixup_alpha 0 \
    --randaugment true --randaugment_num_ops 2 --randaugment_magnitude 5 \
    --print_freq 25 "${resume[@]}" >> "$output_dir/training.log" 2>&1
