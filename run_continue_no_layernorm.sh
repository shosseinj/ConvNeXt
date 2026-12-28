#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

output_dir=./results/cifar10/fully_ttfs_no_layernorm_continued/seed_42
source_checkpoint=./results/cifar10/fully_ttfs_no_layernorm/seed_42/best_checkpoint.pth
mkdir -p -- "$output_dir"
# Retain the starting best model even if the continuation never improves it.
if [[ ! -f "$output_dir/best_checkpoint.pth" ]]; then
  cp -- "$source_checkpoint" "$output_dir/best_checkpoint.pth"
fi
resume_checkpoint="$source_checkpoint"
if [[ -f "$output_dir/last_checkpoint.pth" ]]; then
  resume_checkpoint="$output_dir/last_checkpoint.pth"
fi

exec "${PYTHON_BIN:-/home/sharif/Music/whisper/.venv/bin/python}" -u \
  train_continuous_ttfs_cifar10_32x32_stem1.py \
  --resume "$resume_checkpoint" \
  --dataset cifar10 \
  --data_path ./dataset \
  --experiment_name fully_ttfs_no_layernorm_continued \
  --output_dir "$output_dir" \
  --experiment_notes "Continue the best model without LayerNorm; target above 90 percent, select by validation accuracy." \
  --ttfs_norm_mode none \
  --final_score_norm false \
  --dims 96,192,384,768 \
  --depths 2,2,6,2 \
  --dw_kernel_size 3 \
  --dwconv_mode ttfs \
  --downsample_mode ttfs \
  --pw2_mode ttfs \
  --residual_operator min \
  --stage_delays 0.05,0.02,0.01,0.01 \
  --seed 42 \
  --split_seed 42 \
  --val_size 5000 \
  --epochs 400 \
  --batch_size 128 \
  --num_workers 4 \
  --lr 0.0001 \
  --warmup_epochs 5 \
  --lr_scheduler_patience 3 \
  --lr_scheduler_factor 0.85 \
  --early_stopping_min_delta 0.02 \
  --early_stopping_patience 60 \
  --ema false \
  --randaugment true \
  --cutmix_alpha 1.0 \
  --random_erasing 0.1 \
  --amp true \
  --device cuda \
  "$@"
