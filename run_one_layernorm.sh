#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

output_dir=./results/cifar10/one_layernorm_stage1_block0/seed_42
source_checkpoint=./results/cifar10/one_layernorm_stage1_block0/seed_42/initial_checkpoint.pth
mkdir -p -- "$output_dir"
exec 9>"$output_dir/training.lock"
if ! flock -n 9; then
  echo "One-LayerNorm fine-tuning is already running in $output_dir" >&2
  exit 1
fi
printf '%s\n' "$$" > "$output_dir/training.pid"
reset_schedule=true
if [[ -f "$output_dir/last_checkpoint.pth" ]]; then
  resume_checkpoint="$output_dir/last_checkpoint.pth"
  reset_schedule=false
else
  if [[ ! -f "$output_dir/best_checkpoint.pth" ]]; then
    cp -- "$source_checkpoint" "$output_dir/best_checkpoint.pth"
  fi
  resume_checkpoint="$output_dir/best_checkpoint.pth"
fi

"${PYTHON_BIN:-/home/sharif/Music/whisper/.venv/bin/python}" -u \
  train_continuous_ttfs_cifar10_32x32_stem1.py \
  --resume "$resume_checkpoint" \
  --reset_lr_schedule "$reset_schedule" \
  --teacher_checkpoint ./best_checkpoint.pth \
  --distillation_alpha 0.7 \
  --distillation_temperature 2.0 \
  --dataset cifar10 \
  --data_path ./dataset \
  --experiment_name one_layernorm_stage1_block0 \
  --output_dir "$output_dir" \
  --experiment_notes "Ten-epoch fine-tune after adding exactly one LayerNorm at stages.1.0. All student layers trainable. Compare against the preserved 85.92 percent validation baseline." \
  --ttfs_norm_mode none \
  --final_score_norm false \
  --layernorm_blocks stages.1.0 \
  --monitor_branch_activity true \
  --ttfs_surrogate_slope 0.05 \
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
  --epochs 290 \
  --batch_size 128 \
  --num_workers 4 \
  --lr 0.00005 \
  --warmup_epochs 0 \
  --lr_scheduler_patience 8 \
  --lr_scheduler_factor 0.7 \
  --early_stopping_min_delta 0.02 \
  --early_stopping_patience 10 \
  --ema false \
  --label_smoothing 0 \
  --randaugment true \
  --randaugment_magnitude 5 \
  --mixup_alpha 0 \
  --cutmix_alpha 0 \
  --random_erasing 0 \
  --amp true \
  --device cuda \
  "$@" 2>&1 | tee -a "$output_dir/training.log"
