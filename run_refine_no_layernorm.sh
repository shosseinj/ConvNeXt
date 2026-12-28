#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

output_dir=./results/cifar10/fully_ttfs_no_layernorm_refined/seed_42
source_checkpoint=./results/cifar10/fully_ttfs_no_layernorm_continued/seed_42/best_checkpoint.pth
mkdir -p -- "$output_dir"
exec 9>"$output_dir/training.lock"
if ! flock -n 9; then
  echo "Refinement is already running in $output_dir" >&2
  exit 1
fi
printf '%s\n' "$$" > "$output_dir/training.pid"
reset_schedule=true
if [[ -f "$output_dir/last_checkpoint.pth" ]]; then
  resume_checkpoint="$output_dir/last_checkpoint.pth"
  reset_schedule=false
else
  # Snapshot the source best, and keep it if refinement never improves validation.
  if [[ ! -f "$output_dir/best_checkpoint.pth" ]]; then
    cp -- "$source_checkpoint" "$output_dir/best_checkpoint.pth"
  fi
  resume_checkpoint="$output_dir/best_checkpoint.pth"
fi

"${PYTHON_BIN:-/home/sharif/Music/whisper/.venv/bin/python}" -u \
  train_continuous_ttfs_cifar10_32x32_stem1.py \
  --resume "$resume_checkpoint" \
  --reset_lr_schedule "$reset_schedule" \
  --dataset cifar10 \
  --data_path ./dataset \
  --experiment_name fully_ttfs_no_layernorm_refined \
  --output_dir "$output_dir" \
  --experiment_notes "Refine without LayerNorm: restart LR once, reduce augmentation, select by validation accuracy." \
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
  --lr 0.00002 \
  --warmup_epochs 0 \
  --lr_scheduler_patience 8 \
  --lr_scheduler_factor 0.7 \
  --early_stopping_min_delta 0.02 \
  --early_stopping_patience 60 \
  --ema false \
  --randaugment true \
  --randaugment_magnitude 5 \
  --mixup_alpha 0.1 \
  --cutmix_alpha 0 \
  --random_erasing 0 \
  --amp true \
  --device cuda \
  "$@" 2>&1 | tee -a "$output_dir/training.log"
