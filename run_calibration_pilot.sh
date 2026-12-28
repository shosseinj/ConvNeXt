#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

output_dir=./results/cifar10/fully_ttfs_no_layernorm_calibration/seed_42
mkdir -p -- "$output_dir"
exec 9>"$output_dir/training.lock"
if ! flock -n 9; then
  echo "Calibration is already running in $output_dir" >&2
  exit 1
fi
printf '%s\n' "$$" > "$output_dir/training.pid"

"${PYTHON_BIN:-/home/sharif/Music/whisper/.venv/bin/python}" -u \
  calibrate_no_layernorm.py \
  --student_checkpoint ./results/cifar10/fully_ttfs_no_layernorm_distilled/seed_42/best_checkpoint.pth \
  --teacher_checkpoint ./best_checkpoint.pth \
  --data_path ./dataset \
  --output_dir "$output_dir" \
  --steps 500 \
  --eval_every 100 \
  --batch_size 32 \
  --lr 0.0001 \
  --num_workers 4 \
  "$@" 2>&1 | tee -a "$output_dir/training.log"
