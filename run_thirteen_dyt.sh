#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

output_dir=./results/cifar10/thirteen_dyt/seed_42
mkdir -p -- "$output_dir"
exec 9>"$output_dir/training.lock"
if ! flock -n 9; then
  echo "13-DyT training is already running in $output_dir" >&2
  exit 1
fi
printf '%s\n' "$$" > "$output_dir/training.pid"

# Original checkpoint: all 12 block norms plus the final score norm become DyT.
# Keep the split, optimizer, teacher, and training budget matched to five_dyt.
"${PYTHON_BIN:-/home/sharif/Music/whisper/.venv/bin/python}" -u train_dyt.py \
  --checkpoint ./best_checkpoint.pth \
  --teacher_checkpoint ./best_checkpoint.pth \
  --data_path ./dataset/_canonical \
  --output_dir "$output_dir" \
  --epochs 150 --patience 30 \
  --lr 0.0001 --batch_size 128 --num_workers 4 \
  "$@" 2>&1 | tee -a "$output_dir/training.log"
