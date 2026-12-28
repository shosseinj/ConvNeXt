#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
output_dir=./results/cifar10/five_dyt/seed_42
mkdir -p -- "$output_dir"
exec 9>"$output_dir/training.lock"
if ! flock -n 9; then
  echo "DyT training is already running in $output_dir" >&2
  exit 1
fi
printf '%s\n' "$$" > "$output_dir/training.pid"
"${PYTHON_BIN:-/home/sharif/Music/whisper/.venv/bin/python}" -u train_dyt.py \
  --output_dir "$output_dir" --epochs 150 --patience 30 "$@" 2>&1 | tee -a "$output_dir/training.log"
