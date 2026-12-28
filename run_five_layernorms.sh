#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

output_dir=./results/cifar10/five_layernorms/seed_42
mkdir -p -- "$output_dir"
exec 9>"$output_dir/training.lock"
if ! flock -n 9; then
  echo "Five-LayerNorm training is already running in $output_dir" >&2
  exit 1
fi
printf '%s\n' "$$" > "$output_dir/training.pid"

# Exactly five LayerNorms: 8->7 (5 epochs), 7->6 (5), 6->5 (up to 10).
# Validation selects removals and weights. Test labels are used only at the end.
"${PYTHON_BIN:-/home/sharif/Music/whisper/.venv/bin/python}" -u \
  search_layernorm_tradeoff.py \
  --checkpoint ./results/cifar10/automatic_layernorm_search/seed_42/best_checkpoint.pth \
  --teacher_checkpoint ./best_checkpoint.pth \
  --data_path ./dataset/_canonical \
  --output_dir "$output_dir" \
  --target_layernorms 5 \
  --target_validation 91.0 \
  --max_finetune_attempts 3 \
  --finetune_epochs 5 \
  --final_finetune_epochs 10 \
  --lr 0.00005 \
  --batch_size 128 \
  --num_workers 4 \
  "$@" 2>&1 | tee -a "$output_dir/training.log"
