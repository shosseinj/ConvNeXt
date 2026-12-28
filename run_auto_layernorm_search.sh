#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

output_dir=./results/cifar10/automatic_layernorm_search/seed_42
mkdir -p -- "$output_dir"
exec 9>"$output_dir/training.lock"
if ! flock -n 9; then
  echo "Automatic LayerNorm search is already running in $output_dir" >&2
  exit 1
fi
printf '%s\n' "$$" > "$output_dir/training.pid"

# At most 13 accepted removals and three recovery attempts of five epochs each.
# All decisions use validation; the test set is evaluated only after selection.
"${PYTHON_BIN:-/home/sharif/Music/whisper/.venv/bin/python}" -u \
  search_layernorm_tradeoff.py \
  --checkpoint ./best_checkpoint.pth \
  --data_path ./dataset/_canonical \
  --output_dir "$output_dir" \
  --target_validation 91.0 \
  --max_finetune_attempts 3 \
  --finetune_epochs 5 \
  --max_candidate_drop 3.0 \
  --lr 0.00005 \
  --batch_size 128 \
  --num_workers 4 \
  "$@" 2>&1 | tee -a "$output_dir/training.log"
