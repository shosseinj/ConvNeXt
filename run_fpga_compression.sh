#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
prepare_dir=./results/cifar10/fpga_compression/seed_42
recovery_dir=./results/cifar10/fpga_block_recovery/seed_42
mkdir -p -- "$prepare_dir" "$recovery_dir"
exec 9>"$prepare_dir/training.lock"
if ! flock -n 9; then
  echo "FPGA compression is already running" >&2
  exit 1
fi
printf '%s\n' "$$" > "$prepare_dir/training.pid"
python_bin="${PYTHON_BIN:-/home/sharif/Music/whisper/.venv/bin/python}"
"$python_bin" -u prepare_fpga_compression.py --output_dir "$prepare_dir" \
  2>&1 | tee -a "$prepare_dir/training.log"
"$python_bin" -u verify_fpga_compression.py --output_dir "$prepare_dir" \
  2>&1 | tee -a "$prepare_dir/verification.log"
# Preserve the verified compact model while trying one further block removal.
"$python_bin" -u train_dyt.py \
  --checkpoint "$prepare_dir/recovery_initial_checkpoint.pth" \
  --teacher_checkpoint ./results/cifar10/thirteen_dyt/seed_42/best_checkpoint.pth \
  --output_dir "$recovery_dir" --data_path ./dataset/_canonical \
  --epochs 50 --patience 15 --lr 0.00003 --batch_size 128 --num_workers 4 \
  2>&1 | tee -a "$recovery_dir/training.log"
"$python_bin" -u finalize_fpga_recovery.py --compression_dir "$prepare_dir" --recovery_dir "$recovery_dir" \
  2>&1 | tee -a "$prepare_dir/recovery_acceptance.log"
