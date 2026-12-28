#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

python_bin="${PYTHON_BIN:-/home/sharif/Music/whisper/.venv/bin/python}"
output_dir=./results/cifar10/fully_ttfs_no_layernorm_recovery/seed_42
source_checkpoint=./results/cifar10/fully_ttfs_no_layernorm_calibration/seed_42/last_calibrated_checkpoint.pth
mkdir -p -- "$output_dir"
exec 9>"$output_dir/training.lock"
if ! flock -n 9; then
  echo "Recovery training is already running in $output_dir" >&2
  exit 1
fi
printf '%s\n' "$$" > "$output_dir/training.pid"

"$python_bin" - "$source_checkpoint" "$output_dir" <<'PY'
import json, sys
from pathlib import Path
import torch
source_path, output = Path(sys.argv[1]), Path(sys.argv[2])
source = torch.load(source_path, map_location="cpu", weights_only=True)
reference_path = Path(source["calibration"]["source_checkpoint"])
reference = torch.load(reference_path, map_location="cpu", weights_only=True)
manifest = {
    "source_checkpoint": str(source_path.resolve()),
    "starting_validation_accuracy": source["best_val_accuracy"],
    "reference_checkpoint": str(reference_path.resolve()),
    "reference_validation_accuracy": reference["best_val_accuracy"],
    "pilot_epochs": 10,
    "first_epoch": source["epoch"] + 1,
    "epoch_limit": source["epoch"] + 11,
    "feature_blocks": source["calibration"]["selected_blocks"],
    "continuation_criterion": "gain >=0.2 validation points over reference and all calibrated branches contributing",
}
path = output / "pilot_reference.json"
if path.exists() and json.loads(path.read_text()) != manifest:
    raise RuntimeError("Pilot source changed; use a new output directory")
path.write_text(json.dumps(manifest, indent=2) + "\n")
(output / "epoch_limit").write_text(str(manifest["epoch_limit"]) + "\n")
PY

reset_schedule=true
resume_checkpoint="$source_checkpoint"
if [[ -f "$output_dir/last_checkpoint.pth" ]]; then
  resume_checkpoint="$output_dir/last_checkpoint.pth"
  reset_schedule=false
elif [[ ! -f "$output_dir/best_checkpoint.pth" ]]; then
  cp -- "$source_checkpoint" "$output_dir/best_checkpoint.pth"
fi
epoch_limit="$(cat "$output_dir/epoch_limit")"

"$python_bin" -u train_continuous_ttfs_cifar10_32x32_stem1.py \
  --resume "$resume_checkpoint" \
  --reset_lr_schedule "$reset_schedule" \
  --teacher_checkpoint ./best_checkpoint.pth \
  --distillation_alpha 0.7 \
  --distillation_temperature 2.0 \
  --feature_distillation_weight 0.05 \
  --feature_distillation_blocks stages.2.0,stages.2.1,stages.2.2,stages.2.4 \
  --monitor_branch_activity true \
  --dataset cifar10 \
  --data_path ./dataset \
  --experiment_name fully_ttfs_no_layernorm_recovery \
  --output_dir "$output_dir" \
  --experiment_notes "Ten-epoch full-model recovery from calibrated weights. Label CE + frozen teacher KL + 0.05 raw-time feature loss. No student LayerNorm." \
  --ttfs_norm_mode none \
  --final_score_norm false \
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
  --epochs "$epoch_limit" \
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

"$python_bin" - "$output_dir" <<'PY'
import json, sys
from pathlib import Path
output = Path(sys.argv[1])
reference = json.loads((output / "pilot_reference.json").read_text())
summary = json.loads((output / "training_summary.json").read_text())
rows = [json.loads(line) for line in (output / "train_log.jsonl").read_text().splitlines()]
best = max(rows, key=lambda row: row["val_accuracy"])
activity = best["branch_activity"]["blocks"]
contributing = [name for name in reference["feature_blocks"] if activity[name]["branch_wins_fraction"] >= 0.0001]
gain = summary["best_validation_accuracy"] - reference["reference_validation_accuracy"]
result = {
    "epochs_completed": len(rows), "reference": reference,
    "best_recovery_validation_accuracy": summary["best_validation_accuracy"],
    "gain_over_reference_points": gain,
    "contributing_branches_at_best_recovery_epoch": contributing,
    "recommend_longer_training": gain >= 0.2 - 1e-8 and len(contributing) == len(reference["feature_blocks"]),
    "training_summary": summary,
}
(output / "recovery_summary.json").write_text(json.dumps(result, indent=2) + "\n")
with (output / "training.log").open("a") as log:
    log.write(json.dumps({"event": "recovery_pilot_complete", **result}) + "\n")
PY
