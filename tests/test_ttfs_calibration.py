import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from calibrate_no_layernorm import (
    balanced_feature_loss, calibration_parameters, choose_blocks,
    pointwise_calibration_loss, save_candidate, split_indices,
)
from train_continuous_ttfs_cifar10_32x32_stem1 import (
    architecture_metadata, args_parser, build_optimizer, make_model,
    validate_resume_architecture,
)


class TTFSCalibrationTests(unittest.TestCase):
    def make_args(self):
        with patch.object(sys, "argv", ["train", "--experiment_name", "calibration_test"]):
            args = args_parser()
        args.dims = (4, 8, 16, 32)
        args.depths = (1, 1, 1, 1)
        args.head_dropout = 0.0
        return args

    def test_loss_has_gradients_above_cutoff_and_balances_target_groups(self):
        raw = torch.tensor([5.0, 2.0], requires_grad=True)
        target = torch.tensor([1.0, 0.0], requires_grad=True)
        loss = balanced_feature_loss(raw, target, 1.0)
        self.assertEqual(loss.item(), 2.5)
        loss.backward()
        torch.testing.assert_close(raw.grad, torch.tensor([0.5, 0.5]))
        self.assertIsNone(target.grad)

    def test_loss_handles_no_firing_targets(self):
        loss = balanced_feature_loss(torch.tensor([5.0, 5.0]), torch.ones(2), 1.0)
        self.assertEqual(loss.item(), 3.5)

    def test_selection_requires_silence_and_no_minimum_contribution(self):
        activity = {"blocks": {
            "dead": {"silent_fraction": 1.0, "branch_wins_fraction": 0.0},
            "sparse": {"silent_fraction": 0.98, "branch_wins_fraction": 0.01},
            "contributes": {"silent_fraction": 0.9995, "branch_wins_fraction": 0.0002},
        }}
        self.assertEqual(choose_blocks(activity), ["dead"])

    def test_training_validation_indices_are_disjoint_and_repeatable(self):
        train, validation = split_indices(100, 20, 42)
        self.assertEqual((len(train), len(validation)), (80, 20))
        self.assertFalse(set(train) & set(validation))
        self.assertEqual(set(train) | set(validation), set(range(100)))
        self.assertEqual((train, validation), split_indices(100, 20, 42))

    def test_local_step_changes_only_selected_parameters_and_keeps_teacher_fixed(self):
        args = self.make_args()
        student = make_model(args).eval()
        teacher_args = copy.copy(args)
        teacher_args.ttfs_norm_mode = "score_layernorm"
        teacher = make_model(teacher_args).requires_grad_(False).eval()
        before = {k: v.clone() for k, v in student.state_dict().items()}
        teacher_before = {k: v.clone() for k, v in teacher.state_dict().items()}
        names = ["stages.2.0"]
        parameters = calibration_parameters(student, names)
        self.assertEqual(len(parameters), 4)
        images = torch.rand(2, 3, 32, 32)
        with torch.no_grad():
            student(images)
            teacher(images)
        optimizer = torch.optim.Adam(parameters, lr=1e-4)
        optimizer.zero_grad(set_to_none=True)
        loss = pointwise_calibration_loss(student, teacher, names)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for parameter in parameters:
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        optimizer.step()
        changed = {k for k, v in student.state_dict().items() if not torch.equal(v, before[k])}
        self.assertTrue(changed)
        self.assertTrue(changed <= {"stages.2.0." + name for name in ("pw1.weight", "pw2.weight", "D_mid", "D_out")})
        for k, v in teacher.state_dict().items():
            self.assertTrue(torch.equal(v, teacher_before[k]))
        self.assertFalse(any(isinstance(m, torch.nn.LayerNorm) for m in student.modules()))

    def test_saved_candidate_supports_strict_standard_model_and_optimizer_loading(self):
        args = self.make_args()
        model = make_model(args)
        source = {"model": model.state_dict(), "args": vars(args), "architecture": architecture_metadata(args), "epoch": 1, "best_epoch": 1}
        original_output = source["args"]["output_dir"]
        calibration_parameters(model, ["stages.2.0"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best_checkpoint.pth"
            save_candidate(path, source, model, {"accuracy": 80.0}, {"steps": 100})
            saved = torch.load(path, map_location="cpu", weights_only=True)
            restored = make_model(args)
            restored.load_state_dict(saved["model"], strict=True)
            validate_resume_architecture(saved, args)
            optimizer = build_optimizer(restored, args)
            optimizer.load_state_dict(saved["optimizer"])
            self.assertEqual(saved["calibration"]["steps"], 100)
            self.assertEqual(saved["best_val_accuracy"], 80.0)
        self.assertEqual(source["args"]["output_dir"], original_output)


if __name__ == "__main__":
    unittest.main()
