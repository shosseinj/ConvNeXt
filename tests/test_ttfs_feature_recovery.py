import copy
import sys
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from train_continuous_ttfs_cifar10_32x32_stem1 import (
    args_parser, build_optimizer, make_model, run_epoch,
)
from ttfs_features import (
    branch_activity, configure_feature_capture, intermediate_feature_loss,
)


class TTFSFeatureRecoveryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        with patch.object(sys, "argv", ["train", "--experiment_name", "recovery_test"]):
            self.args = args_parser()
        self.args.dims = (4, 8, 16, 32)
        self.args.depths = (1, 1, 1, 1)
        self.args.head_dropout = 0.0
        self.args.mixup_alpha = self.args.cutmix_alpha = 0.0
        self.args.amp = False
        self.args.ttfs_surrogate_slope = 0.05
        self.args.feature_distillation_weight = 0.05
        self.args.feature_distillation_blocks = "stages.2.0"
        self.student = make_model(self.args)
        teacher_args = copy.copy(self.args)
        teacher_args.ttfs_norm_mode = "score_layernorm"
        teacher_args.final_score_norm = True
        self.teacher = make_model(teacher_args).requires_grad_(False).eval()
        self.images = torch.rand(4, 3, 32, 32)
        self.labels = torch.tensor([0, 1, 2, 3])
        self.loader = DataLoader(TensorDataset(self.images, self.labels), batch_size=4)

    def test_capture_preserves_forward_and_checkpoint_keys(self):
        baseline = self.student(self.images).detach()
        keys = set(self.student.state_dict())
        configure_feature_capture(self.student, ["stages.2.0"])
        actual = self.student(self.images)
        self.assertTrue(torch.equal(baseline, actual.detach()))
        self.assertEqual(keys, set(self.student.state_dict()))
        self.assertTrue(self.student.stages[2][0].raw_mid.requires_grad)
        self.student.eval()
        self.assertTrue(torch.equal(baseline, self.student(self.images).detach()))
        self.assertIsNone(self.student.stages[2][0].raw_mid)

    def test_intermediate_loss_propagates_into_upstream_layers(self):
        configure_feature_capture(self.student, ["stages.2.0"])
        self.student(self.images)
        with torch.no_grad():
            self.teacher(self.images)
        loss = intermediate_feature_loss(self.student, self.teacher, ["stages.2.0"])
        loss.backward()
        stem_grad = self.student.downsample_layers[0][0].weight.grad
        self.assertIsNotNone(stem_grad)
        self.assertGreater(stem_grad.abs().sum().item(), 0.0)
        self.assertTrue(all(p.grad is None for p in self.teacher.parameters()))
        self.assertTrue(all(p.requires_grad for p in self.student.parameters()))

    def test_combined_objective_updates_stem_and_classifier_and_clears_graphs(self):
        configure_feature_capture(self.student, ["stages.2.0"])
        before_head = self.student.head.weight.detach().clone()
        before_stem = self.student.downsample_layers[0][0].weight.detach().clone()
        metrics = run_epoch(
            self.student, self.loader, torch.nn.CrossEntropyLoss(), torch.device("cpu"), self.args,
            optimizer=build_optimizer(self.student, self.args),
            scaler=torch.amp.GradScaler("cuda", enabled=False), teacher=self.teacher,
        )
        self.assertGreater(metrics["feature_loss"], 0.0)
        self.assertAlmostEqual(metrics["weighted_feature_loss"], 0.05 * metrics["feature_loss"], places=6)
        self.assertAlmostEqual(metrics["loss"], metrics["weighted_classification_loss"] + metrics["weighted_distillation_loss"] + metrics["weighted_feature_loss"], places=6)
        self.assertFalse(torch.equal(before_head, self.student.head.weight))
        self.assertFalse(torch.equal(before_stem, self.student.downsample_layers[0][0].weight))
        self.assertIsNone(self.student.stages[2][0].raw_mid)
        self.assertIsNone(self.student.stages[2][0].raw_out)
        self.assertFalse(any(isinstance(m, torch.nn.LayerNorm) for m in self.student.modules()))

    def test_validation_ignores_teacher_and_feature_objectives(self):
        configure_feature_capture(self.student, ["stages.2.0"])
        with patch.object(self.teacher, "forward", side_effect=AssertionError("Teacher used in validation")):
            metrics = run_epoch(self.student, self.loader, torch.nn.CrossEntropyLoss(), torch.device("cpu"), self.args, teacher=self.teacher)
        self.assertEqual(metrics["feature_loss"], 0.0)
        self.assertEqual(metrics["distillation_loss"], 0.0)
        self.assertEqual(metrics["loss"], metrics["classification_loss"])

    def test_activity_monitor_records_hard_forward_without_retaining_graphs(self):
        configure_feature_capture(self.student, ["stages.2.0"])
        report = branch_activity(self.student, self.loader, torch.device("cpu"), 0.0, 1.0)
        self.assertEqual(report["samples"], 4)
        self.assertEqual(len(report["blocks"]), 4)
        for row in report["blocks"].values():
            self.assertTrue(0.0 <= row["branch_wins_fraction"] <= 1.0)
            self.assertTrue(0.0 <= row["silent_fraction"] <= 1.0)
        self.assertIsNone(self.student.stages[2][0].raw_mid)

    def test_unknown_capture_block_is_rejected(self):
        with self.assertRaises(ValueError):
            configure_feature_capture(self.student, ["stages.9.9"])


if __name__ == "__main__":
    unittest.main()
