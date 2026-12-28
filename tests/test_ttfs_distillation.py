import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from train_continuous_ttfs_cifar10_32x32_stem1 import (
    architecture_metadata, args_parser, build_optimizer, distillation_kl_loss,
    encode, load_distillation_teacher, make_model, run_epoch,
)


class TTFSDistillationTests(unittest.TestCase):
    def setUp(self):
        with patch.object(sys, "argv", ["train", "--experiment_name", "distillation_test"]):
            self.args = args_parser()
        self.args.dims = (4, 8, 16, 32)
        self.args.depths = (1, 1, 1, 1)
        self.args.head_dropout = 0.0
        self.args.mixup_alpha = 0.0
        self.args.cutmix_alpha = 0.0
        self.args.amp = False
        self.student = make_model(self.args)
        teacher_args = copy.copy(self.args)
        teacher_args.ttfs_norm_mode = "score_layernorm"
        teacher_args.final_score_norm = True
        self.teacher_args = teacher_args
        self.teacher = make_model(teacher_args).requires_grad_(False).eval()
        self.images = torch.rand(4, 3, 32, 32)
        self.labels = torch.tensor([0, 1, 2, 3])
        self.loader = DataLoader(TensorDataset(self.images, self.labels), batch_size=4)

    def test_kl_matches_manual_teacher_to_student_loss_and_detaches_teacher(self):
        student = torch.tensor([[2.0, -1.0]], requires_grad=True)
        teacher = torch.tensor([[0.0, 3.0]], requires_grad=True)
        loss = distillation_kl_loss(student, teacher, 2.0)
        target = torch.softmax(teacher.detach() / 2.0, -1)
        expected = (target * (target.log() - torch.log_softmax(student / 2.0, -1))).sum() * 4.0
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertIsNotNone(student.grad)
        self.assertIsNone(teacher.grad)

    def test_training_blends_losses_updates_student_and_leaves_teacher_frozen(self):
        criterion = torch.nn.CrossEntropyLoss()
        student_output = self.student(encode(self.images, self.args))
        with torch.no_grad():
            teacher_output = self.teacher(encode(self.images, self.args))
        expected_ce = criterion(student_output, self.labels).item()
        expected_kd = distillation_kl_loss(student_output, teacher_output, 2.0).item()
        teacher_before = {k: v.clone() for k, v in self.teacher.state_dict().items()}
        student_before = self.student.head.weight.detach().clone()
        metrics = run_epoch(
            self.student, self.loader, criterion, torch.device("cpu"), self.args,
            optimizer=build_optimizer(self.student, self.args),
            scaler=torch.amp.GradScaler("cuda", enabled=False), teacher=self.teacher,
        )
        self.assertAlmostEqual(metrics["classification_loss"], expected_ce, places=5)
        self.assertAlmostEqual(metrics["distillation_loss"], expected_kd, places=5)
        self.assertAlmostEqual(metrics["loss"], 0.3 * expected_ce + 0.7 * expected_kd, places=5)
        self.assertFalse(torch.equal(student_before, self.student.head.weight))
        self.assertFalse(self.teacher.training)
        self.assertTrue(all(p.grad is None for p in self.teacher.parameters()))
        for k, v in self.teacher.state_dict().items():
            torch.testing.assert_close(v, teacher_before[k], rtol=0, atol=0)

    def test_validation_uses_only_labels_and_never_calls_teacher(self):
        with patch.object(self.teacher, "forward", side_effect=AssertionError("Teacher used in validation")):
            metrics = run_epoch(
                self.student, self.loader, torch.nn.CrossEntropyLoss(),
                torch.device("cpu"), self.args, teacher=self.teacher,
            )
        self.assertEqual(metrics["distillation_loss"], 0.0)
        self.assertEqual(metrics["weighted_distillation_loss"], 0.0)
        self.assertEqual(metrics["loss"], metrics["classification_loss"])

    def test_teacher_loader_is_strict_frozen_and_keeps_student_without_layernorm(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "teacher.pth"
            torch.save({"model": self.teacher.state_dict(), "architecture": architecture_metadata(self.teacher_args), "args": vars(self.teacher_args)}, path)
            self.args.teacher_checkpoint = str(path)
            loaded, metadata = load_distillation_teacher(self.args, torch.device("cpu"))
            self.assertFalse(loaded.training)
            self.assertTrue(all(not p.requires_grad for p in loaded.parameters()))
            self.assertEqual(metadata["weights_source"], "model")
            self.assertTrue(any(isinstance(m, torch.nn.LayerNorm) for m in loaded.modules()))
            self.assertFalse(any(isinstance(m, torch.nn.LayerNorm) for m in self.student.modules()))
            self.args.num_classes = 100
            with self.assertRaisesRegex(ValueError, "class count"):
                load_distillation_teacher(self.args, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
