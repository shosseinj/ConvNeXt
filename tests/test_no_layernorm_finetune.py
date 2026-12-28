import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import torch

from train_continuous_ttfs_cifar10_32x32_stem1 import (
    apply_pretrained_lineage,
    architecture_metadata,
    args_parser,
    build_optimizer,
    build_loaders,
    initialize_without_layernorm,
    make_model,
    restore_optimizer_and_scheduler,
)


class NoLayerNormFinetuneTests(unittest.TestCase):
    def setUp(self):
        with patch.object(sys, "argv", ["train", "--experiment_name", "no_layernorm"]):
            self.args = args_parser()
        self.args.dims = (4, 8, 16, 32)
        self.args.depths = (1, 1, 1, 1)
        source_args = copy.copy(self.args)
        source_args.ttfs_norm_mode = "score_layernorm"
        source_args.final_score_norm = True
        self.checkpoint = {
            "model": make_model(source_args).state_dict(),
            "architecture": architecture_metadata(source_args),
            "args": vars(source_args),
        }

    def test_removes_only_norm_parameters_and_can_train(self):
        model = make_model(self.args)
        report = initialize_without_layernorm(model, self.checkpoint, self.args)
        self.assertEqual(len(report["excluded_source_keys"]), 10)
        self.assertFalse(any(isinstance(m, torch.nn.LayerNorm) for m in model.modules()))
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, self.checkpoint["model"][key])
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        loss = torch.nn.functional.cross_entropy(model(torch.rand(2, 3, 32, 32)), torch.tensor([0, 1]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.head.weight.grad)
        self.assertIsNotNone(model.stages[0][0].D_mid.grad)
        for parameter in model.parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all())
        optimizer.step()

    def test_rejects_unrelated_missing_parameters(self):
        del self.checkpoint["model"]["head.bias"]
        with self.assertRaisesRegex(RuntimeError, "head.bias"):
            initialize_without_layernorm(make_model(self.args), self.checkpoint, self.args)

    def test_rejects_architecture_and_split_changes(self):
        self.checkpoint["architecture"]["residual_operator"] = "mean"
        with self.assertRaisesRegex(ValueError, "architecture"):
            initialize_without_layernorm(make_model(self.args), self.checkpoint, self.args)
        self.checkpoint["architecture"]["residual_operator"] = "min"
        self.args.split_seed += 1
        with self.assertRaisesRegex(ValueError, "split_seed"):
            initialize_without_layernorm(make_model(self.args), self.checkpoint, self.args)

    def test_resume_retains_removal_lineage(self):
        initialization = {"initialization_type": "ttfs_remove_layernorm", "source_checkpoint": "source.pth"}
        apply_pretrained_lineage(self.args, {"pretrained_initialization": initialization})
        self.assertEqual(self.args.no_layernorm_finetune_checkpoint, "source.pth")
        self.assertEqual(self.args.pretrained_checkpoint, "")

    def test_image_folders_have_disjoint_train_validation_and_correct_labels(self):
        classes = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
        with tempfile.TemporaryDirectory() as directory:
            for split in ("train", "test"):
                for name in classes:
                    folder = Path(directory) / split / name
                    folder.mkdir(parents=True)
                    Image.new("RGB", (32, 32)).save(folder / "image.png")
            self.args.data_path = directory
            self.args.num_workers = 0
            self.args.val_size = 2
            train, validation, test = build_loaders(self.args)
            self.assertEqual((len(train.dataset), len(validation.dataset), len(test.dataset)), (8, 2, 10))
            self.assertFalse(set(train.dataset.indices) & set(validation.dataset.indices))
            self.assertEqual(tuple(test.dataset.classes), classes)
            (Path(directory) / "test" / "truck").rename(Path(directory) / "test" / "wrong")
            with self.assertRaisesRegex(ValueError, "class order"):
                build_loaders(self.args)


class ResumeLearningRateTests(unittest.TestCase):
    def setUp(self):
        with patch.object(sys, "argv", ["train", "--experiment_name", "resume_test"]):
            self.args = args_parser()
        self.model = torch.nn.Linear(3, 2)
        optimizer = build_optimizer(self.model, self.args)
        self.model(torch.ones(1, 3)).square().mean().backward()
        optimizer.step()
        optimizer.param_groups[0]["lr"] = 1e-6
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=3, factor=0.85)
        scheduler.step(85.0)
        scheduler.step(84.0)
        self.checkpoint = {
            "optimizer": copy.deepcopy(optimizer.state_dict()),
            "scheduler": scheduler.state_dict(),
            "best_val_accuracy": 85.0,
        }
        self.args.lr = 2e-5

    def restore(self, reset):
        self.args.reset_lr_schedule = reset
        optimizer = build_optimizer(self.model, self.args)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=8, factor=0.7)
        restore_optimizer_and_scheduler(optimizer, scheduler, self.checkpoint, self.args)
        return optimizer, scheduler

    def test_restart_changes_lr_and_scheduler_but_preserves_optimizer_moments(self):
        optimizer, scheduler = self.restore(True)
        self.assertEqual(optimizer.param_groups[0]["lr"], 2e-5)
        self.assertEqual(optimizer.param_groups[0]["target_lr"], 2e-5)
        self.assertEqual(scheduler.patience, 8)
        self.assertEqual(scheduler.factor, 0.7)
        self.assertEqual(scheduler.best, 85.0)
        self.assertEqual(scheduler.num_bad_epochs, 0)
        for key, saved in self.checkpoint["optimizer"]["state"].items():
            for field in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(optimizer.state_dict()["state"][key][field], saved[field])

    def test_ordinary_resume_retains_saved_lr_and_scheduler(self):
        optimizer, scheduler = self.restore(False)
        self.assertEqual(optimizer.param_groups[0]["lr"], 1e-6)
        self.assertEqual(scheduler.patience, 3)
        self.assertEqual(scheduler.factor, 0.85)
        self.assertEqual(scheduler.num_bad_epochs, 1)

    def test_reset_requires_a_resume_checkpoint(self):
        with patch.object(sys, "argv", ["train", "--experiment_name", "test", "--reset_lr_schedule", "true"]):
            with self.assertRaises(SystemExit):
                args_parser()


if __name__ == "__main__":
    unittest.main()
