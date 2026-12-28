import copy
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from evaluate_ttfs_cifar10_tta import build_model
from models.convnext import DynamicTanh
from train_continuous_ttfs_cifar10_32x32_stem1 import (
    architecture_metadata, args_parser, make_model, validate_resume_architecture,
)
from train_dyt import convert_checkpoint, fit_affine, save_checkpoint, validate_training_configuration


class DynamicTanhTests(unittest.TestCase):
    def test_longer_training_retains_the_original_optimization_configuration(self):
        saved = {"epochs": 50, "patience": 15, "lr": 1e-4, "data_path": "canonical"}
        requested = dict(saved, epochs=150, patience=30)
        validate_training_configuration(saved, requested)
        validate_training_configuration(requested, requested)
        with self.assertRaisesRegex(RuntimeError, "settings changed"):
            validate_training_configuration(saved, dict(requested, lr=1e-3))
        with self.assertRaisesRegex(RuntimeError, "only increase"):
            validate_training_configuration(saved, dict(requested, patience=10))

    def make_source(self):
        args = args_parser(["--experiment_name", "dyt_test"])
        args.dims, args.depths = (4, 8, 16, 32), (1, 1, 1, 1)
        args.layernorm_blocks = ("stages.1.0", "stages.3.0")
        args.final_score_norm = True
        args.head_dropout = args.drop_path = 0.0
        model = make_model(args)
        source = {"model": copy.deepcopy(model.state_dict()),
                  "architecture": architecture_metadata(args), "args": vars(args)}
        return args, source

    def test_elementwise_forward_and_gradients_without_channel_statistics(self):
        module = DynamicTanh(3)
        x = torch.tensor([[0.2, -0.4, 0.8]], requires_grad=True)
        original = module(x)
        changed = x.detach().clone()
        changed[0, 2] = 100.0
        self.assertEqual(module(changed)[0, 0].item(), original[0, 0].item())
        original.sum().backward()
        self.assertGreater(module.alpha.grad.abs().sum().item(), 0)
        self.assertTrue(torch.all(x.grad > 0))
        self.assertTrue(torch.all(module.weight.grad != 0))
        torch.testing.assert_close(module.bias.grad, torch.ones(3))

    def test_conversion_preserves_every_existing_weight_and_removes_all_layernorms(self):
        _, source = self.make_source()
        model = convert_checkpoint(source)
        self.assertFalse(any(isinstance(m, nn.LayerNorm) for m in model.modules()))
        self.assertEqual(sum(isinstance(m, DynamicTanh) for m in model.modules()), 3)
        for name, value in source["model"].items():
            torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
        for name, module in model.named_modules():
            if isinstance(module, DynamicTanh):
                self.assertEqual(module.alpha.item(), 0.5)

    def test_evaluator_restores_dyt_strictly_and_matches_predictions(self):
        args, source = self.make_source()
        args.normalization_type = "dyt"
        model = convert_checkpoint(source).eval()
        checkpoint = {"architecture": architecture_metadata(args), "args": vars(args),
                      "model": model.state_dict()}
        restored, _ = build_model(checkpoint)
        restored.load_state_dict(checkpoint["model"], strict=True)
        restored.eval()
        x = torch.rand(2, 3, 32, 32)
        torch.testing.assert_close(model(x), restored(x), rtol=0, atol=0)
        validate_resume_architecture(checkpoint, args)
        args.normalization_type = "layernorm"
        with self.assertRaisesRegex(ValueError, "architecture"):
            validate_resume_architecture(checkpoint, args)

    def test_all_twelve_blocks_and_final_norm_become_thirteen_dyt(self):
        args, _ = self.make_source()
        args.depths = (2, 2, 6, 2)
        args.layernorm_blocks = None
        args.ttfs_norm_mode = "score_layernorm"
        original = make_model(args)
        source = {"architecture": architecture_metadata(args), "args": vars(args),
                  "model": original.state_dict()}
        converted = convert_checkpoint(source)
        self.assertEqual(sum(isinstance(m, DynamicTanh) for m in converted.modules()), 13)
        self.assertIsInstance(converted.final_norm, DynamicTanh)
        self.assertFalse(any(isinstance(m, nn.LayerNorm) for m in converted.modules()))
        args.normalization_type = "dyt"
        checkpoint = {"architecture": architecture_metadata(args), "args": vars(args),
                      "model": converted.state_dict()}
        restored, _ = build_model(checkpoint)
        restored.load_state_dict(checkpoint["model"], strict=True)
        self.assertEqual(sum(isinstance(m, DynamicTanh) for m in restored.modules()), 13)

    def test_training_only_fit_recovers_known_affine_mapping(self):
        torch.manual_seed(42)
        module = DynamicTanh(4)
        x = torch.randn(512, 4)
        target = torch.tanh(0.5 * x) * torch.tensor([2., 3., 0.5, 1.]) + 0.7
        before = nn.functional.mse_loss(module(x), target).item()
        report = fit_affine(module, x, target, steps=0)
        self.assertLess(report["mse_after"], before * 1e-5)
        fit_affine(module, x, target, steps=3)
        self.assertTrue(torch.isfinite(module.alpha).all())

    def test_checkpoint_roundtrip_keeps_optimizer_and_dyt_identity(self):
        args, source = self.make_source()
        args.normalization_type = "dyt"
        model = convert_checkpoint(source)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max")
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        # Produce real optimizer moments for the newly introduced alpha parameter.
        module = model.stages[1][0].norm
        module(torch.randn(8, 8)).square().mean().backward()
        optimizer.step()
        best = {"accuracy": 80.0, "correct": 4000, "samples": 5000}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pth"
            save_checkpoint(path, model, args, optimizer, scheduler, scaler, 2,
                            best, 1, 1, {"epochs": 5}, {"source": "test"})
            saved = torch.load(path, weights_only=True)
            restored, _ = build_model(saved)
            restored.load_state_dict(saved["model"], strict=True)
            restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-4)
            restored_optimizer.load_state_dict(saved["optimizer"])
            alpha = restored.stages[1][0].norm.alpha
            self.assertIn("exp_avg", restored_optimizer.state[alpha])
            self.assertEqual(saved["best_epoch"], 1)
            self.assertEqual(saved["best_validation"], best)
            self.assertFalse(any(isinstance(m, nn.LayerNorm) for m in restored.modules()))


if __name__ == "__main__":
    unittest.main()
