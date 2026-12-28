import copy
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from evaluate_ttfs_cifar10_tta import build_model
from search_layernorm_tradeoff import (
    active_layernorms, choose_removal, export_checkpoint, make_training_args,
    remove_layernorm, temporarily_remove_layernorm,
    main as run_search,
)
from train_continuous_ttfs_cifar10_32x32_stem1 import args_parser, architecture_metadata, make_model


class LayerNormSearchTests(unittest.TestCase):
    def setUp(self):
        self.args = args_parser(["--experiment_name", "search_test"])
        self.args.dims = (4, 8, 16, 32)
        self.args.depths = (1, 1, 1, 1)
        self.args.ttfs_norm_mode = "score_layernorm"
        self.args.final_score_norm = True
        self.model = make_model(self.args).eval()
        self.source = {"model": self.model.state_dict(), "architecture": architecture_metadata(self.args), "args": vars(self.args), "scaler": {}, "epoch": 0}

    def test_temporary_removal_restores_module_mode_and_weights_on_error(self):
        before = {key: value.clone() for key, value in self.model.state_dict().items()}
        original = self.model.stages[1][0].norm
        with self.assertRaisesRegex(RuntimeError, "test"):
            with temporarily_remove_layernorm(self.model, "stages.1.0.norm"):
                self.assertEqual(len(active_layernorms(self.model)), 4)
                self.assertEqual(self.model.stages[1][0].ttfs_norm_mode, "none")
                raise RuntimeError("test")
        self.assertIs(self.model.stages[1][0].norm, original)
        self.assertEqual(self.model.stages[1][0].ttfs_norm_mode, "score_layernorm")
        for key, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))

    def test_final_norm_removal_is_counted_and_restored(self):
        with temporarily_remove_layernorm(self.model, "final_norm"):
            self.assertEqual(len(active_layernorms(self.model)), 4)
            self.assertIsInstance(self.model.final_norm, torch.nn.Identity)
        self.assertEqual(len(active_layernorms(self.model)), 5)

    def test_candidate_selection_keeps_accuracy_floor(self):
        candidates = [{"removed": "a", "accuracy": 90.9}, {"removed": "b", "accuracy": 91.2}, {"removed": "c", "accuracy": 92.0}]
        self.assertEqual(choose_removal(candidates, 91.0)["removed"], "c")
        self.assertIsNone(choose_removal(candidates, 93.0))

    def test_exported_pruned_model_reloads_strictly_and_matches_predictions(self):
        remove_layernorm(self.model, "stages.1.0.norm")
        remove_layernorm(self.model, "final_norm")
        options = SimpleNamespace(data_path="dataset/_canonical", lr=5e-5, batch_size=4, num_workers=0, checkpoint="original.pth")
        with tempfile.TemporaryDirectory() as directory:
            args = make_training_args(self.source, active_layernorms(self.model), options, directory)
            path = Path(directory) / "pruned.pth"
            export_checkpoint(path, self.source, self.model, args, 92.0, 0, {"method": "test"})
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            restored, _ = build_model(checkpoint)
            restored.load_state_dict(checkpoint["model"], strict=True)
            restored.eval()
            self.assertEqual(len(active_layernorms(restored)), 3)
            images = torch.rand(2, 3, 32, 32)
            torch.testing.assert_close(restored(images), self.model(images), rtol=0, atol=0)
            self.assertEqual(checkpoint["architecture"]["layernorm_blocks"], ["stages.0.0", "stages.2.0", "stages.3.0"])

    def test_exact_five_mode_reaches_target_below_accuracy_floor_and_preserves_source(self):
        args = copy.copy(self.args)
        args.depths = (2, 2, 2, 1)
        model = make_model(args)
        with torch.no_grad():
            model.head.bias.zero_()
        source = {"model": model.state_dict(), "architecture": architecture_metadata(args),
                  "args": vars(args), "scaler": {}, "epoch": 0, "best_val_accuracy": 95.0}
        dataset = torch.utils.data.TensorDataset(torch.zeros(2, 3, 32, 32), torch.zeros(2, dtype=torch.long))
        loader = torch.utils.data.DataLoader(dataset, batch_size=2)

        def fake_validate(current, *unused):
            accuracy = 95.0 if len(active_layernorms(current)) == 8 else 80.0 + current.head.bias[0].item()
            return {"accuracy": accuracy, "correct": 1, "samples": 2}

        def fake_train(current, *unused, **kwargs):
            with torch.no_grad():
                current.head.bias[0].add_(1.0)
            return {"loss": 1.0, "accuracy": 50.0}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "source.pth"
            torch.save(source, path)
            for force in (False, True):
                output = root / ("forced" if force else "standard")
                command = ["search", "--checkpoint", str(path), "--output_dir", str(output),
                           "--num_workers", "0", "--batch_size", "2", "--finetune_epochs", "1",
                           "--final_finetune_epochs", "1", "--max_finetune_attempts", "3"]
                if force:
                    command += ["--target_layernorms", "5"]
                with patch.object(sys, "argv", command), \
                     patch("search_layernorm_tradeoff.torch.cuda.is_available", return_value=False), \
                     patch("search_layernorm_tradeoff.build_loaders", return_value=(loader, loader, loader)), \
                     patch("search_layernorm_tradeoff.CIFAR10", return_value=dataset), \
                     patch("search_layernorm_tradeoff.validation_accuracy", side_effect=fake_validate), \
                     patch("search_layernorm_tradeoff.run_epoch", side_effect=fake_train), \
                     contextlib.redirect_stdout(io.StringIO()):
                    run_search()
                summary = json.loads((output / "search_summary.json").read_text())
                self.assertEqual(summary["layernorm_count"], 5 if force else 8)
                self.assertEqual(summary["finetune_attempts_used"], 3 if force else 0)
                if force:
                    self.assertTrue(summary["target_count_met"])
                    self.assertFalse(summary["validation_target_met"])
                    self.assertEqual(summary["stop_reason"], "target_layernorm_count_reached")
                    checkpoint = torch.load(output / "best_checkpoint.pth", map_location="cpu", weights_only=True)
                    restored, _ = build_model(checkpoint)
                    restored.load_state_dict(checkpoint["model"], strict=True)
                    self.assertEqual(len(active_layernorms(restored)), 5)
            unchanged = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(unchanged["model"]["head.bias"][0].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
