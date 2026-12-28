import copy
import sys
import unittest
from unittest.mock import patch

import torch

from evaluate_ttfs_cifar10_tta import build_model
from train_continuous_ttfs_cifar10_32x32_stem1 import (
    architecture_metadata, args_parser, make_model, validate_resume_architecture,
)


class SelectiveLayerNormTests(unittest.TestCase):
    def make_args(self):
        with patch.object(sys, "argv", ["train", "--experiment_name", "selective_norm"]):
            args = args_parser()
        args.dims = (4, 8, 16, 32)
        args.depths = (1, 1, 1, 1)
        args.head_dropout = 0.0
        return args

    def test_legacy_normalization_defaults_are_preserved(self):
        args = self.make_args()
        self.assertEqual(sum(isinstance(m, torch.nn.LayerNorm) for m in make_model(args).modules()), 0)
        self.assertNotIn("layernorm_blocks", architecture_metadata(args))
        args.ttfs_norm_mode = "score_layernorm"
        args.final_score_norm = True
        self.assertEqual(sum(isinstance(m, torch.nn.LayerNorm) for m in make_model(args).modules()), 5)

    def test_one_selected_layernorm_is_restored_by_evaluator_and_resume(self):
        args = self.make_args()
        args.layernorm_blocks = ("stages.1.0",)
        model = make_model(args).eval()
        norms = [name for name, module in model.named_modules() if isinstance(module, torch.nn.LayerNorm)]
        self.assertEqual(norms, ["stages.1.0.norm"])
        checkpoint = {"architecture": architecture_metadata(args), "args": vars(args), "model": model.state_dict()}
        restored, _ = build_model(checkpoint)
        restored.load_state_dict(checkpoint["model"], strict=True)
        restored.eval()
        validate_resume_architecture(checkpoint, args)
        x = torch.rand(2, 3, 32, 32)
        torch.testing.assert_close(model(x), restored(x), rtol=0, atol=0)

    def test_norm_added_without_changing_existing_parameter_values(self):
        args = self.make_args()
        original = make_model(args)
        args.layernorm_blocks = ("stages.1.0",)
        target = make_model(args)
        result = target.load_state_dict(original.state_dict(), strict=False)
        self.assertEqual(set(result.missing_keys), {"stages.1.0.norm.weight", "stages.1.0.norm.bias"})
        self.assertEqual(result.unexpected_keys, [])
        for key, value in original.state_dict().items():
            self.assertTrue(torch.equal(value, target.state_dict()[key]))

    def test_invalid_and_duplicate_blocks_are_rejected(self):
        args = self.make_args()
        for names in [("stages.9.0",), ("stages.1.0", "stages.1.0")]:
            args.layernorm_blocks = names
            with self.assertRaises(ValueError):
                make_model(args)

    def test_resume_rejects_changing_selected_blocks(self):
        args = self.make_args()
        args.layernorm_blocks = ("stages.1.0",)
        checkpoint = {"architecture": architecture_metadata(args)}
        target = copy.copy(args)
        target.layernorm_blocks = ("stages.2.0",)
        with self.assertRaisesRegex(ValueError, "architecture"):
            validate_resume_architecture(checkpoint, target)


if __name__ == "__main__":
    unittest.main()
