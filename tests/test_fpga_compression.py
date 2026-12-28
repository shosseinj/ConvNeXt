import copy
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evaluate_ttfs_cifar10_tta import build_model
from finalize_fpga_recovery import meets_accuracy_requirement
from models.convnext import DynamicTanh
from prepare_fpga_compression import compact_checkpoint, model_cost
from train_continuous_ttfs_cifar10_32x32_stem1 import (
    actual_stage_delays, architecture_metadata, args_parser, build_optimizer,
    make_model, run_epoch, validate_resume_architecture,
)
from train_dyt import convert_checkpoint


class FPGACompressionTests(unittest.TestCase):
    def test_accuracy_gate_rejects_even_one_lost_test_image_or_inferior_validation(self):
        summary = {"tta": False, "validation": {"accuracy": 93.8, "samples": 5000},
                   "test": {"accuracy": 93.13, "samples": 10000}}
        self.assertTrue(meets_accuracy_requirement(summary, 93.8, 93.13))
        for section, accuracy in (("test", 93.12), ("validation", 93.78)):
            changed = copy.deepcopy(summary)
            changed[section]["accuracy"] = accuracy
            self.assertFalse(meets_accuracy_requirement(changed, 93.8, 93.13))
        summary["tta"] = True
        self.assertFalse(meets_accuracy_requirement(summary, 93.8, 93.13))

    def setUp(self):
        torch.manual_seed(42)
        self.args = args_parser(["--experiment_name", "fpga_test"])
        self.args.dims, self.args.depths = (4, 8, 16, 32), (2, 1, 3, 1)
        self.args.normalization_type = "dyt"
        self.args.ttfs_norm_mode = "score_layernorm"
        self.args.final_score_norm = True
        self.args.drop_path = self.args.head_dropout = 0.0
        self.model = make_model(self.args).eval()
        self.source = {"architecture": architecture_metadata(self.args),
                       "args": copy.deepcopy(vars(self.args)), "model": copy.deepcopy(self.model.state_dict()),
                       "epoch": 18}

    def remove_blocks(self):
        for name in ("stages.0.0", "stages.0.1", "stages.2.1"):
            self.model.set_submodule(name, nn.Identity())

    def test_compaction_preserves_bypassed_model_predictions_and_has_no_empty_slots(self):
        self.remove_blocks()
        checkpoint, compact = compact_checkpoint(self.model, self.source)
        compact.eval()
        x = torch.rand(3, 3, 32, 32)
        torch.testing.assert_close(compact(x), self.model(x), rtol=0, atol=0)
        self.assertEqual([len(stage) for stage in compact.stages], [0, 1, 2, 1])
        self.assertFalse(any(isinstance(block, nn.Identity) for stage in compact.stages for block in stage))
        self.assertEqual(sum(isinstance(m, DynamicTanh) for m in compact.modules()), 5)
        self.assertEqual(self.source["architecture"]["depths"], [2, 1, 3, 1])
        self.assertEqual(checkpoint["architecture"]["depths"], [0, 1, 2, 1])

    def test_nonfinal_removed_block_renumbers_weights_and_norm_selection_correctly(self):
        self.remove_blocks()
        checkpoint, _ = compact_checkpoint(self.model, self.source)
        torch.testing.assert_close(checkpoint["model"]["stages.2.1.pw1.weight"],
                                   self.source["model"]["stages.2.2.pw1.weight"], rtol=0, atol=0)
        self.assertIn("stages.2.1", checkpoint["architecture"]["layernorm_blocks"])
        self.assertNotIn("stages.2.2", checkpoint["architecture"]["layernorm_blocks"])
        restored, _ = build_model(checkpoint)
        restored.load_state_dict(checkpoint["model"], strict=True)

    def test_cost_counts_real_removal_and_preserves_input_shape(self):
        original = model_cost(self.model)
        self.remove_blocks()
        _, compact = compact_checkpoint(self.model, self.source)
        cost = model_cost(compact)
        self.assertEqual(cost["blocks"], 4)
        self.assertEqual(cost["dyt_count"], 5)
        self.assertEqual(cost["layernorm_count"], 0)
        self.assertLess(cost["parameters"], original["parameters"])
        self.assertLess(cost["dense_macs_per_image"], original["dense_macs_per_image"])
        self.assertLess(cost["dyt_elements_per_image"], original["dyt_elements_per_image"])
        self.assertEqual(actual_stage_delays(compact)[0], {"stage": 0, "mid": None, "out": None})

    def test_existing_dyt_source_is_not_recalibrated_or_reinitialized(self):
        self.remove_blocks()
        checkpoint, compact = compact_checkpoint(self.model, self.source)
        restored = convert_checkpoint(checkpoint)
        for name, value in compact.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)

    def test_training_compact_model_with_empty_first_stage_updates_weights(self):
        self.remove_blocks()
        checkpoint, student = compact_checkpoint(self.model, self.source)
        args = copy.copy(self.args)
        for key, value in checkpoint["args"].items():
            setattr(args, key, value)
        args.mixup_alpha = args.cutmix_alpha = args.random_erasing = 0.0
        args.print_freq = 1000
        validate_resume_architecture(checkpoint, args)
        images = torch.rand(4, 3, 32, 32)
        loader = DataLoader(TensorDataset(images, torch.tensor([0, 1, 2, 3])), batch_size=2)
        teacher, _ = build_model(self.source)
        teacher.load_state_dict(self.source["model"], strict=True)
        teacher.requires_grad_(False).eval()
        before = student.head.weight.detach().clone()
        optimizer = build_optimizer(student, args)
        metrics = run_epoch(student, loader, nn.CrossEntropyLoss(), torch.device("cpu"), args,
                            optimizer, torch.amp.GradScaler("cuda", enabled=False), teacher=teacher)
        self.assertTrue(torch.isfinite(torch.tensor(metrics["loss"])))
        self.assertFalse(torch.equal(student.head.weight, before))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))


if __name__ == "__main__":
    unittest.main()
