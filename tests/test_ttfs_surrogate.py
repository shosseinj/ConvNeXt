import unittest

import torch

from models.convnext import (
    Block, SpikingBlock, ContinuousTTFSConv2d, ConvNeXtSpiking,
    call_spiking_linear, configure_ttfs_surrogate, ttfs_upper_clamp,
)


class TTFSSurrogateTests(unittest.TestCase):
    def test_cutoff_keeps_exact_forward_and_supplies_leaky_backward(self):
        x = torch.tensor([-2.0, 0.5, 1.0, 3.0], requires_grad=True)
        output = ttfs_upper_clamp(x, 1.0, 0.05)
        self.assertTrue(torch.equal(output, torch.where(x < 1.0, x, 1.0)))
        output.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([1.0, 1.0, 0.05, 0.05]))

    def test_zero_slope_retains_exact_legacy_cutoff_gradient(self):
        x = torch.tensor([0.5, 1.0, 2.0], requires_grad=True)
        ttfs_upper_clamp(x, 1.0).sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([1.0, 0.0, 0.0]))

    def test_minimum_forward_ties_and_backward_gradient_conservation(self):
        block = SpikingBlock(Block(3), residual_operator="min")
        configure_ttfs_surrogate(block, 0.1)
        identity = torch.tensor([0.2, 0.8, 0.5], requires_grad=True)
        branch = torch.tensor([0.6, 0.3, 0.5], requires_grad=True)
        output = block.combine_residual(identity, branch)
        self.assertTrue(torch.equal(output, torch.minimum(identity, branch)))
        output.sum().backward()
        torch.testing.assert_close(identity.grad, torch.tensor([0.95, 0.05, 0.5]))
        torch.testing.assert_close(branch.grad, torch.tensor([0.05, 0.95, 0.5]))
        torch.testing.assert_close(identity.grad + branch.grad, torch.ones(3))

    def test_eval_uses_exact_minimum_gradient(self):
        block = SpikingBlock(Block(2))
        configure_ttfs_surrogate(block, 0.1)
        block.eval()
        identity = torch.tensor([0.2], requires_grad=True)
        branch = torch.tensor([1.0], requires_grad=True)
        block.combine_residual(identity, branch).sum().backward()
        self.assertEqual(branch.grad.item(), 0.0)

    def test_dead_spiking_branch_receives_weight_gradient(self):
        weight = torch.tensor([[5.0]], requires_grad=True)
        delay = torch.tensor([0.1], requires_grad=True)
        times = torch.tensor([[0.5]], requires_grad=True)
        block = SpikingBlock(Block(1))
        configure_ttfs_surrogate(block, 0.1)
        branch = call_spiking_linear(times, weight, delay, 0.0, 1.0, 0.1)
        output = block.combine_residual(torch.tensor([[0.2]]), branch)
        self.assertEqual(output.item(), torch.tensor(0.2).item())
        output.sum().backward()
        self.assertGreater(weight.grad.item(), 0.0)
        self.assertLess(delay.grad.item(), 0.0)

    def test_convolution_cutoff_leak_is_disabled_in_eval(self):
        conv = torch.nn.Conv2d(1, 1, 1, bias=False)
        conv.weight.data.fill_(5.0)
        layer = ContinuousTTFSConv2d(conv, init_delay=0.1)
        configure_ttfs_surrogate(layer, 0.05)
        x = torch.ones(1, 1, 1, 1)
        expected = layer(x).detach()
        layer(x).sum().backward()
        self.assertGreater(conv.weight.grad.item(), 0.0)
        layer.zero_grad(set_to_none=True)
        layer.eval()
        actual = layer(x)
        self.assertTrue(torch.equal(expected, actual))
        actual.sum().backward()
        self.assertEqual(conv.weight.grad.item(), 0.0)

    def test_model_forward_and_checkpoint_keys_are_unchanged(self):
        model = ConvNeXtSpiking(
            num_classes=10, depths=(1, 1, 1, 1), dims=(4, 8, 16, 32),
            cifar_stem=True, dw_kernel_size=3, downsample_kernel_size=3,
            ttfs_norm_mode="none", final_score_norm=False,
            dwconv_mode="ttfs", downsample_mode="ttfs",
        )
        keys = set(model.state_dict())
        x = torch.rand(2, 3, 32, 32)
        baseline = model(x).detach()
        configure_ttfs_surrogate(model, 0.05)
        self.assertEqual(keys, set(model.state_dict()))
        self.assertFalse(any(isinstance(m, torch.nn.LayerNorm) for m in model.modules()))
        self.assertTrue(torch.equal(baseline, model(x).detach()))
        model.eval()
        self.assertTrue(torch.equal(baseline, model(x).detach()))

    def test_invalid_slope_is_rejected(self):
        with self.assertRaises(ValueError):
            configure_ttfs_surrogate(torch.nn.Identity(), -0.1)
        with self.assertRaises(ValueError):
            configure_ttfs_surrogate(torch.nn.Identity(), 1.1)


if __name__ == "__main__":
    unittest.main()
