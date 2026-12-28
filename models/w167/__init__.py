"""W167 CIFAR-10 variant of the project's continuous TTFS ConvNeXt."""

import json
from pathlib import Path

from models.convnext import register_local_model
from train_continuous_ttfs_cifar10_32x32_stem1 import (
    architecture_metadata, args_parser, make_model,
)


def load_spec():
    return json.loads(Path(__file__).with_name("W167.json").read_text(encoding="utf-8"))


def w167_args():
    """Resolve the supplied preset in the same format as the TTFS model builder."""
    spec = load_spec()
    arch = spec["architecture"]
    args = args_parser(["--dataset", "cifar10", "--experiment_name", "W167"])
    vars(args).update(spec["reference_args"])
    for key in (
        "dwconv_mode", "downsample_mode", "residual_operator", "force_positive_weights",
        "force_positive_pointwise_weights", "pointwise_weight_parameterization",
        "pw2_mode", "ttfs_norm_mode", "final_score_norm", "normalization_type",
    ):
        setattr(args, key, arch[key])
    # Keep the stage 0 slot even though it has no residual blocks.
    args.depths = tuple(arch["depths"])
    args.dims = tuple(arch["dims"])
    args.dw_kernel_size = arch["depthwise_kernel_size"]
    args.layernorm_blocks = tuple(arch["layernorm_blocks"])
    args.stage_delays = ",".join(map(str, arch["stage_delays"]))
    if architecture_metadata(args) != arch:
        raise ValueError("The TTFS builder's architecture does not match W167.json")
    return args


@register_local_model
def convnext_w167(pretrained=False, *, in_chans=3, num_classes=10,
                  pretrained_cfg=None, pretrained_cfg_overlay=None, cache_dir=None):
    """Build the fixed W167 layout. Inputs are encoded RGB spike times."""
    if pretrained or pretrained_cfg or pretrained_cfg_overlay:
        raise ValueError("W167 has no bundled pretrained weights")
    if in_chans != 3 or num_classes != 10:
        raise ValueError("W167 requires RGB input and a 10-class head")
    return make_model(w167_args())
