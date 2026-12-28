"""Write per-layer resource counts for the folded spike-time models."""

import csv
import json
import math
import torch
from .model import LAYOUTS, SpikeNet, spec, cost
from .quantize import pack
from .train import ROOT, write_json


def estimate(name):
    depths, dims, expansion = spec(name)
    model = SpikeNet(depths, dims, expansion).folded()
    cfg = dict(depths=depths, dims=dims, expansion=expansion)
    packed = pack(model, cfg)
    rows = []
    h, c = 32, 3
    for layer, p in packed["layers"].items():
        w = p["kernel"]
        n = w.shape[0]
        head = layer == "head"
        first = not head and layer.endswith(".0.conv") and ".branch." not in layer
        skip = 0 if head or first else dims[int(layer.split(".")[1])] * h * h
        inp = h * h * c
        if head:
            h = 1
        elif first and layer.split(".")[1] != "0":
            h //= 2
        out = h * h * n
        kind = (
            "classifier"
            if head
            else "transition" if first else "depthwise" if w.shape[1] == 1 else "pointwise"
        )
        # Upper estimate for the largest concurrent maps in a layer-at-a-time
        # implementation. Share the residual with the input on the depthwise layer.
        live = inp + out + (skip if kind == "pointwise" else 0)
        rows.append(
            dict(
                layer=layer,
                kind=kind,
                in_channels=c,
                out_channels=n,
                output_side=h,
                macs=h * h * w.numel(),
                int8_weights_bytes=w.numel(),
                multiplier_and_offset_bytes=8 * n,
                output_elements=out,
                skip_bytes=skip,
                live_map_bytes=live,
            )
        )
        c = n
    out_dir = ROOT / name
    out_dir.mkdir(exist_ok=True, parents=True)
    with (out_dir / "layers.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    size = packed["payload_bytes"]
    macs = sum(r["macs"] for r in rows)
    maps = max(r["live_map_bytes"] for r in rows)
    assert cost(model)["macs"] == macs
    assert sum(r["int8_weights_bytes"] + r["multiplier_and_offset_bytes"] for r in rows) == size
    return dict(
        **cfg,
        **cost(model),
        payload_bytes=size,
        peak_live_maps_bytes=maps,
        ideal_combined_bytes=size + maps,
        ideal_4KiB_blocks=math.ceil((size + maps) / 4096),
        peak_layer_weight_bytes=max(r["int8_weights_bytes"] for r in rows),
        macs_by_kind={
            k: sum(r["macs"] for r in rows if r["kind"] == k)
            for k in ("transition", "pointwise", "depthwise", "classifier")
        },
        compute_only_ms_128_macs_100mhz=macs / (128 * 100000)
    )


if __name__ == "__main__":
    # Use only already initialized runs so directory creation never blocks training.
    info = {name: estimate(name) for name in LAYOUTS if (ROOT / name / "config.json").exists()}
    print(json.dumps(info, indent=2))
    write_json(ROOT / "budget.json", info)
