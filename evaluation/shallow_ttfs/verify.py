"""Rebuild all validation winners, verify folding, then score the fixed candidates."""

import json
import statistics
import time
import torch
from evaluation.compact_ttfs.finish import data, load
from evaluation.compact_ttfs.train import write_json
from evaluation.strong_ttfs.teacher import ROOT as STRONG
from .train import ROOT, evaluate
from .model import encode, SpikeNet, LAYOUTS, cost
from .quantize import pack, Simulator, accuracy


def read(path):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


@torch.inference_mode()
def prepare(name, images, labels):
    out = ROOT / name
    ck = read(out / "best.pth")
    cfg = ck["config"]
    rows = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == list(range(1, cfg["epochs"] + 1))
    assert ck["epoch"] == max(rows, key=lambda r: r["accuracy"])["epoch"]
    args = dict(depths=cfg["depths"], dims=cfg["dims"], expansion=cfg["expansion"])
    assert tuple(args["depths"]) == LAYOUTS[name]
    model = SpikeNet(**args).eval()
    model.load_state_dict(ck["model"], strict=True)
    folded = model.folded()
    info = cost(folded)
    assert all(v == cfg[k] for k, v in info.items())
    torch.save(
        dict(model=folded.state_dict(), architecture=args, config=cfg, epoch=ck["epoch"]),
        out / "folded.pth",
    )
    deploy = SpikeNet(**args, deploy=True).eval()
    deploy.load_state_dict(read(out / "folded.pth")["model"], strict=True)
    torch.save(pack(deploy, cfg), out / "int8.pth")
    packed = read(out / "int8.pth")
    model.cuda()
    deploy.cuda()
    diff = 0.0
    for raw in images.split(128):
        x = encode(raw)
        a, b = model(x), deploy(x)
        diff = max(diff, (a - b).abs().max().item())
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        Simulator(packed, "cpu")(images[:8].cpu()),
        Simulator(packed)(images[:8]).cpu(),
        rtol=0,
        atol=0,
    )
    val = evaluate(deploy, images, labels)
    assert abs(val["accuracy"] - ck["validation"]["accuracy"]) < 0.5
    info.update(
        **args,
        epoch=ck["epoch"],
        training_parameters=cfg["training_parameters"],
        training_validation=ck["validation"],
        validation=val,
        quantized_validation=accuracy(packed, images, labels),
        max_logit_delta_after_folding=diff,
        int8_bytes=packed["payload_bytes"]
    )
    print(name, info, flush=True)
    return deploy, packed, info


@torch.inference_mode()
def benchmark(models):
    t = torch.rand(1, 3, 32, 32, device="cuda")
    records = {name: [] for name in models}
    for model in models.values():
        for _ in range(40):
            z = model(t)
        assert z.isfinite().all() and z.shape == (1, 10)
    torch.cuda.synchronize()
    order = list(models)
    for i in range(200):
        for name in order:
            start = time.perf_counter_ns()
            models[name](t)
            torch.cuda.synchronize()
            records[name].append((time.perf_counter_ns() - start) / 1e6)
        order = order[1:] + order[:1]
    result = dict(
        device=torch.cuda.get_device_name(),
        samples=200,
        warmup=40,
        batch=1,
        mode="FP32 PyTorch eager, synchronized wall clock, pre-encoded input on GPU",
    )
    for name, samples in records.items():
        result[name] = dict(
            median_ms=statistics.median(samples), p90_ms=statistics.quantiles(samples, n=10)[8]
        )
    return result


def main():
    assert not (ROOT / "summary.json").exists()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(42)
    images, labels = data(True)
    trials = {name: prepare(name, images[:5000], labels[:5000]) for name in LAYOUTS}
    # Rank by the simulated deployment precision on the validation partition only.
    selected = max(
        trials,
        key=lambda n: (trials[n][2]["quantized_validation"]["accuracy"], -trials[n][2]["macs"]),
    )
    print("Selected by 8-bit validation", selected, flush=True)
    write_json(
        ROOT / "selection.json",
        dict(selected=selected, trials={n: t[2] for n, t in trials.items()}),
    )
    models = {n: t[0] for n, t in trials.items()}
    models["eight"] = load(STRONG / "student/best.pth")[0]
    latency = benchmark(models)
    images, labels = data(False)
    for name, (model, packed, info) in trials.items():
        info["test"] = evaluate(model, images, labels)
        info["quantized_test"] = accuracy(packed, images, labels)
        print(name, info["test"], info["quantized_test"], flush=True)
    summary = dict(
        selected=selected,
        selection="Highest 8-bit validation accuracy then lowest MACs",
        depths=trials[selected][2]["depths"],
        test=trials[selected][2]["quantized_test"],
        trials={n: t[2] for n, t in trials.items()},
        latency=latency,
    )
    write_json(ROOT / "summary.json", summary)
    print(latency, flush=True)


if __name__ == "__main__":
    main()
