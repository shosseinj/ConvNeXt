"""Read-only local monitor for the Variant D training run. Run with python monitor/variant_d.py."""

import json
import math
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "results/cifar10/variant_d/seed_42"
PORT = 8765


def compact(group="compact_ttfs"):
    root = RUN.parents[1] / group / "seed_42"
    trials = []
    latest = {}
    for path in sorted(root.glob("*/history.jsonl"), key=lambda p:p.stat().st_mtime):
        config = json.loads(path.with_name('config.json').read_text())
        if config.get("training_only"):
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines(keepends=True)
                if line.endswith('\n')]
        if not rows:
            continue
        blocks = sum(config['depths'])
        phase = config.get("phase", "Frozen prefix")
        dims = " / ".join(map(str, config["dims"]))
        label = f"{blocks} blocks · {dims} · {phase}"
        trials.append(dict(blocks=blocks, phase=phase,params=config['parameters'], initial=rows[0]['accuracy'],
                           best=max(r['accuracy'] for r in rows),epoch=rows[-1]['epoch'],
                           epochs=config['epochs'],width=dims,depths=' / '.join(map(str,config['depths']))))
        status = "completed" if len(rows) == config['epochs'] else "running"
        if status=="running" and time.time()-path.stat().st_mtime > 180:
            status="no recent updates"
        latest = dict(label=label, rows=rows, trials=trials, epoch=rows[-1]['epoch'],
                      epochs=config['epochs'],status=status,baseline=config.get('baseline'))
    if (root/'summary.json').exists():
        result=json.loads((root/'summary.json').read_text())
        latest['selected']=dict(blocks=sum(result['depths']),accuracy=result['test']['accuracy'])
        if group=="shallow_ttfs":
            winner=result['trials'][result['selected']]
            latest['selected']['dims']=' / '.join(map(str,winner['dims']))
            latest['selected']['depths']=' / '.join(map(str,winner['depths']))
    return latest


def alternatives():
    path = HERE.parent / "evaluation/variant_d/recovery.log"
    trials = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.startswith("{"):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            blocks = sum(row["depths"])
            trial = trials.setdefault(blocks, dict(blocks=blocks, params=row["parameters"],
                                                   initial=row["val_accuracy"], best=0))
            trial["best"] = max(trial["best"], row["val_accuracy"])
            trial["epoch"] = row["epoch"]
    return list(trials.values())


def metrics():
    config = json.loads((RUN / "config.json").read_text())
    rows = []
    for line in (RUN / "train_log.jsonl").read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:  # The trainer can be appending the last line.
            continue
        rows.append(dict(epoch=row["epoch"] + 1, accuracy=row["val_accuracy"],
                         loss=row["val_loss"], train=row["train_accuracy"]))
    report = json.loads((RUN / "experiment_report.json").read_text())
    status = report["experiment"]["status"]
    log = RUN / "training.log"
    if status in ("running", "resumed") and time.time() - log.stat().st_mtime > 180:
        status = "no recent updates"
    # Progress within the current epoch is independent of completed validation results.
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 32768))
        lines = stream.read().decode(errors="replace").splitlines()
    iteration = 0
    epoch = rows[-1]["epoch"] if rows else 0
    for line in reversed(lines):
        if line.startswith("Epoch == "):
            epoch = int(line.split()[-1]) + 1
            break
        if not iteration and line.startswith('{"phase": "train"'):
            try:
                iteration = json.loads(line)["iteration"]
            except json.JSONDecodeError:
                continue
    if status == "paused" and rows:
        epoch = rows[-1]["epoch"]
    summary = RUN.parents[1] / "variant_d_alternatives/seed_42/summary.json"
    selected = None
    if summary.exists():
        result = json.loads(summary.read_text())
        selected = dict(blocks=sum(result["pilot"]["depths"]), accuracy=result["test"]["accuracy"])
    return dict(rows=rows, trials=alternatives(), selected=selected, status=status.replace("_", " "), epoch=epoch,
                epochs=config["epochs"], iteration=iteration,
                batches=math.ceil(report["dataset"]["train_sample_count"] / config["batch_size"]))


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("Host") not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}"):
            return self.send_error(403)
        if self.path in ("/", "/compact","/depth","/strong","/shallow"):
            data = (HERE / "variant_d.html").read_bytes()
            mime = "text/html"
        elif self.path in ("/metrics","/compact-metrics","/depth-metrics","/strong-metrics","/shallow-metrics"):
            data = json.dumps({"/metrics":metrics,"/compact-metrics":compact,"/depth-metrics":lambda:compact("depth_ttfs"),
                               "/strong-metrics":lambda:compact("strong_ttfs"),
                               "/shallow-metrics":lambda:compact("shallow_ttfs")}[self.path](), allow_nan=False).encode()
            mime = "application/json"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
