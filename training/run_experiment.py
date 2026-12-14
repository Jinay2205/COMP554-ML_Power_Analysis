#!/usr/bin/env python3
"""Real Apple Silicon MLP experiments; never substitutes missing power values.

Run through run_mac.sh. Power is a system-wide macOS estimate, not wall energy.
Only the main() function imports torch, so telemetry parsing can be tested alone.
"""
import argparse
import csv
import datetime as dt
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import statistics
import subprocess
import sys
import threading
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parent
HEADER = re.compile(r"^\*+\s*Sampled system activity.*?\(([\d.]+)ms elapsed\)")
POWER = re.compile(r"^\s*(CPU|GPU|ANE|Combined Power \(CPU \+ GPU \+ ANE\)) Power:\s*([\d.]+)\s*(mW|W)\s*$")
# Combined Power already contains the word Power before its parenthesis.
COMBINED = re.compile(r"^\s*Combined Power \(CPU \+ GPU \+ ANE\):\s*([\d.]+)\s*(mW|W)\s*$")


def parse_power_block(lines, end_s, elapsed_s):
    sample = {"start_s": end_s - elapsed_s, "end_s": end_s, "elapsed_s": elapsed_s}
    for line in lines:
        m = POWER.match(line)
        if m:
            sample[m[1].lower() + "_w"] = float(m[2]) / (1000 if m[3] == "mW" else 1)
        c = COMBINED.match(line)
        if c:
            sample["combined_w"] = float(c[1]) / (1000 if c[2] == "mW" else 1)
    if "cpu_w" in sample and "gpu_w" in sample:
        sample["cpu_gpu_w"] = sample["cpu_w"] + sample["gpu_w"]
    return sample


def integrate(samples, start, end, key):
    """Integrate reported sample-average W over overlapping intervals, in J.

    Receipt-time alignment is approximate. Clip intervals to avoid double-counting
    small scheduling/stream-delivery overlaps; uncovered time is never invented.
    """
    joules, covered, last = 0.0, 0.0, start
    count = 0
    for s in sorted(samples, key=lambda x: x["end_s"]):
        if key not in s:
            continue
        a, b = max(start, last, s["start_s"]), min(end, s["end_s"])
        if b > a:
            joules += (b - a) * s[key]
            covered += b - a
            last = b
            count += 1
    return {"energy_j": joules if count else None, "coverage": covered / (end-start),
            "sample_count": count, "average_w": joules / covered if covered else None}


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def command_output(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return {"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except Exception as e:
        return {"error": str(e)}


class Telemetry:
    def __init__(self, folder, interval_ms):
        self.folder, self.interval_ms = folder, interval_ms
        self.samples, self.proc, self.error = [], None, None
        self.stop_refresh = threading.Event()

    def start(self):
        cmd = ["/usr/bin/sudo", "-n", "/usr/bin/powermetrics", "--samplers",
               "cpu_power,gpu_power,thermal", "-i", str(self.interval_ms), "-b", "1"]
        self.err = (self.folder / "powermetrics_stderr.txt").open("w")
        self.raw = (self.folder / "powermetrics_raw.txt").open("w", buffering=1)
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=self.err,
                                     text=True, bufsize=1)
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()
        self.refresh = threading.Thread(target=self.keep_sudo, daemon=True)
        self.refresh.start()
        time.sleep(3)
        if self.proc.poll() is not None:
            raise RuntimeError("powermetrics stopped. Read powermetrics_stderr.txt; run sudo -v and retry.")

    def keep_sudo(self):
        while not self.stop_refresh.wait(30):
            subprocess.run(["/usr/bin/sudo", "-n", "-v"], capture_output=True)

    def read(self):
        lines, end, elapsed = [], None, None
        try:
            for line in self.proc.stdout:
                received = time.monotonic()
                self.raw.write(line)
                m = HEADER.match(line)
                if m:
                    if end is not None:
                        self.samples.append(parse_power_block(lines, end, elapsed))
                    lines, end, elapsed = [], received, float(m[1]) / 1000
                else:
                    lines.append(line.rstrip())
            if end is not None:
                self.samples.append(parse_power_block(lines, end, elapsed))
        except Exception:
            self.error = traceback.format_exc()

    def stop(self):
        if self.proc and self.proc.poll() is None:
            # sudo forwards termination to its command; never kill unrelated jobs.
            subprocess.run(["/usr/bin/sudo", "-n", "/bin/kill", "-TERM", str(self.proc.pid)],
                           capture_output=True, timeout=10)
            try:
                self.proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.error = "Could not stop powermetrics automatically. Its PID is %s" % self.proc.pid
                print(self.error, flush=True)
        self.stop_refresh.set()
        if hasattr(self, "thread"):
            self.thread.join(timeout=3)
        for name in ("raw", "err"):
            f = getattr(self, name, None)
            if f and (name != "raw" or not getattr(self, "thread", None) or not self.thread.is_alive()):
                f.close()


def add_energy(row, samples, idle):
    for key in ("gpu_w", "cpu_w", "cpu_gpu_w", "combined_w"):
        m = integrate(samples, row["start_s"], row["end_s"], key)
        prefix = key.removesuffix("_w")
        row[prefix + "_estimated_energy_j"] = m["energy_j"]
        row[prefix + "_sample_coverage"] = m["coverage"]
        row[prefix + "_samples"] = m["sample_count"]
        row[prefix + "_average_w"] = m["average_w"]
    cov = row["cpu_gpu_sample_coverage"]
    count = row["cpu_gpu_samples"]
    row["energy_quality"] = ("usable_estimate" if cov >= .90 and count >= 10 else
                             "short_or_incomplete" if count else "unavailable")
    baseline = idle.get("cpu_gpu_w", {}).get("average_w")
    energy = row["cpu_gpu_estimated_energy_j"]
    # No extrapolation across uncovered time; idle subtraction uses covered time.
    row["cpu_gpu_idle_subtracted_j"] = (energy - baseline * cov * row["duration_s"]
                                         if baseline is not None and energy is not None else None)


def summarize(folder, rows):
    summary = []
    groups = {}
    for r in rows:
        if r.get("status") == "completed":
            groups.setdefault((r["dataset"], r["width"], r["batch_size"]), []).append(r)
    for (dataset, width, batch), rr in sorted(groups.items()):
        good = [r for r in rr if r["target_reached"] and r["energy_quality"] == "usable_estimate"]
        s = {"dataset": dataset, "width": width, "batch_size": batch,
             "completed_runs": len(rr), "target_reached_runs": sum(r["target_reached"] for r in rr),
             "usable_successful_energy_runs": len(good),
             "median_time_to_target_s": statistics.median([r["duration_s"] for r in good]) if good else None,
             "median_cpu_gpu_estimated_energy_to_target_j": statistics.median(
                 [r["cpu_gpu_estimated_energy_j"] for r in good]) if good else None}
        summary.append(s)
    write_csv(folder / "summary.csv", summary)
    # Save plots if matplotlib is installed. Their title preserves measurement scope.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for dataset in sorted({r["dataset"] for r in summary}):
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for width in sorted({r["width"] for r in summary if r["dataset"] == dataset}):
                ss = [r for r in summary if r["dataset"] == dataset and r["width"] == width
                      and r["median_cpu_gpu_estimated_energy_to_target_j"] is not None]
                if ss:
                    ax.plot([r["batch_size"] for r in ss],
                            [r["median_cpu_gpu_estimated_energy_to_target_j"] for r in ss],
                            marker="o", label=f"width {width}")
            ax.set(xlabel="Batch size", ylabel="Median CPU + GPU estimated energy (J)",
                   title=f"{dataset}: observed successful runs; macOS power estimates")
            if ax.lines:
                ax.legend()
            fig.tight_layout()
            fig.savefig(folder / f"energy_{dataset}.png", dpi=160)
            plt.close(fig)
    except ImportError:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["smoke", "pilot", "full"], default="pilot")
    ap.add_argument("--datasets", nargs="+", choices=["mnist", "fashion_mnist"])
    ap.add_argument("--max-epochs", type=int, default=10)
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--interval-ms", type=int, default=500)
    ap.add_argument("--cooldown-s", type=float, default=3)
    ap.add_argument("--idle-s", type=float, default=15)
    args = ap.parse_args()
    if args.max_epochs < 1 or args.interval_ms < 100 or args.cooldown_s < 0 or args.idle_s < 1:
        ap.error("Invalid epoch count, sample interval, cooldown, or idle duration.")
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("This script requires an Apple Silicon Mac with native arm64 Python.")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise SystemExit("Unset PYTORCH_ENABLE_MPS_FALLBACK to avoid hidden CPU fallback.")
    import torch
    import torchvision
    from torchvision.datasets import MNIST, FashionMNIST
    if not torch.backends.mps.is_available():
        raise SystemExit("MPS is unavailable. Check the Python architecture, macOS and PyTorch installation.")
    device = torch.device("mps")
    torch.set_num_threads(4)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = ROOT / "results" / (stamp + "_" + args.mode)
    folder.mkdir(parents=True, exist_ok=False)
    datasets = args.datasets or (["mnist", "fashion_mnist"] if args.mode == "full" else ["mnist"])
    seeds = args.seeds if args.seeds is not None else ([0, 1, 2] if args.mode == "full" else [0])
    if len(set(seeds)) != len(seeds):
        ap.error("Seeds must be distinct.")
    widths, batches = ([128], [128]) if args.mode == "smoke" else ([128, 512, 2048], [32, 128, 512])
    max_epochs = 1 if args.mode == "smoke" else args.max_epochs
    jobs = list(itertools.product(datasets, widths, batches, seeds))
    random.Random(554).shuffle(jobs)
    metadata = {"created_utc": stamp, "args": vars(args), "python": sys.version,
                "torch": torch.__version__, "torchvision": torchvision.__version__,
                "platform": platform.platform(), "device": "mps", "cpu_threads": 4,
                "training_dtype": "float32", "optimizer": "Adam", "learning_rate": .001,
                "split_seed": 1234, "job_order_seed": 554, "jobs": jobs,
                "targets": {"mnist": .95, "fashion_mnist": .85},
                "protocol": "Two hidden ReLU layers; FP32; resident device dataset; validation every epoch; stop at first target or epoch cap.",
                "boundary": "Training + validation + shuffle/loop overhead; excludes download, transfer, model setup, warmup, final test, cooldown.",
                "power_boundary": "System-wide macOS estimated CPU + GPU power, not whole-device AC power and not process-attributed.",
                "alignment": "Sample receipt monotonic time minus reported interval; approximate boundary alignment, 500ms default.",
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "hardware": command_output(["/usr/sbin/system_profiler", "SPHardwareDataType", "SPDisplaysDataType"]),
                "power_settings": command_output(["/usr/bin/pmset", "-g"]),
                "power_source": command_output(["/usr/bin/pmset", "-g", "batt"]),
                "packages": command_output([sys.executable, "-m", "pip", "freeze"])}
    # Remove unique hardware identifiers before packaging; chip/memory/GPU stay.
    hardware_text = metadata["hardware"].get("stdout", "")
    metadata["hardware"]["stdout"] = "\n".join(
        line for line in hardware_text.splitlines()
        if not any(word in line.lower() for word in ("serial number", "uuid", "udid")))
    write_json(folder / "metadata.json", metadata)
    Path(folder / "run_experiment.py").write_bytes(Path(__file__).read_bytes())
    cache = {}
    print("Downloading/loading datasets before any measured interval...", flush=True)
    for name in datasets:
        cls = MNIST if name == "mnist" else FashionMNIST
        train = cls(str(ROOT / "datasets"), train=True, download=True)
        test = cls(str(ROOT / "datasets"), train=False, download=True)
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(1234))
        ti, vi = order[:55000], order[55000:]
        if args.mode == "smoke":
            ti, vi = ti[:2048], vi[:1024]
        x = train.data.reshape(-1, 784).float().div(255)
        tx = test.data.reshape(-1, 784).float().div(255)
        # MNIST and Fashion-MNIST canonical per-dataset normalization constants.
        mean, std = (.1307, .3081) if name == "mnist" else (.2860, .3530)
        x.sub_(mean).div_(std)
        tx.sub_(mean).div_(std)
        cache[name] = (x[ti], train.targets[ti].long(), x[vi], train.targets[vi].long(), tx, test.targets.long())
        metadata.setdefault("data", {})[name] = {
            "train_n": len(ti), "validation_n": len(vi), "test_n": len(test),
            "split_indices_sha256": hashlib.sha256(ti.numpy().tobytes() + vi.numpy().tobytes()).hexdigest(),
            "raw_pixels_sha256": hashlib.sha256(train.data.numpy().tobytes()).hexdigest(),
            "raw_labels_sha256": hashlib.sha256(train.targets.numpy().tobytes()).hexdigest(),
            "normalization_mean": mean, "normalization_std": std}
    write_json(folder / "metadata.json", metadata)
    rows, epochs, telemetry = [], [], Telemetry(folder, args.interval_ms)
    run_error = None
    idle_start = idle_end = None
    def sync():
        torch.mps.synchronize()
    def model_for(width):
        return torch.nn.Sequential(torch.nn.Linear(784, width), torch.nn.ReLU(),
                                   torch.nn.Linear(width, width), torch.nn.ReLU(),
                                   torch.nn.Linear(width, 10)).to(device)
    def accuracy(model, x, y):
        model.eval()
        correct = torch.zeros((), device=device, dtype=torch.long)
        with torch.inference_mode():
            for offset in range(0, len(y), 1024):
                correct += (model(x[offset:offset+1024]).argmax(1) == y[offset:offset+1024]).sum()
        return correct.item() / len(y)
    try:
        telemetry.start()
        print(f"Recording idle power for {args.idle_s:g} seconds...", flush=True)
        idle_start = time.monotonic()
        time.sleep(args.idle_s)
        idle_end = time.monotonic()
        time.sleep(1.2)  # Let the collector finalize the last baseline sample.
        check = integrate(telemetry.samples, idle_start, idle_end, "cpu_gpu_w")
        if check["coverage"] < .80:
            raise RuntimeError("Cannot parse sufficient CPU/GPU power samples. Send the saved raw/stderr files before running the full sweep.")
        for index, (name, width, batch, seed) in enumerate(jobs, 1):
            if telemetry.proc.poll() is not None:
                raise RuntimeError("powermetrics exited during the sweep.")
            run_id = f"{name}_w{width}_b{batch}_s{seed}"
            print(f"\n[{index}/{len(jobs)}] {run_id}", flush=True)
            x, y, vx, vy, testx, testy = [a.to(device) for a in cache[name]]
            # Warm up same tensor shapes, then discard this model and optimizer.
            torch.manual_seed(seed)
            warm = model_for(width)
            warmopt = torch.optim.Adam(warm.parameters(), lr=.001)
            for _ in range(3):
                warmopt.zero_grad(set_to_none=True)
                torch.nn.functional.cross_entropy(warm(x[:batch]), y[:batch]).backward()
                warmopt.step()
            sync()
            del warmopt, warm
            torch.mps.empty_cache()
            time.sleep(args.cooldown_s)
            torch.manual_seed(seed)
            model = model_for(width)
            opt = torch.optim.Adam(model.parameters(), lr=.001)
            shuffle = torch.Generator().manual_seed(seed + 10000)
            target = metadata["targets"][name]
            row = {"run_id": run_id, "dataset": name, "width": width, "batch_size": batch,
                   "seed": seed, "mode": args.mode, "parameters": sum(p.numel() for p in model.parameters()),
                   "target": target, "max_epochs": max_epochs, "train_n": len(y),
                   "validation_n": len(vy), "target_reached": False, "status": "running",
                   "start_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
            sync()
            start = time.monotonic()
            row["start_s"] = start
            rows.append(row)
            max_tensor_bytes, max_driver_bytes = 0, 0
            for epoch in range(1, max_epochs + 1):
                sync()
                es = time.monotonic()
                model.train()
                perm = torch.randperm(len(y), generator=shuffle).to(device)
                loss_sum = torch.zeros((), device=device)
                for off in range(0, len(y), batch):
                    ids = perm[off:off+batch]
                    opt.zero_grad(set_to_none=True)
                    loss = torch.nn.functional.cross_entropy(model(x[ids]), y[ids])
                    loss.backward()
                    opt.step()
                    loss_sum += loss.detach() * len(ids)
                sync()
                train_end = time.monotonic()
                train_loss = loss_sum.item() / len(y)
                val_accuracy = accuracy(model, vx, vy)
                sync()
                ee = time.monotonic()
                # Epoch-boundary observations are not allocator lifetime peaks.
                tensor_bytes = torch.mps.current_allocated_memory()
                driver_bytes = torch.mps.driver_allocated_memory()
                max_tensor_bytes = max(max_tensor_bytes, tensor_bytes)
                max_driver_bytes = max(max_driver_bytes, driver_bytes)
                epochs.append({"run_id": run_id, "epoch": epoch, "start_s": es, "end_s": ee,
                               "duration_s": ee-es, "train_s": train_end-es,
                               "train_examples_per_s": len(y)/(train_end-es),
                               "train_loss": train_loss, "validation_accuracy": val_accuracy,
                               "cumulative_s": ee-start, "tensor_allocated_bytes": tensor_bytes,
                               "driver_allocated_bytes": driver_bytes})
                print(f"  epoch {epoch:2d}: val={val_accuracy:.4f}, elapsed={ee-start:.1f}s", flush=True)
                if val_accuracy >= target:
                    row["target_reached"] = True
                    break
            # End at last validation completion, excluding console output after it.
            end = ee
            row.update({"end_s": end, "duration_s": end-start, "epochs": epoch,
                        "validation_accuracy": val_accuracy, "status": "completed",
                        "max_epoch_boundary_tensor_bytes": max_tensor_bytes,
                        "max_epoch_boundary_driver_bytes": max_driver_bytes})
            row["test_accuracy"] = accuracy(model, testx, testy)
            sync()
            # Persist raw timing/learning data after every run, even if interrupted later.
            write_json(folder / "runs.json", rows)
            write_csv(folder / "epochs.csv", epochs)
            del model, opt, x, y, vx, vy, testx, testy, perm, loss, loss_sum
            torch.mps.empty_cache()
            time.sleep(args.cooldown_s)
        time.sleep(1.5)
    except BaseException as e:
        run_error = traceback.format_exc()
        (folder / "error.txt").write_text(run_error)
        print(f"\nStopped: {type(e).__name__}: {e}\nPartial results will be packaged.", flush=True)
    finally:
        telemetry.stop()
        write_csv(folder / "power_samples.csv", telemetry.samples)
        idle = {}
        if idle_start is not None and idle_end is not None:
            idle = {k: integrate(telemetry.samples, idle_start, idle_end, k)
                    for k in ("cpu_w", "gpu_w", "cpu_gpu_w", "combined_w")}
        write_json(folder / "idle_baseline.json", idle)
        for r in rows:
            if r.get("status") == "completed":
                add_energy(r, telemetry.samples, idle)
            else:
                r["status"] = "interrupted"
        for e in epochs:
            add_energy(e, telemetry.samples, idle)
        write_json(folder / "runs.json", rows)
        write_csv(folder / "runs.csv", rows)
        write_csv(folder / "epochs.csv", epochs)
        summarize(folder, rows)
        metadata["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        metadata["completed"] = sum(r.get("status") == "completed" for r in rows)
        metadata["planned"] = len(jobs)
        metadata["error"] = run_error
        metadata["telemetry_error"] = telemetry.error
        metadata["thermal_end"] = command_output(["/usr/bin/pmset", "-g", "therm"])
        write_json(folder / "metadata.json", metadata)
        manifest = {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(folder.rglob("*")) if p.is_file()}
        write_json(folder / "sha256_manifest.json", manifest)
        archive = folder.with_suffix(".zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(folder.rglob("*")):
                if p.is_file():
                    z.write(p, str(Path(folder.name) / p.relative_to(folder)))
        print(f"\nCompleted {metadata['completed']}/{len(jobs)} runs.\nSEND THIS ZIP: {archive}", flush=True)
    return 1 if run_error else 0


if __name__ == "__main__":
    sys.exit(main())
