#!/usr/bin/env python3
"""Long-window M5 energy follow-up. Repetitions are not independent seeds."""
import argparse
import datetime as dt
import hashlib
import itertools
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time
import traceback
import zipfile

from run_experiment import (ROOT, Telemetry, add_energy, command_output,
                            integrate, write_csv, write_json)


def require_ac():
    source = command_output(["/usr/bin/pmset", "-g", "batt"])
    if source.get("returncode") != 0 or "Now drawing from 'AC Power'" not in source.get("stdout", ""):
        raise RuntimeError("Connect your Mac to AC power before continuing. " + source.get("stdout", ""))
    return source


def block_is_finished(elapsed_s, jobs, minimum_s, minimum_jobs):
    return elapsed_s >= minimum_s and jobs >= minimum_jobs


def summarize_blocks(blocks):
    summary = []
    keys = sorted({(b["dataset"], b["width"], b["batch_size"]) for b in blocks})
    for dataset, width, batch in keys:
        rr = [b for b in blocks if (b["dataset"], b["width"], b["batch_size"]) == (dataset, width, batch)]
        good = [b for b in rr if b.get("status") == "completed"
                and b.get("energy_quality") == "usable_estimate"
                and b["successful_jobs"] == b["jobs"]]
        s = {"dataset": dataset, "width": width, "batch_size": batch,
             "completed_seed_blocks": sum(b.get("status") == "completed" for b in rr),
             "eligible_seed_blocks": len(good),
             "seeds": ";".join(str(b["seed"]) for b in rr),
             "jobs": sum(b["jobs"] for b in rr),
             "successful_jobs": sum(b["successful_jobs"] for b in rr)}
        for key in ("estimated_cpu_gpu_j_per_job", "block_s_per_job"):
            values = [b[key] for b in good]
            for name, fn in (("median", statistics.median), ("min", min), ("max", max)):
                s[name + "_" + key] = fn(values) if values else None
        summary.append(s)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", choices=["mnist", "fashion_mnist"], default=["mnist", "fashion_mnist"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--block-seconds", type=float, default=30)
    ap.add_argument("--max-epochs", type=int, default=10)
    ap.add_argument("--interval-ms", type=int, default=500)
    ap.add_argument("--idle-seconds", type=float, default=20)
    ap.add_argument("--cooldown-seconds", type=float, default=3)
    args = ap.parse_args()
    if args.block_seconds < 20 or args.idle_seconds < 10 or args.interval_ms < 100 or args.max_epochs < 1 or args.cooldown_seconds < 0:
        ap.error("Use >=20 s blocks, >=10 s idle, >=100 ms samples, positive epochs and nonnegative cooldown.")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.datasets)) != len(args.datasets):
        ap.error("Seeds and datasets must be distinct.")
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("Native Apple Silicon Mac/Python required.")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise SystemExit("Unset PYTORCH_ENABLE_MPS_FALLBACK.")
    ac = require_ac()
    import torch
    import torchvision
    from torchvision.datasets import MNIST, FashionMNIST
    if not torch.backends.mps.is_available():
        raise SystemExit("MPS unavailable.")
    torch.set_num_threads(4)
    device = torch.device("mps")
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    folder = ROOT / "results" / (stamp + "_energy_blocks_v2")
    folder.mkdir(parents=True, exist_ok=False)
    jobs = list(itertools.product(args.datasets, [128, 512, 2048], [32, 128, 512], args.seeds))
    random.Random(55402).shuffle(jobs)
    hardware = command_output(["/usr/sbin/system_profiler", "SPHardwareDataType", "SPDisplaysDataType"])
    hardware["stdout"] = "\n".join(l for l in hardware.get("stdout", "").splitlines()
                                        if not any(k in l.lower() for k in ("serial number", "uuid", "udid")))
    metadata = {"protocol": "energy_blocks_v2", "created_utc": stamp, "args": vars(args),
                "python": sys.version, "torch": torch.__version__, "torchvision": torchvision.__version__,
                "platform": platform.platform(), "device": "mps", "hardware": hardware,
                "power_source_start": ac, "power_settings": command_output(["/usr/bin/pmset", "-g"]),
                "packages": command_output([sys.executable, "-m", "pip", "freeze"]),
                "planned_blocks": len(jobs), "job_order": jobs, "order_seed": 55402,
                "targets": {"mnist": .95, "fashion_mnist": .85}, "cpu_threads": 4,
                "optimizer": "Adam", "learning_rate": .001, "dtype": "float32",
                "measurement_boundary": "Repeated fresh-model training jobs. Includes RNG reset, model/optimizer initialization, shuffling, train/validation, synchronization and teardown. Excludes transfer, warmup, cooldown, final test and disk writes.",
                "repetitions": "Same seed reset for every job in a block. Repetitions amortize measurement boundaries; independent seed count is three, not the job count.",
                "block_rule": "Run complete jobs until both >=block_seconds and >=3 jobs. Never pad with sleeping. Duration may overshoot to finish the final job.",
                "metric": "System-wide macOS CPU+GPU estimated energy integrated over block / completed jobs; not identical to v1 training-only per-job boundary.",
                "alignment": "Reported sample duration, approximate monotonic receipt-time end; no interpolation over uncovered gaps.",
                "test_set": "Not used in this energy follow-up; original full sweep contains final test accuracy."}
    for file in (Path(__file__), ROOT / "run_experiment.py"):
        (folder / file.name).write_bytes(file.read_bytes())
    metadata["code_sha256"] = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                                for name in ("run_energy_blocks.py", "run_experiment.py")}
    write_json(folder / "metadata.json", metadata)
    cache = {}
    print("Loading the same 55,000/5,000 fixed train/validation split...", flush=True)
    for name in args.datasets:
        cls = MNIST if name == "mnist" else FashionMNIST
        data = cls(str(ROOT / "datasets"), train=True, download=True)
        order = torch.randperm(len(data), generator=torch.Generator().manual_seed(1234))
        ti, vi = order[:55000], order[55000:]
        x = data.data.reshape(-1, 784).float().div(255)
        mean, std = (.1307, .3081) if name == "mnist" else (.2860, .3530)
        x.sub_(mean).div_(std)
        cache[name] = (x[ti], data.targets[ti].long(), x[vi], data.targets[vi].long())
        metadata.setdefault("data", {})[name] = {
            "train_n": len(ti), "validation_n": len(vi),
            "split_indices_sha256": hashlib.sha256(ti.numpy().tobytes() + vi.numpy().tobytes()).hexdigest(),
            "raw_pixels_sha256": hashlib.sha256(data.data.numpy().tobytes()).hexdigest(),
            "raw_labels_sha256": hashlib.sha256(data.targets.numpy().tobytes()).hexdigest(),
            "mean": mean, "std": std}
    write_json(folder / "metadata.json", metadata)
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
            for off in range(0, len(y), 1024):
                correct += (model(x[off:off+1024]).argmax(1) == y[off:off+1024]).sum()
        return correct.item() / len(y)
    blocks, repetitions, epoch_rows = [], [], []
    tel = Telemetry(folder, args.interval_ms)
    idle_start = idle_end = None
    error = None
    try:
        tel.start()
        print(f"Recording {args.idle_seconds:g}s idle baseline...", flush=True)
        idle_start = time.monotonic()
        time.sleep(args.idle_seconds)
        idle_end = time.monotonic()
        time.sleep(1.2)
        if integrate(tel.samples, idle_start, idle_end, "cpu_gpu_w")["coverage"] < .90:
            raise RuntimeError("Insufficient baseline power data; send this archive for diagnosis.")
        for index, (name, width, batch, seed) in enumerate(jobs, 1):
            ac = require_ac()
            if tel.proc.poll() is not None:
                raise RuntimeError("Power collector exited.")
            block_id = f"{name}_w{width}_b{batch}_s{seed}"
            print(f"[{index}/{len(jobs)}] {block_id}: measuring >= {args.block_seconds:g}s and >=3 complete jobs...", flush=True)
            x, y, vx, vy = [a.to(device) for a in cache[name]]
            warm = model_for(width)
            opt = torch.optim.Adam(warm.parameters(), lr=.001)
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(warm(x[:batch]), y[:batch])
                loss.backward()
                opt.step()
            sync()
            del warm, opt, loss
            torch.mps.empty_cache()
            time.sleep(args.cooldown_seconds)
            target = metadata["targets"][name]
            block = {"block_id": block_id, "dataset": name, "width": width, "batch_size": batch,
                     "seed": seed, "target": target, "status": "running", "jobs": 0,
                     "successful_jobs": 0, "ac_before_block": True,
                     "start_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
            blocks.append(block)
            sync()
            start = time.monotonic()
            block["start_s"] = start
            count, successes = 0, 0
            while True:
                js = time.monotonic()
                torch.manual_seed(seed)
                model = model_for(width)
                opt = torch.optim.Adam(model.parameters(), lr=.001)
                generator = torch.Generator().manual_seed(seed + 10000)
                attained = False
                for epoch in range(1, args.max_epochs + 1):
                    model.train()
                    perm = torch.randperm(len(y), generator=generator).to(device)
                    for off in range(0, len(y), batch):
                        ids = perm[off:off+batch]
                        opt.zero_grad(set_to_none=True)
                        loss = torch.nn.functional.cross_entropy(model(x[ids]), y[ids])
                        loss.backward()
                        opt.step()
                    val = accuracy(model, vx, vy)
                    sync()
                    epoch_rows.append({"block_id": block_id, "repetition": count+1, "epoch": epoch,
                                       "validation_accuracy": val, "job_elapsed_s": time.monotonic()-js})
                    if val >= target:
                        attained = True
                        break
                del opt, model, perm, ids, loss
                sync()
                je = time.monotonic()
                count += 1
                successes += int(attained)
                repetitions.append({"block_id": block_id, "repetition": count,
                                    "seed": seed, "epochs": epoch, "validation_accuracy": val,
                                    "target_reached": attained, "start_s": js, "end_s": je,
                                    "duration_s": je-js})
                block.update({"jobs": count, "successful_jobs": successes})
                if block_is_finished(je-start, count, args.block_seconds, 3):
                    break
            block.update({"end_s": je, "duration_s": je-start, "status": "completed",
                          "block_s_per_job": (je-start)/count})
            block["ac_after_block"] = "Now drawing from 'AC Power'" in command_output(["/usr/bin/pmset", "-g", "batt"]).get("stdout", "")
            if not block["ac_after_block"]:
                block["status"] = "invalid_power_source_change"
                raise RuntimeError("AC power disconnected during block. Completed earlier blocks are preserved.")
            print(f"  {count} jobs, {successes} reached target, block {je-start:.1f}s", flush=True)
            write_json(folder / "blocks.json", blocks)
            write_csv(folder / "jobs.csv", repetitions)
            write_csv(folder / "epochs.csv", epoch_rows)
            del x, y, vx, vy
            torch.mps.empty_cache()
        time.sleep(1.5)
    except BaseException as e:
        error = traceback.format_exc()
        (folder / "error.txt").write_text(error)
        print(f"Stopped: {e}. Saving partial results...", flush=True)
    finally:
        tel.stop()
        idle = {k: integrate(tel.samples, idle_start, idle_end, k)
                for k in ("cpu_w", "gpu_w", "cpu_gpu_w", "combined_w")} if idle_end is not None else {}
        write_json(folder / "idle_baseline.json", idle)
        for b in blocks:
            if "end_s" in b:
                add_energy(b, tel.samples, idle)
                energy = b["cpu_gpu_estimated_energy_j"]
                b["estimated_cpu_gpu_j_per_job"] = energy / b["jobs"] if energy is not None else None
                gpu = b["gpu_estimated_energy_j"]
                b["estimated_gpu_j_per_job"] = gpu / b["jobs"] if gpu is not None else None
            if b["status"] == "running":
                b["status"] = "interrupted"
        write_json(folder / "blocks.json", blocks)
        write_csv(folder / "blocks.csv", blocks)
        write_csv(folder / "jobs.csv", repetitions)
        write_csv(folder / "epochs.csv", epoch_rows)
        write_csv(folder / "power_samples.csv", tel.samples)
        write_csv(folder / "summary.csv", summarize_blocks(blocks))
        metadata.update({"finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                         "completed_blocks": sum(b["status"] == "completed" for b in blocks),
                         "error": error, "telemetry_error": tel.error,
                         "power_source_end": command_output(["/usr/bin/pmset", "-g", "batt"]),
                         "thermal_end": command_output(["/usr/bin/pmset", "-g", "therm"])})
        write_json(folder / "metadata.json", metadata)
        write_json(folder / "sha256_manifest.json", {
            str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.iterdir()) if p.is_file()})
        archive = folder.with_suffix(".zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(folder.iterdir()):
                if p.is_file():
                    z.write(p, str(Path(folder.name) / p.name))
        print(f"\nCompleted {metadata['completed_blocks']}/{len(jobs)} blocks.\nSEND THIS NEW ZIP: {archive}", flush=True)
    return 1 if error else 0


if __name__ == "__main__":
    sys.exit(main())
