# ML Power Analysis

<div align="center">
  <img src="assets/overview.svg" alt="ML Power Analysis: model width and batch size experiments on Apple M5" width="1280" />
  <p><strong>Original hardware experiments · Reproducible analysis · Measured configuration selection</strong></p>
  <p><a href="#results">Results</a> · <a href="#quick-start">Quick start</a> · <a href="#configuration-advisor">Advisor</a> · <a href="#run-new-experiments">Run experiments</a> · <a href="#measurement-protocol">Protocol</a></p>
</div>

How much energy does a neural network need to reach a useful accuracy—and does
the fastest configuration also use the least energy?

This project measures that question on an **Apple M5 GPU**, varying MLP width and
training batch size on **MNIST** and **Fashion-MNIST**. It includes original result
archives, experiment scripts, power/activity processing, reproducible figures,
and a configuration advisor restricted to the settings actually evaluated.

| Experimental footprint | Recorded coverage |
|---|---|
| Configuration grid | 3 widths × 3 batches × 2 datasets = **18 configurations** |
| Initial training session | **54 runs**, three seeds per configuration |
| Energy follow-up | **54 seed/configuration blocks**, each at least 30 seconds |
| Repeated complete jobs | **2,986**, all reaching their validation target |
| Eligible energy blocks | **54/54**, with 99.902–99.984% sample coverage |

**Measurement scope:** energy is derived from macOS-estimated, system-wide
CPU-plus-GPU power. It excludes display, charger and other components. The three
seeds are the statistical repetitions; the jobs repeated inside each block
extend the measurement window and do not create thousands of independent seeds.

## Results

### The most efficient evaluated configuration

**Width 128, batch 512** has the lowest median estimated energy per complete
training job on both tasks at their specified validation targets.

| Dataset | Validation target | Best width / batch | Estimated J/job | Seconds/job | Energy reduction vs. baseline |
|---|---:|---|---:|---:|---:|
| MNIST | 95% | 128 / 512 | **1.929** | **0.207** | **36.39%** |
| Fashion-MNIST | 85% | 128 / 512 | **1.914** | **0.207** | **37.78%** |

The comparison baseline is **width 512, batch 128**, predeclared in the project
proposal. Values are medians of three seed-block averages. Targets differ by
dataset, so the similar joule values do not establish equal task difficulty.

<table>
  <tr>
    <td width="50%"><img src="figures/m5_energy.png" alt="Estimated energy per job by batch size and model width for both datasets" /></td>
    <td width="50%"><img src="figures/m5_time.png" alt="Time per complete job by batch size and model width for both datasets" /></td>
  </tr>
  <tr>
    <td><strong>Energy per completed job.</strong> Markers are seed-block medians; error bars show observed seed minima/maxima.</td>
    <td><strong>Time per completed job.</strong> Both plots use the same recurring-job boundary and logarithmic vertical axes.</td>
  </tr>
</table>

### Faster can consume more energy

At **width 512**, increasing batch size from **128 to 512** makes training jobs
faster on both datasets while increasing their estimated energy consumption.
The raw telemetry explains the trade-off: GPU active time and average power rise.

![Measured time, energy and power trade-off at width 512](assets/power_tradeoff.png)

| Dataset | Change in seconds/job | Change in J/job | CPU+GPU power: batch 128 → 512 | GPU active residency: batch 128 → 512 |
|---|---:|---:|---|---|
| MNIST | **−22.03%** | **+12.79%** | 8.74 → 12.69 W | 57.51 → 73.58% |
| Fashion-MNIST | **−22.37%** | **+11.81%** | 8.75 → 12.78 W | 57.67 → 73.74% |

The power increase outweighs the shorter duration. Active GPU frequency rises
only about 5%, while GPU power rises from roughly 5.8 W to 10.7 W. These signals
support an activity-related explanation; active residency is a busy-time measure,
not compute-unit occupancy or a memory/cache counter.

### Batch preference depends on width **and** dataset

| Model width | Lowest-energy batch: MNIST | Lowest-energy batch: Fashion-MNIST |
|---|---:|---:|
| 128 | 512 | 512 |
| 512 | 128 | 128 |
| 2048 | 512 | 128 |

At Fashion-MNIST width 2048, batch 128 uses **14.393 J/job**, versus
**24.780 J/job** at batch 512. A batch recommendation should therefore carry
its model and task conditions.

<details>
<summary><strong>Complete energy results: all nine configurations per dataset</strong></summary>

Median macOS-estimated CPU+GPU energy per complete recurring training job:

| Width | Batch | MNIST J/job | Fashion-MNIST J/job |
|---:|---:|---:|---:|
| 128 | 32 | 4.780 | 9.387 |
| 128 | 128 | 2.898 | 2.922 |
| 128 | 512 | **1.929** | **1.914** |
| 512 | 32 | 8.483 | 20.232 |
| 512 | 128 | 3.032 | 3.077 |
| 512 | 512 | 3.420 | 3.440 |
| 2048 | 32 | 26.436 | 52.684 |
| 2048 | 128 | 13.900 | 14.393 |
| 2048 | 512 | 12.581 | 24.780 |

Full-precision values, ranges and job counts are retained in
[`analysis/configuration_summary.csv`](analysis/configuration_summary.csv).

</details>

## Quick start

**Reproduce the analysis without a GPU.** From the repository root, use Python
3.10+ and install the analysis dependency in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python analyze_hardware.py
python make_readme_visuals.py
python -m unittest discover -s . -p 'test_*.py' -v
```

`analyze_hardware.py` verifies both original archive manifests and regenerates
configuration summaries, seed-block telemetry, metrics and figures. It checks
the expected grid, dataset/split identity, target attainment, sample coverage
and energy integration before producing results.

`make_readme_visuals.py` creates the overview graphic and the time/energy/power
comparison from verified summaries. No training, administrator privileges,
PyTorch installation or Apple GPU is needed for these commands.

## Configuration advisor

The advisor selects among evaluated configurations using the recorded dataset
target, an optional fixed width, and an optional median-time budget.

```bash
# Lowest median energy among all evaluated MNIST configurations
python advisor.py --dataset mnist

# Keep model width fixed
python advisor.py --dataset mnist --width 512

# Trade energy for speed within that width
python advisor.py --dataset mnist --width 512 --max-seconds 0.30

# An unsupported time budget returns no recommendation
python advisor.py --dataset mnist --max-seconds 0.20
```

| MNIST query | Selected width / batch | Estimated J/job | Seconds/job |
|---|---|---:|---:|
| No additional constraint | 128 / 512 | 1.929 | 0.207 |
| Width 512 | 512 / 128 | 3.032 | 0.346 |
| Width 512; median time ≤0.30 s | 512 / 512 | 3.420 | 0.270 |
| Median time ≤0.20 s | No supported recommendation | — | — |

JSON output includes the validation target, selected configuration, median
energy, seed-block energy range and median time. See the saved
[`advisor_examples.json`](analysis/advisor_examples.json).

A time budget applies to the **observed median**, not a guaranteed deadline.
The lookup does not predict untested hardware, targets or architectures.

## Run new experiments

New training requires an Apple Silicon Mac with an available PyTorch MPS backend.
The runner creates its own local environment and installs the training
dependencies. Dataset downloads require internet access.

From the repository root:

```bash
cd training

# Small pipeline check: reduced dataset, one configuration, one epoch
bash run_mac.sh --mode smoke

# Original full training grid: 54 runs
bash run_mac.sh --mode full

# Longer energy measurements: connect AC power first
bash run_mac.sh --energy
```

Run one command at a time. Keep the machine plugged in for the energy sweep,
leave Low Power Mode off, close heavy background applications and keep operating
conditions consistent. The wrapper uses `caffeinate` to prevent idle sleep.
It requests your password for `powermetrics`; Python runs under your user account.

The energy sweep checks AC power before and after each block. A block lasts at
least 30 seconds and three complete jobs, so the minimum block-measurement time
for the full grid is 27 minutes, plus setup, cooldown and final-job overshoot.

For a single-dataset follow-up:

```bash
bash run_mac.sh --energy --datasets mnist
```

New output is written to timestamped folders and ZIPs in `training/results/`.
The retained archives in `data/` stay unchanged. Ctrl+C packages completed
work; rerunning starts a new session rather than resuming. Smoke-test values
are diagnostic and should not be mixed into the full experiment.

## Measurement protocol

### Workload and controls

| Setting | Value |
|---|---|
| Platform | Apple M5 MacBook Pro; 10 CPU cores; 10 GPU cores; 16 GB RAM |
| Recorded software | macOS 27.0.1; PyTorch 2.15.0; MPS |
| Model | 784 inputs → two equal-width ReLU hidden layers → 10 logits |
| Widths / parameter counts | 128 / 118,282; 512 / 669,706; 2048 / 5,824,522 |
| Batch sizes | 32, 128, 512 |
| Optimizer | Adam; learning rate 0.001; FP32 |
| Split | Fixed random 55,000 training / 5,000 validation; split seed 1234 |
| Test set | Separate 10,000 examples; evaluated after stopping in the first session |
| Stopping | First epoch reaching 95% MNIST or 85% Fashion-MNIST validation accuracy; cap 10 epochs |
| Seeds | 0, 1, 2; seed reset before each fresh model |
| Power sampling | `powermetrics`, 500 ms intervals |

### Why there are two sessions

The initial 54 runs lasted **0.275–13.672 seconds**. A 500 ms sampling interval
looked reasonable during setup, but most jobs were too short for reliable
energy comparisons: **48/54** failed the minimum-sample rule. Their learning
curves, synchronized timings and test outcomes are retained, while those energy
estimates are excluded from rankings.

The follow-up executes repeated complete training jobs inside longer AC-powered
blocks. Every block meets the pre-existing **≥90% coverage and ≥10 samples** rule;
the observed blocks contain **60–83 samples** each. All **3,726** thermal samples
report nominal pressure, and no training/telemetry exception is recorded.

### Energy and timing boundary

For each block, the analysis integrates estimated CPU+GPU watts over overlapping
sample intervals, then divides by its number of complete jobs:

```text
block energy (J) = sum[(CPU watts + GPU watts) × overlapping seconds]
energy per job  = block energy / complete training jobs
time per job    = block elapsed seconds / complete training jobs
```

The block includes random-seed reset, model/optimizer initialization, training,
validation, synchronization and teardown. Download, transfer, warmup, cooldown,
test evaluation and disk writes are outside. Intervals are clipped to prevent
double-counting; uncovered gaps are not extrapolated.

Configuration medians and ranges are calculated across **three seed-block
averages**, so seeds that complete more repeated jobs do not receive extra
statistical weight. No confidence intervals or significance claims are inferred.

GPU active residency is weighted by covered interval duration. Active frequency
is weighted by estimated busy duration. The AC idle baseline is **0.789 W**
CPU+GPU, including **0 W GPU**; gross measured energy is the primary metric,
with idle-subtracted diagnostics kept separate.

### Scope and limitations

- These are **macOS power estimates**, not external wall-meter measurements or
  process-exclusive energy. Background CPU/GPU work can affect them.
- The first session ran on battery; the energy follow-up ran on AC. Their energy
  values and timing boundaries are kept separate.
- Targets are modest and reached in one to three initial-session epochs. The
  ranking need not hold for higher accuracy or longer training.
- The split is random, not stratified. Normalization uses fixed constants rather
  than statistics calculated exclusively from the training subset. A post hoc
  audit records actual subset statistics and hashes.
- The advisor is evaluated retrospectively. No independent held-out hardware
  confirmation or kernel/cache/memory-traffic profiling is claimed.
- Repeated jobs measure sustained recurring-workload cost. They do not expand
  the independent seed count beyond three per configuration.

The measured energy blocks total **13.945 kJ** over **1,697.68 seconds**. This is
block-level accounting, excluding setup/cooldown intervals and unmeasured laptop
components; configuration discovery itself has a cost.

## Repository map

```text
.
├── README.md
├── requirements.txt                # CPU-only analysis dependency
├── analyze_hardware.py             # Verify archives; reproduce metrics/figures
├── telemetry_analysis.py           # Align raw samples; integrate GPU activity
├── advisor.py                      # Constrained measured-configuration lookup
├── audit_preprocessing.py          # Optional CPU-only split/statistics audit
├── make_readme_visuals.py          # Rebuild README graphics
├── test_results.py                 # Rankings and advisor regression checks
├── test_telemetry_analysis.py       # Sample alignment and activity weighting
├── assets/                         # README overview and trade-off visual
├── figures/                        # Generated PNG result figures
├── analysis/                       # Full-precision derived CSV/JSON outputs
├── data/                           # Two untouched original experiment ZIPs
└── training/
    ├── requirements.txt
    ├── run_mac.sh                  # Environment, MPS check, telemetry permission
    ├── run_experiment.py           # Smoke / pilot / full isolated-run sweep
    ├── run_energy_blocks.py        # AC-powered recurring-job energy sweep
    ├── test_telemetry.py
    └── test_energy_blocks.py
```

### Data provenance

| Original artifact | Contents |
|---|---|
| [`20261212T233015Z_full.zip`](data/20261212T233015Z_full.zip) | Initial training runs, epochs, test outcomes, hardware/software metadata and raw power logs |
| [`20261212T234729_928710Z_energy_blocks_v2.zip`](data/20261212T234729_928710Z_energy_blocks_v2.zip) | Energy blocks, repeated jobs, epoch records, raw telemetry, code and checksums |

Each archive retains its original SHA-256 file manifest. Whole-archive hashes
are recorded in [`analysis/results.json`](analysis/results.json).

Useful derived outputs:

- [`configuration_summary.csv`](analysis/configuration_summary.csv): energy and
  time medians/ranges, job counts and initial-session test ranges.
- [`configuration_telemetry.csv`](analysis/configuration_telemetry.csv): power,
  activity, frequency and initial-session training throughput.
- [`block_telemetry.csv`](analysis/block_telemetry.csv): seed-level power/activity.
- [`verified_blocks.csv`](analysis/verified_blocks.csv): verified energy-block records.
- [`preprocessing_audit.json`](analysis/preprocessing_audit.json): fixed-split and
  training-subset statistics, explicitly computed post hoc.

The optional preprocessing audit needs torch/torchvision and cached dataset files:

```bash
training/.venv/bin/python audit_preprocessing.py --dataset-root training/datasets
```

### Tests

```bash
# Analysis tests: advisor behavior, observed rankings, telemetry alignment/weighting
python -m unittest discover -s . -p 'test_*.py' -v

# Runner tests: units, interval integration, AC checks and block completion rules
python -m unittest discover -s training -p 'test_*.py' -v
```

New hardware runs can vary with software, temperature, power mode and background
activity. Reanalysis of the retained measurements is separate from repeating the
physical experiment.

## Background

- [Tripp et al.: energy consumption and efficiency of dense neural networks](https://arxiv.org/abs/2403.08151)
- [You et al.: Zeus—GPU energy optimization for recurring training](https://www.usenix.org/conference/nsdi23/presentation/you)
- [Kingma and Ba: Adam](https://arxiv.org/abs/1412.6980)
- [Xiao et al.: Fashion-MNIST](https://arxiv.org/abs/1708.07747)
- [Apple: accelerated PyTorch training on Mac](https://developer.apple.com/metal/pytorch/)

## Team

**Jinay Shah · Maahi Patel · Ghazal Naeimi**  
Rice University · Computer System Architecture

ChatGPT/Codex supported code and documentation development; the experiment
readings come from actual runs and their retained telemetry.
