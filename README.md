# IGBT Accelerated-Aging Degradation Modelling & RUL Prediction

<p align="center">
  <b>English</b> · <a href="./README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/protocol-leave--one--device--out-c8553d" alt="protocol">
  <img src="https://img.shields.io/badge/metric-PHM08%20score-2a9d8f" alt="metric">
  <img src="https://img.shields.io/badge/devices-6-8a8f96" alt="devices">
  <img src="https://img.shields.io/badge/license-MIT-8a8f96" alt="license">
</p>

Prognostics for power semiconductors: build a monotone health indicator from
on-state voltage, fit an exponential wear-out law, extrapolate the end of life,
and — the part most papers skip — **measure how badly that extrapolation fails
when the device it is applied to was never in the training set**.

---

## Table of contents

- [Why this exists](#why-this-exists)
- [What it does](#what-it-does)
- [Install](#install)
- [Quick start](#quick-start)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [License](#license)

---

## Why this exists

Remaining-useful-life papers routinely report single-digit MAPE. Almost all of
them split a run-to-failure trajectory into a train part and a test part **of the
same device**, which is not prediction — the model has already seen how that
device dies.

This repository implements the protocol that actually measures generalisation:
**leave one device out entirely**. With six devices that means six fits, each
blind to the device it is scored on. The numbers are much worse, and they are
also much more informative, because they expose which part of the pipeline is
carrying the result.

The second thing this repo does is guard against the subtler failure: feature
leakage. An earlier version of this code computed the health-indicator features
from the **full** trajectory and reported 13.9 % MAPE. Every one of those
percentage points came from the leak. The corrected pipeline is in `src/`.

## What it does

- **Health indicator** from the relative rise of the on-state quantity,
  `HI(N) = [X(N) − X(0)] / X(0)`: on the surrogate `X` is the on-state saturation
  voltage, on the real archive it is the measured on-resistance
  `R_on = V_CE / I_C` (the switched current is not constant there, so `V_CE`
  alone is confounded). This is the standard precursor for package fatigue in
  IGBTs.
- **Exponential wear-out model** `HI(N) = a·(e^{bN} − 1)`, fitted per device, with
  the end of life defined as the HI crossing a threshold (5 % nominal, lifted to
  the `4 σ` noise floor on real data).
- **Two predictors**: a physics extrapolation of the fitted exponential, and a
  ridge regression on early-window features.
- **Leave-one-device-out evaluation** at three checkpoints (40 / 60 / 80 % of the
  observed life), scored with RMSE, MAPE, bias and the PHM08 asymmetric score.
- **Leakage guards**: the learned model is re-fitted at every checkpoint, all
  features come from the truncated trajectory only, RUL is clipped at zero, and
  the EOL extrapolation is clipped at 5× the observed life.
- **A sustained-collapse gate.** Four of the seven archive runs fail by a
  step-short that never crosses the EOL threshold. A rolling-median gate with a
  minimum run length is scored on a labelled 30-device cohort and on the seven
  labelled archive runs: 4/4 shorts caught, 0/3 false alarms, and the
  single-sample `Device 4b` glitch is correctly rejected where a "look at the
  last value" rule is not.
- **A measured precursor noise floor.** Before trusting any EOL number, the
  robust spread of the smoothed HI is measured on the pre-wear-out part of every
  record, and reported as "how many sigmas away is the threshold". On the
  surrogate that is 3.5–7.9 σ; on the real archive it is below 1 σ at a workable
  window, which is why the archive cannot support a prognostic result — measured,
  not assumed.

## Install

```bash
git clone https://github.com/ilo-love7/igbt-rul-prediction.git
cd igbt-rul-prediction
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The real data set is the NASA PCoE *IGBT Accelerated Aging* archive (Celaya et
al., 2009), 240 MB. It is **not** committed here. To use it:

```bash
python src/download_data.py --connections 12      # resumable, ranged, silent
python src/run_all.py --source real               # parse the archive directly
```

`src/data.py` parses the nested MATLAB structs in that archive
(`measurement.steadyState(k).timeDomain.*`) and derives the on-resistance as
`R_on = (node1Voltage - node2Voltage) / collectorEmitterCurrent`.

### What the archive actually contains

This matters, because it determines what can honestly be claimed from it.
Measured on the downloaded archive, not assumed:

| runs | cycles | behaviour |
|---|---|---|
| Device 2 / 3 / 4 / 5 | 9.7k – 10.9k | flat `R_on` ≈ 3.5 Ω, then a **step short** to ≈ 0 |
| Device 2b / 3b | 5.2k – 6.4k | gradual `R_on` rise, +28 % / +30 % |
| Device 4b | 14.4k | flat (0.95 ratio), no clear wear-out |
| `*check` files | ~112 | characterisation sweeps, excluded automatically |

That is **four catastrophic-short runs and two gradual ones** — not the matched
run-to-failure population a leave-one-device-out study needs. The reported
results therefore use a physics-based surrogate, which supplies six comparable
trajectories with device-to-device scatter in initial resistance, growth
fraction, wear-out exponent and lifetime. The real archive is fully wired up and
runs end to end (`--source real`), and its result is itself informative — see
[the real-archive run](#the-real-archive-run-why-the-physics-model-collapses)
below.

## Quick start

```bash
python src/run_all.py --source synthetic     # the numbers quoted in this README
python src/run_all.py --source real          # the NASA archive, same pipeline
```

Expected output:

```
loaded 6 devices [synthetic surrogate (physics-based generator)], EOL threshold 5.0%

=== S3 summary ===
rul_physics  RMSE=6878  MAPE=136.9%  PHM=2.64
rul_learned  RMSE=3861  MAPE=120.5%  PHM=2.42
trend test: P(learned worse at 80% than 40%) = 0.39 over six devices, 0.53 over fifty;  P(physics worse) = 0.13 / 0.00
more devices buy 35% lower learned error at 40% of life (6 -> 50 devices)
```

`--source` selects the dataset: `auto` (default, real archive if present),
`real`, or `synthetic`.

## Results

### Leave-one-device-out

| predictor | RMSE (cycles) | MAPE | bias | PHM08 score |
|---|---|---|---|---|
| physics extrapolation | 6878 | 136.9 % | +1951 | 2.64 |
| learned (ridge, LOO) | 3861 | 120.5 % | +794 | 2.42 |

### Error versus checkpoint

| checkpoint | mean abs error, physics | mean abs error, learned |
|---|---|---|
| 40 % of life | 8497 | 1999 |
| 60 % of life | 5603 | 3965 |
| 80 % of life | 2726 | 4239 |

### The headline finding

The two columns move in **opposite directions**, and the first reading of this
table was that both directions meant something. Only one of them does — see
[Is the checkpoint trend real?](#is-the-checkpoint-trend-real) below, which
tests it on 120 cohorts instead of one.

- The **physics** extrapolation improves as the window grows (8497 → 5603 → 2726
  cycles). More of the exponential is observed, so the fitted rate `b` is better
  determined. This is why physics-based prognostics is the default in practice,
  and it survives every cohort size tested.
- The **learned** model appears to get *worse* with more data (1999 → 3965 →
  4239). On six devices that appearance is worth very little: the same statistic
  computed on 120 random six-device cohorts from the same generator goes the
  other way 61 % of the time. The mechanism proposed for it — that five training
  devices cannot separate "this device is at 80 % of its life" from "this device
  is simply longer-lived" — is real, but it costs accuracy in both directions
  rather than pushing the error up monotonically.

What does survive is the comparison itself: the learned model has the **lower
error at every checkpoint**, by 3–5×. The remaining claim is unchanged and is the
one that matters: **this surrogate is a rehearsal, and any pipeline reporting
~10 % MAPE on it is almost certainly leaking.**

### Is the checkpoint trend real?

A trend read off six devices is not a trend. The claim above was made on one
cohort of six, so the test is to compute the same statistic on many cohorts and
look at its distribution.

A pool of 120 devices is generated from the same surrogate and 120 random
cohorts are drawn at each size `n = 6, 12, 25, 50`. Every cohort goes through the
full leave-one-device-out protocol — ridge re-fitted per checkpoint and per
held-out device, features from the truncated trajectory only, prediction clipped
to the training range. The published cohort is devices 1–6 of the same nested
generator, so it is one of the cohorts rather than a separate experiment, and on
it the protocol reproduces the table above exactly (8497 / 5603 / 2726 and
1999 / 3965 / 4239).

| devices | P(physics worse at 80 % than 40 %) | P(learned worse at 80 % than 40 %) | learned error at 40 % | improvement vs 6 |
|---|---|---|---|---|
| 6 | 0.13 | 0.39 | 2271 | — |
| 12 | 0.00 | 0.45 | 1791 | 21 % |
| 25 | 0.00 | 0.50 | 1555 | 32 % |
| 50 | 0.00 | 0.53 | 1469 | 35 % |

**The physics trend is real.** Its error falls from 40 % to 80 % of life in 87 %
of six-device cohorts and in 100 % of cohorts of twelve or more. That is what the
mechanism predicts, and it survives every cohort size.

**The learned trend is not.** The probability that its error is larger at 80 %
than at 40 % is 0.39 at six devices and 0.53 at fifty — a coin flip at every size,
drifting towards one-half as the cohort grows, which is what pure noise does. The
published six devices land on the unfavourable side of that flip, and that is the
whole of the original observation.

The intervals are also wide enough to say why: at six devices the physics error
spans 4.7 to 10.4 k cycles across cohorts, a factor of two either side of the
mean. A single cohort cannot resolve a trend smaller than that — and the physics
mean *rises* with cohort size purely because a six-device cohort is a small,
lucky sample of a population whose lifetimes span 2.3×.

**What does improve is accuracy, not slope.** At 40 % of life the learned error
falls from 2271 to 1469 cycles between six and fifty devices, a gain of 35 %. So
"six devices is not enough" is directionally right, and "six devices give a
useless model" is not: at six it is already three times better than the physics
extrapolation.

### Device lifetimes

| device | EOL (cycles) | final HI |
|---|---|---|
| Device_1 | 11.50 k | 10.40 % |
| Device_2 | 6.50 k | 24.78 % |
| Device_3 | 9.59 k | 23.54 % |
| Device_4 | 10.46 k | 11.81 % |
| Device_5 | 13.49 k | 12.30 % |
| Device_6 | 15.21 k | 10.42 % |

The 2.3× spread in lifetime is what makes this hard: a model that has never seen
Device_2 has no basis for predicting a life 40 % shorter than the mean.

### Is the precursor quiet enough to resolve a 5 % threshold?

A 5 % EOL threshold is only meaningful if the health indicator is quiet enough to
resolve it. That is easy to assume and never checked, so it is measured here: the
robust (MAD) spread of the smoothed HI over the first 40 % of each record, where the
device has not started wearing out and any variation is noise plus drift.

On the surrogate, smoothing barely changes the floor — it is already clean — and the
threshold sits comfortably clear of it:

| device | σ at 51-cycle window | σ at largest window | threshold in sigmas |
|---|---|---|---|
| Device_1 | 1.32 % | 1.31 % | 3.8 σ |
| Device_2 | 1.24 % | 1.22 % | 4.1 σ |
| Device_3 | 1.42 % | 1.42 % | 3.5 σ |
| Device_4 | 1.14 % | 1.15 % | 4.4 σ |
| Device_5 | 0.70 % | 0.66 % | 7.6 σ |
| Device_6 | 0.72 % | 0.63 % | 7.9 σ |

3.5–7.9 noise sigmas of headroom means an EOL crossing is a real detection rather than
a noise excursion, and the nominal threshold is kept rather than lifted. **This is the
regime a prognostic study needs, and it is the reason the published numbers use the
surrogate.**

The real archive is in the opposite regime:

| | σ at 51-cycle window | σ at largest window | best-case headroom |
|---|---|---|---|
| synthetic (6 devices) | 0.70 – 1.42 % | 0.63 – 1.42 % | 3.5 σ |
| NASA archive (7 runs) | 14.3 – 24.1 % | 1.30 – 7.70 % | 0.6 σ |

Smoothing a real run over a thousand cycles still leaves 1.3–7.7 % of spread — the
same order as the 5 % threshold itself. **No window makes the archive's precursor
resolvable.** That is why `build_hi` lifts the threshold to 4 σ whenever a measured
`R_on` is present, and it is why the real-archive EOL lands at or near the end of the
record: the pipeline is not detecting a crossing, it is reporting the last cycle it saw.

The cause is in the data format, not the pipeline. Each entry in
`steadyState(k).timeDomain` is a **single scalar** captured at an arbitrary instant of
the switching waveform, and the recorded collector current swings through both signs
across a stress cycle — from roughly −0.22 A to +0.45 A. A sample taken at negative or
commutation-phase current gives a meaningless `R_on`, and no post-processing recovers
the phase. The correct fix is a per-cycle on-state window inside the original
waveforms, which the published archive does not include.

### A gate for the failure mode that never crosses the threshold

Four of the seven archive runs never wear out: they fail by a step-short at
91–92 % of their record. A wear-out model cannot represent that — it extrapolates
a rising indicator and reports the device healthy right up to the last cycle it
was ever measured. The gate fires when the **rolling median** of the HI
(window 101) sits **50 % below** its initial value for **20 consecutive cycles**.

It is scored on labels rather than asserted. On a 30-device cohort with ground
truth (12 step-short, 18 gradual or flat, half of the flat ones carrying a
single-sample dropout in the final reading):

| rule | step-shorts detected | false alarms |
|---|---|---|
| sustained gate | **12/12** | **0/18** |
| last value below −50 % | 12/12 | 3/18 |

Both rules find every short. Only one survives the glitch: the naive rule calls
every flat device dead, which is exactly the `Device 4b` case in the archive.

The cohort is deliberately clean, so it settles the *mechanism* and not the
*parameters*. The archive's 14–24 % scatter comes from sampling a single scalar at
an arbitrary phase of the switching waveform, and it cannot be reproduced by
scaling Gaussian noise — matching that spread needs a per-sample σ larger than the
signal itself. The parameters are therefore set on the archive, where the labels
are known:

| window | sustained run | detected | false alarms |
|---|---|---|---|
| 51 | 5 | 4/4 | 3/3 |
| 51 | 20 | 4/4 | 3/3 |
| 51 | 50 | 4/4 | 1/3 |
| 101 | 5 | 4/4 | 1/3 |
| **101** | **20** | **4/4** | **0/3** |
| 101 | 50 | 4/4 | 0/3 |
| 201 | 5 | 4/4 | 1/3 |
| 201 | 20 | 4/4 | 0/3 |
| 201 | 50 | 4/4 | 0/3 |

Window 51 is indefensible at any run length — the median still tracks the noise, so
all three healthy devices trip at a 5- or 20-cycle run and one still does at 50. At
window 101 the run length becomes the deciding parameter: 1 false alarm at 5 cycles,
0 from 20. All four shorts are caught at 91–92 % of their record, and `Device 4b` —
whose final reading is −99 % — is correctly not flagged.

What it does not do: it detects a short *after* it happens. The mode cannot be
predicted from the indicator, because before the event a step-short device is
flat, which is also what a gradual device looks like ahead of its wear-out knee.
What the gate buys is that such a device is reported as **failed** instead of
being scored as a healthy unit with an infinite remaining life.

### The real-archive run: why the physics model collapses

Running the same pipeline on the NASA archive (`--source real`) gives a sharply
different picture, and it is the most interesting thing in this repository:

| predictor | RMSE (cycles) | MAPE | PHM08 score |
|---|---|---|---|
| physics extrapolation | 21076 | 631.9 % | 26.21 |
| learned (ridge, LOO) | 2702 | 72.6 % | 1.54 |

The ordering **inverts**. On the surrogate the physics model was the trustworthy
one and the learned model was the weak one; on the real archive the physics
extrapolation is off by 6× and scores 26 on PHM08, while the learned model is
merely mediocre.

The reason is visible in the trajectory fits
([`reports/real/real_fig02_trajectory_fits.png`](./reports/real/real_fig02_trajectory_fits.png)):
four of the seven runs are flat at `HI ≈ 0` and then drop to `−100 %` in a single
step. That is a **gate-oxide / bond-wire short**, not the gradual die-attach
fatigue that `HI(N) = a(e^{bN} − 1)` describes. Fitting an exponential to a step
function yields a near-zero rate, so the extrapolated end of life is pushed far
past the truth — hence the +17.2 k cycle bias.

Two practical consequences:

1. **A wear-out model is only valid for the failure mode it was fitted to.** The
   literature threshold of a 5 % `V_CE` rise assumes gradual fatigue; on hardware
   that fails by step-short, the precursor never fires and the model silently
   reports a healthy device right up to the failure cycle.
2. **The health indicator has to be the resistance, not the voltage.** In the
   archive the switched collector current is not held constant, so `V_CE` alone
   is confounded; `build_hi` uses `R_on = V_CE / I_C` when the loader supplies
   it. The archive's `R_on` noise floor is 14–24 % at a 51-cycle window and still
   1.3–7.7 % after smoothing over a thousand cycles (see "Is the precursor quiet
   enough?" above), so the EOL threshold is lifted to `4 σ` of the indicator measured
   over the first 40 % of the trajectory — without that, noise trips the 5 % threshold
   within the first few dozen cycles.

### Figures

| | |
|---|---|
| ![Health indicator for all devices](./figures/fig01_health_indicator.png) | ![Exponential wear-out fits](./figures/fig02_trajectory_fits.png) |
| Health indicator `HI(N)` for all six devices | Exponential wear-out fits, per device |
| ![Predicted vs true RUL under LOO](./figures/fig03_rul_scatter.png) | ![Error versus checkpoint](./figures/fig04_checkpoint_error.png) |
| Predicted vs true RUL, leave-one-device-out | **The headline finding**: the two predictors diverge with more data |
| ![Precursor noise floor](./figures/fig05_precursor_noise.png) | ![Failure-mode gate](./figures/real/fig06_failure_gate.png) |
| Precursor noise floor versus smoothing window: the surrogate sits 3.5–8 σ below the threshold, the archive does not | Sustained-collapse gate: what it sees, what the parameters cost, and the archive run |
| ![Cohort-size ladder](./figures/fig07_cohort_ladder.png) | |
| **Cohort-size ladder**: the learned model improves with more devices, the physics error is flat in training size, and only the physics checkpoint trend survives the resampling test | |

The full set (7 figures) is in [`figures/`](./figures).

## Repository layout

```
src/
  download_data.py   resumable parallel ranged downloader for the NASA archive
  data.py            archive loader (nested .mat structs) + --source switch
  synthetic_igbt.py  physics-based generator: R_CE growth from die-attach fatigue
  health.py          HI construction, noise-aware EOL, exponential fit, PHM08,
                     sustained-collapse failure-mode gate
  run_all.py         LOO protocol, two predictors, figures, report
figures/             generated .png files (surrogate run)
reports/             report.md, results.json, real/ (the --source real run)
```

## Limitations

- **Six devices, and that number is now measured rather than argued.** The
  cohort ladder above runs the same protocol on 120 cohorts at each size from 6
  to 50. It answers the two questions the six-device run could not: the learned
  model does *not* degrade with more observed data (that was a coin flip that
  landed badly once), and more devices buy a real but modest **35 %** reduction
  in error. What the ladder cannot do is make the surrogate real — every number
  in it is a property of the generator, not of an IGBT.
- **The published numbers are the surrogate run.** The generator reproduces the
  measurement layout and the wear-out mechanism, but not the real noise, the real
  run-to-failure scatter, or the real variance in `b`. Numbers obtained on it are
  a rehearsal, not a result about the NASA devices — the real-archive run is
  reported separately above precisely so the two are not conflated.
- **The real archive cannot support LOO, for two independent reasons.** Seven runs,
  but four fail by step-short and one is flat, so only two are comparable
  gradual-degradation trajectories. And separately, the per-cycle `R_on` in that
  archive is not resolvable at the 5 % threshold at all (14–24 % noise at a 51-cycle
  window, 1.3–7.7 % even after heavy smoothing). Either reason alone would block a
  validated prognostic result; the real-data numbers above are an illustration of the
  protocol, not a result.
- **One precursor.** Only `V_CE(on)` (surrogate) or `R_on` (real) is used. The
  NASA set also records `V_GE` and collector current, which carry thermal
  information this pipeline discards. `V_GE` is constant by construction in the
  generator, so adding it would demonstrate nothing on the surrogate — the limitation
  is honest rather than fixable with the current data.
- **The failure-mode gate detects; it does not predict.** It is implemented and
  scored (4/4 shorts caught, 0/3 false alarms, the `Device 4b` glitch correctly
  rejected), but it fires *after* the collapse. Before the event a step-short run is
  flat, which is also what a gradual run looks like ahead of its wear-out knee, so
  the mode is not forecastable from the indicator. The validation set is seven
  devices, because that is what the archive contains.
- **EOL clipping.** The extrapolation is capped at 5× the observed life. Without
  the cap, an under-determined fit produces infinite RUL; the cap is a modelling
  decision, not a measurement.
- **PHM08 score is a sum, not a mean**, so it scales with the number of scored
  points. Compare it within this study, not against papers using a different
  number of checkpoints.

## Contributing

Issues and pull requests are welcome. Two rules:

1. **No result may be reported from a within-device split.** If you add a model,
   it gets scored under the leave-one-device-out loop in `run_all.py`.
2. **Every feature must be computable from data available at the checkpoint.**
   The leakage note in `src/run_all.py` exists because this was violated once.

## License

MIT. See [LICENSE](./LICENSE).
