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

- **Health indicator** from the relative rise of on-state saturation voltage,
  `HI(N) = [V_CE(on)(N) − V_CE(on)(0)] / V_CE(on)(0)`, the standard precursor for
  package-fatigue in IGBTs.
- **Exponential wear-out model** `HI(N) = a·(e^{bN} − 1)`, fitted per device, with
  the end of life defined as the 5 % HI crossing.
- **Two predictors**: a physics extrapolation of the fitted exponential, and a
  ridge regression on early-window features.
- **Leave-one-device-out evaluation** at three checkpoints (40 / 60 / 80 % of the
  observed life), scored with RMSE, MAPE, bias and the PHM08 asymmetric score.
- **Leakage guards**: the learned model is re-fitted at every checkpoint, all
  features come from the truncated trajectory only, RUL is clipped at zero, and
  the EOL extrapolation is clipped at 5× the observed life.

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
```

The download bucket throttles hard from some networks (measured at ~0.7 MB/min
per connection on the machine this was developed on). If the download is not
practical, just run the pipeline — it falls back to a physics-based generator that
reproduces the same measurement layout and the same wear-out mechanism. Drop the
unzipped archive into `data/raw/` at any point and `src/data.py` will prefer it.

## Quick start

```bash
python src/run_all.py
```

Expected output:

```
loaded 6 devices [synthetic surrogate (physics-based generator)]

=== S3 summary ===
rul_physics  RMSE=6878  MAPE=136.9%  PHM=2.64
rul_learned  RMSE=3861  MAPE=120.5%  PHM=2.42

wrote reports/report.md, figures/*.png
```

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

The two columns move in **opposite directions**, and that is the most useful
result here:

- The **physics** extrapolation improves monotonically as the window grows
  (8497 → 5603 → 2726 cycles). More of the exponential is observed, so the fitted
  rate `b` is better determined. This is why physics-based prognostics is the
  default in practice.
- The **learned** model gets *worse* with more data (1999 → 3965 → 4239). With
  five training devices the ridge cannot separate "this device is at 80 % of its
  life" from "this device is simply longer-lived"; the early-window → lifetime
  mapping does not transfer, and the clipping that keeps the prediction finite
  hides rather than fixes that.

So: at a very early checkpoint the learned model is the better of two bad options;
past mid-life the physics extrapolation wins clearly. **Six devices is not enough
to train a cross-device lifetime regressor, and any pipeline reporting ~10 % MAPE
on this data set is almost certainly leaking.**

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

### Figures

| | |
|---|---|
| ![Health indicator for all devices](./figures/fig01_health_indicator.png) | ![Exponential wear-out fits](./figures/fig02_trajectory_fits.png) |
| Health indicator `HI(N)` for all six devices | Exponential wear-out fits, per device |
| ![Predicted vs true RUL under LOO](./figures/fig03_rul_scatter.png) | ![Error versus checkpoint](./figures/fig04_checkpoint_error.png) |
| Predicted vs true RUL, leave-one-device-out | **The headline finding**: the two predictors diverge with more data |

The full set (4 figures) is in [`figures/`](./figures).

## Repository layout

```
src/
  download_data.py   resumable parallel ranged downloader for the NASA archive
  data.py            archive loader (.mat files) with synthetic fallback
  synthetic_igbt.py  physics-based generator: R_CE growth from die-attach fatigue
  health.py          HI construction, exponential fit, EOL extrapolation, PHM08
  run_all.py         LOO protocol, two predictors, figures, report
figures/             generated .png files
reports/             report.md and results.json
```

## Limitations

- **Six devices.** The headline conclusion is a statement about *small-sample*
  prognostics, not about IGBTs in general. With 50 devices the learned model would
  probably overtake the physics extrapolation; this repo does not claim otherwise.
- **Synthetic data by default.** The generator reproduces the measurement layout
  and the wear-out mechanism, but not the real noise, the real run-to-failure
  scatter, or the real variance in `b`. Numbers obtained on it are a rehearsal,
  not a result about the NASA devices.
- **One precursor.** Only `V_CE(on)` is used. The NASA set also records
  `V_GE` and collector current, which carry thermal information this pipeline
  discards.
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
