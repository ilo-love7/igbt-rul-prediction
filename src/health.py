"""Health-indicator construction and degradation modelling for IGBTs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from scipy.optimize import curve_fit


@dataclass
class DeviceHI:
    name: str
    cycles: np.ndarray
    hi: np.ndarray            # V_CE(on) rise, in percent of the initial value
    vce: np.ndarray
    eol_cycles: float         # first cycle where HI crosses the threshold


def on_state_vce(data: np.ndarray, window: int = 15) -> np.ndarray:
    """Extract the on-state saturation voltage from the raw record.

    For the NASA files each row already is one on-state measurement, so a
    rolling median is enough to remove switching noise.  For real waveforms the
    same helper works after resampling to one row per cycle.
    """
    vce = data[:, 1]
    if window > 1 and len(vce) > window:
        pad = window // 2
        padded = np.pad(vce, pad, mode="edge")
        vce = np.median(
            np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)
    return vce


def build_hi(device, threshold_pct: float = 5.0) -> DeviceHI:
    """Health indicator: relative rise of V_CE(on) in percent."""
    vce = on_state_vce(device.data)
    vce0 = float(np.median(vce[: max(20, len(vce) // 50)]))
    hi = (vce - vce0) / vce0 * 100.0
    cycles = device.data[:, 0]

    above = np.where(hi >= threshold_pct)[0]
    if len(above):
        eol = float(cycles[above[0]])
    else:
        eol = float(cycles[-1])
    return DeviceHI(device.name, cycles, hi, vce, eol)


# ---------------------------------------------------------------------------
# Degradation models
# ---------------------------------------------------------------------------
def exp_model(n, a, b):
    """HI(N) = a (exp(b N) - 1), the standard wear-out form."""
    return a * (np.expm1(np.clip(b * n, -50, 50)))


def fit_exponential(cycles: np.ndarray, hi: np.ndarray) -> Tuple[float, float]:
    """Least-squares fit of the exponential wear-out law."""
    n = np.asarray(cycles, float)
    y = np.asarray(hi, float)
    scale = max(n.max(), 1.0)
    try:
        popt, _ = curve_fit(exp_model, n / scale, y,
                            p0=[max(y[-1], 1e-3), 1.0],
                            bounds=([1e-6, 1e-6], [1e3, 50.0]), maxfev=20000)
        return float(popt[0]), float(popt[1] / scale)
    except Exception:
        # fall back to a linear growth model
        slope = np.polyfit(n, y, 1)[0]
        return float(max(y[-1], 1e-3)), float(max(slope, 1e-9))


def extrapolate_eol(cycles, hi, threshold: float) -> float:
    """Cycle at which the fitted exponential reaches ``threshold``.

    The estimate is clipped to five times the observed life: with only the
    early part of a trajectory the fitted rate ``b`` can be so small that the
    crossing point runs to infinity, which is a statement about the fit being
    under-determined rather than about the device.
    """
    a, b = fit_exponential(cycles, hi)
    limit = 5.0 * float(cycles[-1])
    if b <= 0:
        return float(cycles[-1])
    ratio = 1.0 + threshold / max(a, 1e-9)
    if ratio <= 1:
        return float(cycles[-1])
    return float(min(np.log(ratio) / b, limit))


def early_features(cycles: np.ndarray, hi: np.ndarray,
                   fractions: Sequence[float] = (0.1, 0.2, 0.3)) -> np.ndarray:
    """Features available at the end of the early-life window."""
    n = np.asarray(cycles, float)
    y = np.asarray(hi, float)
    span = n[-1] - n[0] if n[-1] > n[0] else 1.0
    feats = []
    for f in fractions:
        idx = np.searchsorted(n, n[0] + f * span)
        idx = min(idx, len(y) - 1)
        feats.append(float(y[idx]))
    slope = float(np.polyfit(n, y, 1)[0]) * span
    a, b = fit_exponential(n, y)
    feats.extend([slope, a, b * span, float(y[-1])])
    return np.asarray(feats, dtype=float)


def phm_score(rul_true: np.ndarray, rul_pred: np.ndarray) -> float:
    """Standard PHM08 prognostic score (lower is better, negative is good)."""
    d = np.clip((rul_pred - rul_true) / np.maximum(rul_true, 1e-9), -50, 50)
    score = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(score))
