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
    threshold_pct: float = 5.0  # the threshold actually used (may be noise-lifted)


def on_state_vce(data: np.ndarray, window: int = 15) -> np.ndarray:
    """Rolling-median smoother for the on-state measurement.

    Accepts either the raw ``(n, 4)`` record (V_CE in column 1) or a 1-D
    sequence.  For the NASA files each row already is one on-state measurement,
    so a rolling median is enough to remove switching noise.
    """
    vce = np.asarray(data, dtype=float)
    if vce.ndim == 2:
        vce = vce[:, 1]
    if window > 1 and len(vce) > window:
        pad = window // 2
        padded = np.pad(vce, pad, mode="edge")
        vce = np.median(
            np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)
    return vce


def build_hi(device, threshold_pct: float = 5.0,
             noise_aware: bool | None = None) -> DeviceHI:
    """Health indicator: relative rise of the on-state quantity in percent.

    Uses the directly measured ``R_on`` when the loader provides one (real NASA
    data, where the switched current varies and V_CE alone is confounded), and
    otherwise falls back to the smoothed V_CE(on) record.

    ``noise_aware`` lifts the failure threshold to ``4 sigma`` of the indicator
    measured over the first 40 % of the trajectory, so that the nominal 5 %
    threshold is not tripped by measurement noise.  It defaults to ``None``,
    meaning "only when a measured ``R_on`` is present": the synthetic V_CE
    record is deliberately clean and 5 % is the literature threshold, so there
    is nothing to correct there, while the real archive carries roughly 5 %
    noise on ``R_on`` and without the lift it would declare failure on the
    fourth cycle.
    """
    r_on = getattr(device, "r_on", None)
    has_r_on = r_on is not None and len(r_on) == device.data.shape[0]
    if has_r_on:
        vce = on_state_vce(np.asarray(r_on, dtype=float), window=51)
    else:
        vce = on_state_vce(device.data)
    vce0 = float(np.median(vce[: max(20, len(vce) // 50)]))
    hi = (vce - vce0) / vce0 * 100.0
    cycles = device.data[:, 0]

    if noise_aware is None:
        noise_aware = has_r_on
    thr = threshold_pct
    if noise_aware and len(hi) >= 100:
        head = hi[: max(50, int(0.4 * len(hi)))]
        sigma = 1.4826 * float(np.median(np.abs(head - np.median(head))))
        thr = max(threshold_pct, 4.0 * sigma)

    above = np.where(hi >= thr)[0]
    if len(above):
        eol = float(cycles[above[0]])
    else:
        eol = float(cycles[-1])
    return DeviceHI(device.name, cycles, hi, vce, eol, threshold_pct=thr)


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


# ---------------------------------------------------------------------------
# Failure-mode gate
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Precursor noise floor
# ---------------------------------------------------------------------------
WINDOW_LADDER = (15, 51, 101, 201, 501, 1001)


def _rolling_median(y: np.ndarray, w: int) -> np.ndarray:
    if w <= 1 or len(y) <= w:
        return np.asarray(y, dtype=float)
    pad = w // 2
    padded = np.pad(y, pad, mode="edge")
    return np.median(
        np.lib.stride_tricks.sliding_window_view(padded, w), axis=1)[: len(y)]


def _robust_sigma(y: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    if len(y) == 0:
        return float("nan")
    return 1.4826 * float(np.median(np.abs(y - np.median(y))))


def noise_floor_vs_window(r_on, threshold_pct: float = 5.0,
                          early_fraction: float = 0.4,
                          windows: Sequence[int] = WINDOW_LADDER) -> dict:
    """How much noise survives each smoothing window, measured on flat ground.

    The point of this function is to answer a question the EOL threshold
    silently assumes: *is the precursor quiet enough to resolve the threshold at
    all?*  It is measured, not assumed - the robust (MAD) spread of the smoothed
    health indicator over the first ``early_fraction`` of the record, which for
    a device that has not started wearing out yet is pure noise plus drift.

    A threshold of ``T`` percent is only resolvable if this floor is well below
    it; ``T/4`` is the working rule used by :func:`build_hi` when it lifts the
    nominal threshold to ``4 sigma``.
    """
    y = np.asarray(r_on, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) < 100:
        return {"windows": [], "sigma_pct": [], "ref": float("nan")}
    ref = float(np.median(y[: max(20, len(y) // 50)]))
    hi = (y - ref) / ref * 100.0
    head_len = max(50, int(early_fraction * len(hi)))
    sig = []
    for w in windows:
        if w > len(hi) // 4:
            break
        sig.append(_robust_sigma(_rolling_median(hi, w)[:head_len]))
    return {
        "windows": list(windows[: len(sig)]),
        "sigma_pct": sig,
        "ref": ref,
        "resolvable": bool(sig and sig[-1] <= threshold_pct / 4.0),
    }
