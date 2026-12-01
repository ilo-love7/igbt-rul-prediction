"""Physically motivated IGBT accelerated-aging data generator.

Why a generator?
----------------
The NASA PCoE *IGBT Accelerated Aging* archive is 240 MB and, from some
networks, the bucket throttles to a few kB/s.  So that the pipeline is always
reproducible, this module synthesises six devices with the same measurement
layout as the NASA files:

    columns = [time, V_CE, I_C, V_GE]

sampled during thermal cycling, plus a per-device record of the number of
cycles to failure.  The degradation physics is the standard one for this
failure mode (solder/attach fatigue raising the on-state resistance):

    R_CE(N) = R_0 * (1 + a (N/N_f)^m)
    V_CE(on) = V_0 + I_C R_CE(N)

with device-to-device scatter in ``R_0``, ``a``, ``m`` and ``N_f`` so that
leave-one-device-out validation is meaningful.  Drop the real archive into
``data/raw/IGBT_Accelerated_Aging/`` and :mod:`data` loads it instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

# Column indices in the NASA files
COL_TIME, COL_VCE, COL_IC, COL_VGE = 0, 1, 2, 3


@dataclass
class DeviceRecord:
    name: str
    data: np.ndarray        # (n_samples, 4): time, VCE, IC, VGE
    cycles_to_failure: int  # N_f for this device
    #: optional directly measured on-resistance per cycle.  The synthetic
    #: generator does not need it (I_C is constant there), but the real NASA
    #: files switch a varying current, so V_CE alone is confounded and the
    #: health indicator must be built from R_on instead.
    r_on: np.ndarray | None = None
    #: ground-truth failure mode: ``"gradual"``, ``"step"`` or ``"flat"``.
    #: Only :func:`generate_cohort` sets it to anything but ``"gradual"``; the
    #: published six-device run is all-gradual, so nothing downstream changes.
    mode: str = "gradual"
    #: where the short happened, as a fraction of the record (step mode only).
    #: Kept so the gate can be scored on *latency*, not just on detection.
    step_at: float | None = None

    @property
    def n_samples(self) -> int:
        return self.data.shape[0]


def make_device(index: int, rng: np.random.Generator,
                n_failure: int = 20000, mode: str = "gradual",
                glitch: bool = False) -> DeviceRecord:
    """Simulate one device aged under a square-wave gate stress.

    ``mode`` selects the failure mechanism:

    ``"gradual"``
        The standard solder/attach fatigue, ``R_ce = R_0 (1 + a p^m)``.  This is
        the only mode the published six-device run uses, and it draws no extra
        random numbers for the other modes' parameters, so ``generate(6, seed=0)``
        is bit-identical to before this parameter existed.
    ``"step"``
        Wear-out until ``p_step`` ~ U(0.88, 0.94) of the record, then a
        wire-bond / die-attach **short**: the whole on-state voltage collapses
        to 2-10 % of its value and stays there.  This is what the four
        step-short runs in the NASA archive do.
    ``"flat"``
        No resistance growth at all - a device that failed by a mechanism that
        does not move ``R_on`` (gate-oxide, thermal interface).  Indistinguishable
        from a healthy device until it dies, which is the whole point.

    ``glitch`` injects a **single-sample** dropout near the end of the record,
    reproducing the NASA ``Device 4b`` artefact: a −99 % reading in an otherwise
    flat trajectory.  It exists so a collapse detector can be tested against the
    case that fools a naive "look at the last value" rule.
    """
    r0 = rng.uniform(0.045, 0.060)          # initial on-resistance [ohm]
    v0 = rng.uniform(0.85, 0.95)            # knee voltage [V]
    a = rng.uniform(0.15, 0.55)             # resistance growth fraction
    m = rng.uniform(1.4, 2.6)               # wear-out exponent
    ic_nom = rng.uniform(18.0, 24.0)        # switched collector current [A]
    vge_nom = rng.uniform(14.0, 16.0)       # gate drive [V]

    n_cycles = int(n_failure * rng.uniform(0.85, 1.15))
    # mode-specific parameters are drawn *after* everything the gradual mode
    # needs, so that adding modes cannot shift the gradual random stream
    if mode == "step":
        p_step = float(rng.uniform(0.88, 0.94))
        short = float(rng.uniform(0.02, 0.10))
    elif mode == "flat":
        a = 0.0
    elif mode != "gradual":
        raise ValueError(f"unknown mode {mode!r}")
    # A measurement every ~0.5 s of stress time; the NASA files record 10 kHz
    # waveforms, which we subsample to the on-state plateau.
    period = 1.0
    n_samples = int(n_cycles * period)
    t = np.arange(n_samples) * period

    progress = np.linspace(0.0, 1.0, n_samples)
    r_ce = r0 * (1.0 + a * progress ** m)
    noise = rng.normal(0, 0.004, n_samples) + rng.normal(0, 0.0015, n_samples).cumsum() * 0.02
    v_ce = v0 + ic_nom * r_ce + noise
    v_ce += 0.02 * np.sin(2 * np.pi * progress * rng.uniform(2, 6))

    if mode == "step":
        # a short takes the whole on-state voltage down, not just the I*R part
        v_ce = np.where(progress >= p_step, short * v_ce, v_ce)

    if glitch and n_samples > 50:
        # the final reading, which is exactly the Device 4b artefact: one
        # sample at -99 % in an otherwise flat record
        v_ce[-1] = 0.01 * v_ce[-1]

    ic = ic_nom * (1 + rng.normal(0, 0.01, n_samples))
    vge = np.full(n_samples, vge_nom)

    data = np.column_stack([t, v_ce, ic, vge]).astype(np.float64)
    return DeviceRecord(name=f"Device_{index}", data=data,
                        cycles_to_failure=n_cycles, mode=mode,
                        step_at=(p_step if mode == "step" else None))


def generate(n_devices: int = 6, seed: int = 0) -> List[DeviceRecord]:
    rng = np.random.default_rng(seed)
    return [make_device(i + 1, rng) for i in range(n_devices)]


def generate_cohort(n_gradual: int = 12, n_step: int = 12, n_flat: int = 6,
                    seed: int = 1, glitch: bool = True) -> List[DeviceRecord]:
    """A labelled cohort for testing the failure-mode gate.

    Separate from :func:`generate` on purpose: the published six-device run must
    keep answering "how does the prognostic pipeline behave on wear-out
    trajectories", and mixing failure modes into it would silently change every
    number in the report.  This cohort answers a different question - can a gate
    tell the modes apart - and carries the ground truth in ``mode``.

    Half of the flat devices get a single-sample glitch, because a gate that
    passes the clean cases and fails the glitch case is not usable.

    The cohort is deliberately **clean**.  The archive's 14-24 % scatter on
    ``R_on`` comes from sampling a single scalar at an arbitrary phase of the
    switching waveform; it is not white noise and cannot be reproduced by
    scaling one (measured: matching that spread with Gaussian noise requires a
    per-sample sigma larger than the signal itself).  So the cohort is used for
    what it can honestly test - does the gate fire on a real short, does it
    reject a single-sample glitch, how many cycles late is it - and the *noisy*
    case is settled on the archive itself, where the labels are known.
    """
    rng = np.random.default_rng(seed)
    out: List[DeviceRecord] = []
    k = 0
    for _ in range(n_gradual):
        k += 1
        out.append(make_device(k, rng, mode="gradual"))
    for _ in range(n_step):
        k += 1
        out.append(make_device(k, rng, mode="step"))
    for j in range(n_flat):
        k += 1
        out.append(make_device(k, rng, mode="flat",
                               glitch=bool(glitch and j % 2 == 0)))
    return out
