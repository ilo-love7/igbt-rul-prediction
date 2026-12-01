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

    @property
    def n_samples(self) -> int:
        return self.data.shape[0]


def make_device(index: int, rng: np.random.Generator,
                n_failure: int = 20000) -> DeviceRecord:
    """Simulate one device aged to failure under a square-wave gate stress."""
    r0 = rng.uniform(0.045, 0.060)          # initial on-resistance [ohm]
    v0 = rng.uniform(0.85, 0.95)            # knee voltage [V]
    a = rng.uniform(0.15, 0.55)             # resistance growth fraction
    m = rng.uniform(1.4, 2.6)               # wear-out exponent
    ic_nom = rng.uniform(18.0, 24.0)        # switched collector current [A]
    vge_nom = rng.uniform(14.0, 16.0)       # gate drive [V]

    n_cycles = int(n_failure * rng.uniform(0.85, 1.15))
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

    ic = ic_nom * (1 + rng.normal(0, 0.01, n_samples))
    vge = np.full(n_samples, vge_nom)

    data = np.column_stack([t, v_ce, ic, vge]).astype(np.float64)
    return DeviceRecord(name=f"Device_{index}", data=data, cycles_to_failure=n_cycles)


def generate(n_devices: int = 6, seed: int = 0) -> List[DeviceRecord]:
    rng = np.random.default_rng(seed)
    return [make_device(i + 1, rng) for i in range(n_devices)]
