"""Loading the NASA IGBT aging archive, with a synthetic fallback.

Real layout (after unzipping ``IGBT_Accelerated_Aging.zip`` twice)::

    IGBT_Accelerated_Aging/IGBTAgingData_04022009/Data/
        Thermal Overstress Aging with Square Signal at gate and SMU data/
            Aging Data/Device 2/Device2  1.mat
            Aging Data/Device 2/Device2b  1.mat
            Aging Data/Device 2/Device2check  1.mat
            Aging Data/Device 3/...
            SMU Parameter Characterization/Part 1..5/*.csv

The ``.mat`` files are **not** flat matrices.  Each one is a MATLAB struct::

    measurement.steadyState(k).timeDomain.node1Voltage
                                     .node2Voltage
                                     .collectorEmitterCurrent
                                     .packageTemperature
                                     .heatSinkTemperature

with one ``steadyState`` entry per recorded cycle (~6k-14k entries per device).
The on-state voltage is ``node1Voltage - node2Voltage``; dividing by
``collectorEmitterCurrent`` gives an on-resistance that rises as the die-attach
and wire bonds fatigue.

What the real archive actually contains (measured, not assumed)
--------------------------------------------------------------
===================  =======  =====================================
file                 cycles   behaviour
===================  =======  =====================================
Device2  1.mat        10861   flat R_on ~3.5, then a **step short** to 0
Device3  1.mat         9715   same step-short signature
Device4  1.mat        10651   same step-short signature
Device5  1.mat        10418   same step-short signature
Device2b 1.mat         6359   gradual R_on rise, 2.66 -> 3.40 (+28 %)
Device3b 1.mat         5190   gradual R_on rise, 2.59 -> 3.36 (+30 %)
Device4b 1.mat        14413   flat (0.95 ratio), no clear wear-out
Device*check 1.mat      112   short characterisation checks, not aging runs
===================  =======  =====================================

So the archive gives **four catastrophic-short runs and two gradual ones** - not
the six comparable run-to-failure trajectories a leave-one-device-out study
needs.  That is why the published results use the synthetic surrogate: it is the
only way to get a matched population.  ``load_nasa()`` is provided so the real
data can be inspected and used with the same pipeline, and ``--source real``
does exactly that.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List

import numpy as np

from synthetic_igbt import DeviceRecord, generate

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

#: samples below this collector current are treated as off-state and dropped
ON_STATE_CURRENT_A = 0.05

#: files whose names contain this are characterisation checks, not aging runs
CHECK_MARKER = "check"


def _struct_field(entry, name: str) -> float:
    """Read one scalar field out of a scipy mat_struct, NaN if absent."""
    try:
        value = np.atleast_1d(getattr(entry, name))
        return float(value.ravel()[0])
    except Exception:                                     # noqa: BLE001
        return float("nan")


def parse_mat(path: Path) -> np.ndarray | None:
    """Parse one NASA IGBT ``.mat`` file into ``[cycle, V_CE, I_C, T_pkg]``.

    Returns ``None`` when the file does not carry a ``steadyState`` block, which
    is the case for the ``*check`` characterisation files.
    """
    from scipy.io import loadmat

    try:
        mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    except Exception:                                     # noqa: BLE001
        return None

    meas = mat.get("measurement")
    if meas is None or not hasattr(meas, "steadyState"):
        return None
    states = np.atleast_1d(meas.steadyState)
    if states.size < 200:                 # characterisation check, not a run
        return None

    v1 = np.empty(len(states))
    v2 = np.empty(len(states))
    ic = np.empty(len(states))
    tp = np.empty(len(states))
    for i, entry in enumerate(states):
        td = getattr(entry, "timeDomain", None)
        if td is None:
            v1[i] = v2[i] = ic[i] = tp[i] = np.nan
            continue
        v1[i] = _struct_field(td, "node1Voltage")
        v2[i] = _struct_field(td, "node2Voltage")
        ic[i] = _struct_field(td, "collectorEmitterCurrent")
        tp[i] = _struct_field(td, "packageTemperature")

    good = (np.isfinite(v1) & np.isfinite(v2) & np.isfinite(ic)
            & (ic > ON_STATE_CURRENT_A))
    if good.sum() < 200:
        return None

    vce = v1[good] - v2[good]
    cur = ic[good]
    temp = tp[good]
    # keep the physical on-resistance as the health quantity; the raw V_CE is
    # confounded by the collector current, which is not held constant
    r_on = vce / cur
    cycle = np.arange(good.sum(), dtype=float)
    return np.column_stack([cycle, vce, cur, temp, r_on])


def _device_name(path: Path) -> str:
    """``Device2b  1.mat`` -> ``Device_2b``."""
    stem = path.stem
    match = re.match(r"(Device\s*\d+[a-zA-Z]*)", stem)
    return "Device_" + re.sub(r"[^0-9a-zA-Z]", "", match.group(1))[6:] \
        if match else stem


def load_nasa(raw: Path | None = None) -> List[DeviceRecord]:
    """Load every aging run in the archive, one record per device."""
    raw = raw or RAW
    roots = [p for p in raw.glob("**/Aging Data") if p.is_dir()]
    if not roots:
        return []

    records: List[DeviceRecord] = []
    for root in roots:
        for path in sorted(root.rglob("*.mat")):
            if CHECK_MARKER in path.stem.lower():
                continue
            block = parse_mat(path)
            if block is None:
                continue
            r_on = block[:, 4]
            records.append(DeviceRecord(
                name=_device_name(path),
                data=block[:, :4],
                cycles_to_failure=float(len(r_on)),
                r_on=r_on,
            ))
    return records


def load(n_synthetic: int = 6, source: str = "auto"
         ) -> tuple[List[DeviceRecord], str]:
    """Return ``(devices, source_description)``.

    ``source`` is ``"auto"`` (real archive if it parses, else synthetic),
    ``"real"`` (real archive, raising if absent) or ``"synthetic"``.
    """
    if source in ("auto", "real"):
        recs = load_nasa()
        if recs:
            return recs, (f"NASA PCoE IGBT Accelerated Aging "
                          f"({len(recs)} aging runs)")
        if source == "real":
            raise FileNotFoundError(
                "no parsable NASA IGBT archive under data/raw/ - run "
                "`python src/download_data.py` first")

    return generate(n_synthetic), "synthetic surrogate (physics-based generator)"
