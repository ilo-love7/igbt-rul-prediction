"""Loading the NASA IGBT aging archive, with a synthetic fallback.

Real layout (after unzipping ``IGBT_Accelerated_Aging.zip``)::

    IGBT_Accelerated_Aging/
        Desktop/  ...            # raw LabVIEW exports
        IGBT_Data/               # *.mat files, one per device and stress type
            ...

Each ``.mat`` file holds a matrix whose first four columns are
``[time, V_CE, I_C, V_GE]``.  The loader below accepts any directory tree of
``.mat`` files, groups them by device id and returns
:class:`~synthetic_igbt.DeviceRecord` objects, so the rest of the pipeline is
identical for real and synthetic data.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List

import numpy as np

from synthetic_igbt import DeviceRecord, generate

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def _load_mat_files(directory: Path) -> List[DeviceRecord]:
    from scipy.io import loadmat

    records: List[DeviceRecord] = []
    by_device: dict[str, list[np.ndarray]] = {}
    for path in sorted(directory.rglob("*.mat")):
        try:
            mat = loadmat(path)
        except Exception:  # pragma: no cover - corrupt file
            continue
        arrays = [v for k, v in mat.items()
                  if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim == 2]
        if not arrays:
            continue
        block = max(arrays, key=lambda a: a.shape[0] * a.shape[1])
        if block.shape[0] < block.shape[1]:
            block = block.T
        if block.shape[1] < 4:
            continue
        device = re.sub(r"[^0-9]", "", path.stem) or path.stem
        by_device.setdefault(device, []).append(block[:, :4].astype(float))

    for device, blocks in by_device.items():
        data = np.vstack(blocks)
        # cycles-to-failure is not stored per file; the convention used here is
        # that the last recorded sample is the end of life.
        n_fail = int(data[-1, 0]) if data[-1, 0] > 0 else data.shape[0]
        records.append(DeviceRecord(name=f"Device_{device}", data=data,
                                    cycles_to_failure=n_fail))
    return records


def load(n_synthetic: int = 6) -> tuple[List[DeviceRecord], str]:
    """Return ``(devices, source_description)``."""
    real_dirs = [p for p in RAW.glob("**/IGBT*") if p.is_dir()]
    for d in real_dirs:
        recs = _load_mat_files(d)
        if recs:
            return recs, f"NASA PCoE IGBT Accelerated Aging ({d.name})"

    return generate(n_synthetic), "synthetic surrogate (physics-based generator)"
