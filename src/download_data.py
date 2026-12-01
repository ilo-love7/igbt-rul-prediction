"""Download the NASA IGBT accelerated-aging data set (quietly, resumable).

Source (verified 200, Last-Modified 2022-09):
    https://phm-datasets.s3.amazonaws.com/NASA/8.+IGBT+Accelerated+Aging.zip

The archive is ~240 MB.  A single HTTP connection to this bucket is throttled
hard from some networks, so the file is fetched with several ranged requests in
parallel and each chunk is retried independently.  Re-running the script resumes
where it stopped.

Usage
-----
    python src/download_data.py [--dest data/raw] [--connections 8]
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import urllib.request
from pathlib import Path

URL = "https://phm-datasets.s3.amazonaws.com/NASA/8.+IGBT+Accelerated+Aging.zip"
EXPECTED_BYTES = 240_502_381
CHUNK = 2 << 20  # 2 MiB per request
UA = {"User-Agent": "Mozilla/5.0"}


def _head_size(url: str) -> int:
    """Total size via a 1-byte ranged GET.

    ``HEAD`` on this bucket is unreliable (it sometimes hangs or omits
    Content-Length), but ``Range`` is honoured and reports the full size in
    ``Content-Range`` - the same trick the matbench downloader uses.
    """
    req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-1"})
    with urllib.request.urlopen(req, timeout=40) as resp:
        content_range = resp.headers.get("Content-Range", "")
    if "/" in content_range:
        return int(content_range.rsplit("/", 1)[1])
    try:
        req = urllib.request.Request(url, method="HEAD", headers=UA)
        with urllib.request.urlopen(req, timeout=30) as resp:
            return int(resp.headers.get("Content-Length", EXPECTED_BYTES))
    except Exception:                                     # noqa: BLE001
        return EXPECTED_BYTES


def _fetch_range(url: str, start: int, end: int, path: Path,
                 attempts: int = 6) -> None:
    """Download one byte range into ``path`` with retries."""
    want = end - start + 1
    if path.exists() and path.stat().st_size == want:
        return
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(
                url, headers={**UA, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            if len(data) != want:
                raise IOError(f"short read {len(data)} != {want}")
            path.write_bytes(data)
            return
        except Exception as exc:  # noqa: BLE001 - retry any transport error
            if attempt == attempts - 1:
                raise
            print(f"  retry {attempt + 1} for bytes {start}-{end}: {exc}", flush=True)


def download(dest: Path, connections: int = 8, force: bool = False) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / "IGBT_Accelerated_Aging.zip"
    if target.exists() and not force and target.stat().st_size == EXPECTED_BYTES:
        print(f"[skip] {target} already complete ({target.stat().st_size / 1e6:.1f} MB)")
        return target

    size = _head_size(URL)
    print(f"[get ] {URL}\n       {size / 1e6:.1f} MB -> {target}", flush=True)

    parts_dir = dest / "_parts"
    parts_dir.mkdir(exist_ok=True)
    ranges = [(s, min(s + CHUNK - 1, size - 1)) for s in range(0, size, CHUNK)]
    done = 0
    lock = threading.Lock()

    def worker(chunk_slice):
        nonlocal done
        for start, end in chunk_slice:
            part = parts_dir / f"{start:012d}.bin"
            _fetch_range(URL, start, end, part)
            with lock:
                done += 1
                if done % 10 == 0 or done == len(ranges):
                    print(f"       {done}/{len(ranges)} chunks", flush=True)

    # Interleave the chunk list so every worker walks the file evenly.
    buckets = [ranges[i::connections] for i in range(connections)]
    threads = [threading.Thread(target=worker, args=(b,)) for b in buckets if b]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    with target.open("wb") as out:
        for start, _ in ranges:
            out.write((parts_dir / f"{start:012d}.bin").read_bytes())
    for f in parts_dir.glob("*.bin"):
        f.unlink()
    parts_dir.rmdir()
    print(f"[done] {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default="data/raw")
    parser.add_argument("--connections", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    path = download(Path(args.dest), args.connections, args.force)
    print(path.resolve())


if __name__ == "__main__":
    sys.exit(main())
