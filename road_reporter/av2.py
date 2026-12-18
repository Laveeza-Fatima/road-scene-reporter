"""Download and read Argoverse 2 sensor-dataset logs from the public S3 bucket.

Only what this project needs is downloaded, and every file is cached under
data/raw/<log_id>/, so re-running costs nothing.

Argoverse 2 (Wilson et al., NeurIPS 2021), licence CC BY-NC-SA 4.0.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.feather as feather
import requests

from . import config

_BUCKET = "https://argoverse.s3.amazonaws.com/"
_PREFIX = "datasets/av2/sensor/val/"
_session = requests.Session()


def _list(prefix: str, delimiter: str | None = None) -> tuple[list[str], list[str]]:
    """List keys (and sub-folders) under a prefix, following S3 pagination."""
    keys, folders, token = [], [], None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if delimiter:
            params["delimiter"] = delimiter
        if token:
            params["continuation-token"] = token
        xml = _get(_BUCKET, params=params).text
        keys += re.findall(r"<Key>([^<]+)</Key>", xml)
        folders += re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            return keys, folders
        token = m.group(1)


def _get(url: str, **kw) -> requests.Response:
    for attempt in range(4):
        try:
            r = _session.get(url, timeout=60, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def list_logs() -> list[str]:
    _, folders = _list(_PREFIX, "/")
    return sorted(f[len(_PREFIX):].strip("/") for f in folders)


def raw_dir(log: str) -> Path:
    return config.DATA_DIR / "raw" / log


def fetch(log: str, rel: str) -> Path:
    """Download one file of a log (once) and return its local path."""
    out = raw_dir(log) / rel
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        data = _get(f"{_BUCKET}{_PREFIX}{log}/{rel}").content
        tmp = out.with_suffix(out.suffix + ".part")
        tmp.write_bytes(data)
        tmp.rename(out)
    return out


def timestamps(log: str, folder: str) -> list[int]:
    """Timestamps (ns) of the files in sensors/lidar or sensors/cameras/<cam>. Cached as a text file."""
    cache = raw_dir(log) / f"index_{folder.replace('/', '_')}.txt"
    if cache.exists():
        return [int(x) for x in cache.read_text().split()]
    keys, _ = _list(f"{_PREFIX}{log}/{folder}/")
    ts = sorted(int(Path(k).stem) for k in keys if k.endswith((".feather", ".jpg")))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("\n".join(map(str, ts)))
    return ts


def annotations(log: str):
    return feather.read_table(fetch(log, "annotations.feather")).to_pandas()


def lidar(log: str, ts: int) -> np.ndarray:
    """One LiDAR sweep as an (N, 3) array of x, y, z in the car's frame."""
    t = feather.read_table(fetch(log, f"sensors/lidar/{ts}.feather"), columns=["x", "y", "z"])
    return np.stack([t.column(c).to_numpy() for c in ("x", "y", "z")], axis=1).astype(np.float32)


def image_path(log: str, ts: int, camera: str = config.CAMERA) -> Path:
    return fetch(log, f"sensors/cameras/{camera}/{ts}.jpg")


@dataclass
class Camera:
    R: np.ndarray      # rotation camera -> car
    t: np.ndarray      # camera position in the car's frame (m)
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


def quat_to_R(qw, qx, qy, qz) -> np.ndarray:
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


def camera(log: str, name: str = config.CAMERA) -> Camera:
    ext = feather.read_table(fetch(log, "calibration/egovehicle_SE3_sensor.feather")).to_pandas()
    intr = feather.read_table(fetch(log, "calibration/intrinsics.feather")).to_pandas()
    e = ext[ext.sensor_name == name].iloc[0]
    i = intr[intr.sensor_name == name].iloc[0]
    return Camera(quat_to_R(e.qw, e.qx, e.qy, e.qz), np.array([e.tx_m, e.ty_m, e.tz_m]),
                  float(i.fx_px), float(i.fy_px), float(i.cx_px), float(i.cy_px),
                  int(i.width_px), int(i.height_px))


def sample_pairs(log: str, hz: float = config.SAMPLE_HZ) -> list[tuple[int, int]]:
    """(lidar_ts, camera_ts) pairs at `hz`: every Nth LiDAR sweep matched to the nearest camera frame."""
    sweeps = timestamps(log, "sensors/lidar")
    frames = np.array(timestamps(log, f"sensors/cameras/{config.CAMERA}"), dtype=np.int64)
    step = max(1, round(10 / hz))  # the LiDAR spins at 10 Hz
    pairs = []
    for ts in sweeps[::step]:
        j = int(np.argmin(np.abs(frames - ts)))
        if abs(int(frames[j]) - ts) <= config.MAX_PAIR_GAP_S * 1e9:
            pairs.append((ts, int(frames[j])))
    return pairs
