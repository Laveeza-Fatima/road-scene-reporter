"""Ground truth: the correct alert level for each recording, from Argoverse 2's human 3D labels.

This replaces "label the clips yourself": annotators drew a 3D box around every
road user at every LiDAR sweep, so the correct alert level follows from the
policy in config.py with no judgement call. Only boxes the front camera could
actually see (centre inside the image, at least 5 LiDAR points) count.
"""
from __future__ import annotations

import numpy as np

from . import av2, config
from .geometry import in_image, level_for, max_level


def frame_vrus(ann, ts: int, cam) -> list[dict]:
    """Labelled pedestrians/cyclists visible to the front camera at one sweep."""
    a = ann[(ann.timestamp_ns == ts) & ann.category.isin(config.VRU_CATEGORIES)
            & (ann.num_interior_pts >= config.MIN_LIDAR_POINTS)]
    if a.empty:
        return []
    centres = a[["tx_m", "ty_m", "tz_m"]].to_numpy(dtype=float)
    visible = in_image(centres, cam)
    out = []
    for (_, r), vis in zip(a.iterrows(), visible):
        if vis:
            out.append({"category": r.category, "x": round(float(r.tx_m), 2), "y": round(float(r.ty_m), 2),
                        "level": level_for(r.tx_m, r.ty_m)})
    return out


def log_truth(log: str, pairs: list[tuple[int, int]] | None = None) -> dict:
    """Alert level for a whole recording = the highest level reached at any sampled moment."""
    ann = av2.annotations(log)
    cam = av2.camera(log)
    pairs = pairs if pairs is not None else av2.sample_pairs(log)
    t0 = pairs[0][0]
    frames = []
    for lidar_ts, _ in pairs:
        v = frame_vrus(ann, lidar_ts, cam)
        frames.append({"t": round((lidar_ts - t0) / 1e9, 2), "level": max_level(o["level"] for o in v),
                       "vrus": v})
    level = max_level(f["level"] for f in frames)
    worst = [f for f in frames if f["level"] == level]
    return {"log": log, "alert_level": level, "frames": frames,
            "first_time_at_level": worst[0]["t"] if worst and level != "none" else None,
            "n_vru_labels": int(np.sum([len(f["vrus"]) for f in frames]))}
