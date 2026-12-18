"""Perception: turn each camera+LiDAR pair into two events.

camera event (vision only):
    YOLO detections. For every person, a camera-only position estimate from the
    pinhole model: distance = focal_length x real_height / box_height_in_pixels.

lidar event (the second modality):
    * path_clear_m: distance to the nearest LiDAR return inside the car's path
      (like the ultrasonic sensor in a doorway, but 40 m long);
    * a MEASURED position for each person box: LiDAR points that project into the
      box, keeping the nearest dense cluster (the person, not the wall behind).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import av2, config
from .geometry import level_for, pixel_to_car, project

_MODEL = {}
KEEP_LABELS = ("person", "bicycle", "motorcycle", "car", "truck", "bus")


def yolo():
    if "m" not in _MODEL:
        from ultralytics import YOLO
        _MODEL["m"] = YOLO(config.YOLO_MODEL)
    return _MODEL["m"]


def detect(image_path: Path) -> list[dict]:
    r = yolo()(str(image_path), imgsz=config.YOLO_IMGSZ, conf=config.CONF_THRESHOLD, verbose=False)[0]
    out = []
    for b in r.boxes:
        label = r.names[int(b.cls)]
        if label in KEEP_LABELS:
            out.append({"label": label, "conf": round(float(b.conf), 3),
                        "box": [round(v, 1) for v in b.xyxy[0].tolist()]})
    return out


def camera_estimate(box, cam) -> tuple[float, float] | None:
    """Camera-only position of a person from the box height (assumes a 1.70 m tall person)."""
    x1, y1, x2, y2 = box
    h = y2 - y1
    if h < 8:
        return None
    depth = cam.fy * config.PERSON_HEIGHT_M / h
    p = pixel_to_car((x1 + x2) / 2, (y1 + y2) / 2, depth, cam)
    return float(p[0]), float(p[1])


def lidar_measure(box, uv, depth, pts, camera_depth: float | None = None) -> dict | None:
    """Measured position of the person in `box` from the LiDAR points that land inside it.

    The points in a box can belong to the person, to things in front of them (a parked
    car) or behind them (a wall). We split them into depth clusters and keep the
    cluster whose depth agrees with the camera's rough estimate ("gating"); with no
    camera estimate, the nearest cluster.
    """
    x1, y1, x2, y2 = box
    w = x2 - x1
    inside = (uv[:, 0] >= x1 + 0.2 * w) & (uv[:, 0] <= x2 - 0.2 * w) & (uv[:, 1] >= y1) & (uv[:, 1] <= y2)
    if inside.sum() < config.MIN_LIDAR_POINTS:
        return None
    d, p = depth[inside], pts[inside]
    order = np.argsort(d)
    d, p = d[order], p[order]
    breaks = np.where(np.diff(d) > config.CLUSTER_GAP_M)[0] + 1
    clusters = [c for c in np.split(np.arange(len(d)), breaks) if len(c) >= config.MIN_LIDAR_POINTS]
    if not clusters:
        return None
    if camera_depth is None:
        best = clusters[0]
    else:
        best = min(clusters, key=lambda c: abs(np.median(d[c]) - camera_depth))
        gate = max(config.GATE_MIN_M, config.GATE_FRACTION * camera_depth)
        if abs(np.median(d[best]) - camera_depth) > gate:
            return None  # nothing in the box is where the person should be: don't trust LiDAR here
    x, y = np.median(p[best, 0]), np.median(p[best, 1])
    return {"x_m": round(float(x), 2), "y_m": round(float(y), 2), "n_points": int(len(best))}


def path_clear(pts: np.ndarray) -> float | None:
    """Distance to the nearest obstacle in the car's path (None = clear for 40 m)."""
    p = pts[(pts[:, 0] > 4.0) & (pts[:, 0] < 40) & (np.abs(pts[:, 1]) < config.PATH_HALF_WIDTH_M)
            & (pts[:, 2] > config.GROUND_CLEARANCE_M) & (pts[:, 2] < 2.5)]
    if len(p) < config.MIN_LIDAR_POINTS:
        return None
    return round(float(np.sort(p[:, 0])[config.MIN_LIDAR_POINTS - 1]), 2)  # ignore single stray returns


def camera_depth(box, cam) -> float | None:
    h = box[3] - box[1]
    return cam.fy * config.PERSON_HEIGHT_M / h if h >= 8 else None


def camera_events(log: str) -> list[dict]:
    """Stage 1 (slow): YOLO on every sampled frame + camera-only position estimates."""
    cam = av2.camera(log)
    pairs = av2.sample_pairs(log)
    t0 = pairs[0][0]
    events = []
    for lidar_ts, cam_ts in pairs:
        dets = detect(av2.image_path(log, cam_ts))
        people = []
        for i, d in enumerate(x for x in dets if x["label"] == "person"):
            est = camera_estimate(d["box"], cam)
            people.append({"id": i, "conf": d["conf"], "box": d["box"],
                           "est_x_m": round(est[0], 1) if est else None,
                           "est_y_m": round(est[1], 1) if est else None,
                           "level": level_for(*est) if est else "none"})
        events.append({"t": round((lidar_ts - t0) / 1e9, 2), "source": "camera",
                       "objects": dict(Counter(d["label"] for d in dets)), "people": people})
    return events


def lidar_events(log: str, camera: list[dict]) -> list[dict]:
    """Stage 2 (fast): LiDAR path clearance + a measured position for each camera person box."""
    cam = av2.camera(log)
    pairs = av2.sample_pairs(log)
    t0 = pairs[0][0]
    by_t = {e["t"]: e for e in camera}
    events = []
    for lidar_ts, _ in pairs:
        t = round((lidar_ts - t0) / 1e9, 2)
        pts = av2.lidar(log, lidar_ts)
        pts = pts[pts[:, 2] > config.GROUND_CLEARANCE_M]
        uv, depth = project(pts, cam)
        front = depth > 0.5
        uv, depth, pts = uv[front], depth[front], pts[front]
        people = []
        for p in by_t[t]["people"]:
            m = lidar_measure(p["box"], uv, depth, pts, camera_depth(p["box"], cam))
            if m:
                people.append({"id": p["id"], **m, "level": level_for(m["x_m"], m["y_m"])})
        events.append({"t": t, "source": "lidar", "path_clear_m": path_clear(pts), "people": people})
    return events


def process_log(log: str, camera: list[dict] | None = None) -> list[dict]:
    """Both stages; pass existing camera events to redo only the LiDAR stage."""
    camera = camera or camera_events(log)
    lidar = lidar_events(log, camera)
    return [e for pair in zip(camera, lidar) for e in pair]


def events_path(log: str) -> Path:
    return Path("eval/events") / f"{log}.jsonl"


def load_events(log: str) -> list[dict]:
    with open(events_path(log), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def save_events(log: str, events: list[dict]) -> None:
    p = events_path(log)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")
