"""Event log + fusion.

Every recording is one time-ordered list of events from two sources:
    {"t": 3.5, "source": "camera", "objects": {...}, "people": [{"id", "est_x_m", "est_y_m", "level", ...}]}
    {"t": 3.5, "source": "lidar",  "path_clear_m": 10.7, "people": [{"id", "x_m", "y_m", "n_points", "level"}]}

Camera and LiDAR events share `t` (seconds since the recording started), and each
LiDAR person carries the `id` of the camera box it measured, so fusing them is a join
on (t, id): the LiDAR position replaces the camera's estimate when it exists.
"""
from __future__ import annotations

from collections import defaultdict

from . import config
from .geometry import max_level

LEVEL_ORDER = {lvl: i for i, lvl in enumerate(config.ALERT_LEVELS)}
MIN_FRAMES = 1   # a level must be reached in at least this many sampled frames (chosen on the dev set)


class EventLog:
    def __init__(self, events: list[dict], modalities=("camera", "lidar")):
        self.modalities = tuple(modalities)
        self.events = sorted((e for e in events if e["source"] in self.modalities), key=lambda e: (e["t"], e["source"]))

    def query(self, start: float | None = None, end: float | None = None, source: str | None = None) -> list[dict]:
        return [e for e in self.events
                if (start is None or e["t"] >= start) and (end is None or e["t"] <= end)
                and (source is None or e["source"] == source)]

    @property
    def duration(self) -> float:
        return self.events[-1]["t"] if self.events else 0.0


def fused_people(log: EventLog) -> list[dict]:
    """One row per person per frame, with the best position available."""
    lidar = {(e["t"], p["id"]): p for e in log.query(source="lidar") for p in e["people"]}
    rows = []
    for e in log.query(source="camera"):
        for p in e["people"]:
            m = lidar.get((e["t"], p["id"]))
            if m:
                rows.append({"t": e["t"], "id": p["id"], "conf": p["conf"], "x_m": m["x_m"], "y_m": m["y_m"],
                             "position_from": "lidar", "lidar_points": m["n_points"], "level": m["level"]})
            else:
                rows.append({"t": e["t"], "id": p["id"], "conf": p["conf"], "x_m": p["est_x_m"], "y_m": p["est_y_m"],
                             "position_from": "camera_estimate", "level": p["level"]})
    return rows


def frame_levels(rows: list[dict]) -> dict[float, str]:
    by_t: dict[float, list[str]] = defaultdict(list)
    for r in rows:
        by_t[r["t"]].append(r["level"])
    return {t: max_level(v) for t, v in by_t.items()}


def worst_level(levels: dict[float, str], min_frames: int = MIN_FRAMES) -> tuple[str, float | None]:
    """Highest level reached in at least `min_frames` sampled frames, and when it first happened."""
    for lvl in reversed(config.ALERT_LEVELS[1:]):
        hits = sorted(t for t, v in levels.items() if LEVEL_ORDER[v] >= LEVEL_ORDER[lvl])
        if len(hits) >= min_frames:
            return lvl, hits[0]
    return "none", None


def policy_level(log: EventLog) -> tuple[str, float | None]:
    """The alert policy applied mechanically (used by the rule baseline, not shown to the LLM)."""
    return worst_level(frame_levels(fused_people(log)))


def summarize(log: EventLog) -> dict:
    """Facts about the recording for the agent. Deliberately no alert level: the agent decides."""
    cam = log.query(source="camera")
    rows = [r for r in fused_people(log) if r["x_m"] is not None and r["x_m"] > 0]
    closest = min(rows, key=lambda r: (abs(r["y_m"]) > config.PATH_HALF_WIDTH_M, r["x_m"]), default=None)
    out = {
        "duration_s": log.duration,
        "sources_available": list(log.modalities),
        "camera_frames": len(cam),
        "frames_with_person": sum(1 for e in cam if e["people"]),
        "max_people_in_one_frame": max((len(e["people"]) for e in cam), default=0),
        "vehicles_seen_max": max((sum(e["objects"].get(k, 0) for k in ("car", "truck", "bus")) for e in cam), default=0),
        "person_observations_ahead": len(rows),
        "closest_person_to_path": {k: v for k, v in closest.items() if k != "level"} if closest else None,
    }
    if "lidar" in log.modalities:
        clear = [e["path_clear_m"] for e in log.query(source="lidar") if e["path_clear_m"] is not None]
        out["lidar"] = {
            "person_positions_measured_by_lidar": sum(1 for r in rows if r["position_from"] == "lidar"),
            "person_positions_camera_estimate_only": sum(1 for r in rows if r["position_from"] != "lidar"),
            "nearest_obstacle_in_path_m": min(clear) if clear else None,
        }
    return out
