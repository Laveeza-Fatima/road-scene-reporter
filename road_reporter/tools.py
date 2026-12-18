"""The agent's tools: exact data from the event log, never prose.

With modalities=("camera",) the LiDAR tool disappears and every other tool only
sees camera events, which is how the vision-only setup is built.
"""
from __future__ import annotations

from . import config
from .fusion import EventLog, fused_people, summarize


class Toolbox:
    def __init__(self, log: EventLog):
        self.log = log
        self.modalities = log.modalities
        self.alerts: list[dict] = []

    def get_scene_summary(self) -> dict:
        return summarize(self.log)

    def find_people(self, max_distance_m: float = config.LOW_RANGE_M, max_lateral_m: float | None = None) -> dict:
        """Person observations ahead of the car, optionally only within |y| <= max_lateral_m."""
        rows = []
        for r in fused_people(self.log):
            if r["x_m"] is None or not 0 < r["x_m"] <= float(max_distance_m):
                continue
            if max_lateral_m is not None and abs(r["y_m"]) > float(max_lateral_m):
                continue
            rows.append({k: v for k, v in r.items() if k != "level"})
        return {"max_distance_m": max_distance_m, "max_lateral_m": max_lateral_m, "count": len(rows),
                "frames": len({r["t"] for r in rows}), "observations": rows[:60], "truncated": len(rows) > 60}

    def get_frame(self, t: float) -> dict:
        times = sorted({e["t"] for e in self.log.events})
        if not times:
            return {"error": "no events"}
        nearest = min(times, key=lambda x: abs(x - float(t)))
        events = [{**e, "people": [{k: v for k, v in p.items() if k != "level"} for p in e["people"]]}
                  for e in self.log.query(nearest, nearest)]
        return {"t": nearest, "events": events}

    def get_path_clearance(self) -> dict:
        ev = self.log.query(source="lidar")
        return {"note": "distance (m, from the rear axle) to the nearest LiDAR return in the car's path; "
                        "null = nothing within 40 m. Includes vehicles, poles and anything else.",
                "series": [{"t": e["t"], "path_clear_m": e["path_clear_m"]} for e in ev]}

    def send_alert(self, level: str, message: str) -> dict:
        level = str(level).lower().strip()
        if level not in ("medium", "high"):
            return {"ok": False, "error": "send_alert is only for medium or high"}
        a = {"level": level, "message": message}
        self.alerts.append(a)
        return {"ok": True, **a}

    # ---- for the LLM -----------------------------------------------------
    def call(self, name: str, args: dict) -> dict:
        if name not in {d["name"] for d in self.declarations()}:
            return {"error": f"unknown tool {name}"}
        try:
            return getattr(self, name)(**args)
        except (TypeError, ValueError) as e:
            return {"error": f"bad arguments for {name}: {e}"}

    def declarations(self) -> list[dict]:
        lidar = "lidar" in self.modalities
        decls = [
            {"name": "get_scene_summary",
             "description": "Facts about the whole recording: how often people were seen, the person closest "
                            "to the car's path" + (", and LiDAR coverage" if lidar else "") + ".",
             "parameters": {"type": "object", "properties": {}}},
            {"name": "find_people",
             "description": "Every observation of a person ahead of the car: time t (s), x_m = metres ahead "
                            "(from the rear axle), y_m = metres to the left (negative = right), and whether the "
                            "position was " + ("measured by LiDAR or only estimated from the camera image."
                                               if lidar else "estimated from the camera image (box height)."),
             "parameters": {"type": "object", "properties": {
                 "max_distance_m": {"type": "number", "description": "Only people at most this far ahead."},
                 "max_lateral_m": {"type": "number", "description": "Only people with |y_m| at most this."}},
                 "required": ["max_distance_m"]}},
            {"name": "get_frame",
             "description": "All raw events at one moment (seconds since the recording started).",
             "parameters": {"type": "object", "properties": {"t": {"type": "number"}}, "required": ["t"]}},
            {"name": "send_alert",
             "description": "Raise an alert. Call it once, only if the level is medium or high.",
             "parameters": {"type": "object", "properties": {
                 "level": {"type": "string", "enum": ["medium", "high"]},
                 "message": {"type": "string", "description": "One sentence: who, where, when."}},
                 "required": ["level", "message"]}},
        ]
        if lidar:
            decls.insert(3, {"name": "get_path_clearance",
                             "description": "LiDAR distance to the nearest obstacle in the car's path at each moment.",
                             "parameters": {"type": "object", "properties": {}}})
        return decls
