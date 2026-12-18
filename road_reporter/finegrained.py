"""Finer-grained evaluation of the perception + fusion (no LLM involved).

1. Per-moment alert accuracy: at every sampled moment (2 per second), the policy
   applied to the system's positions vs the policy applied to the human labels.
2. Position error: for every detected person that matches a labelled one, how far
   the system's position is from the label: camera estimate vs LiDAR measurement.

Matching: a labelled pedestrian/cyclist matches a YOLO box if its 3D centre
projects inside the box (the closest to the box centre wins).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import av2, config
from .fusion import LEVEL_ORDER, EventLog, fused_people, frame_levels
from .geometry import project
from .perception import load_events

SETUPS = {"vision_only": ("camera",), "vision_lidar": ("camera", "lidar")}


def _matches(log: str, events: list[dict]) -> list[dict]:
    ann = av2.annotations(log)
    cam = av2.camera(log)
    pairs = av2.sample_pairs(log)
    t0 = pairs[0][0]
    ts_of = {round((lts - t0) / 1e9, 2): lts for lts, _ in pairs}
    lidar = {(e["t"], p["id"]): p for e in events if e["source"] == "lidar" for p in e["people"]}
    out = []
    for e in (e for e in events if e["source"] == "camera"):
        a = ann[(ann.timestamp_ns == ts_of[e["t"]]) & ann.category.isin(config.VRU_CATEGORIES)
                & (ann.num_interior_pts >= config.MIN_LIDAR_POINTS)]
        if a.empty or not e["people"]:
            continue
        centres = a[["tx_m", "ty_m", "tz_m"]].to_numpy(float)
        uv, z = project(centres, cam)
        for p in e["people"]:
            x1, y1, x2, y2 = p["box"]
            inside = (z > 0) & (uv[:, 0] >= x1) & (uv[:, 0] <= x2) & (uv[:, 1] >= y1) & (uv[:, 1] <= y2)
            if not inside.any() or p["est_x_m"] is None:
                continue
            idx = np.where(inside)[0]
            c = ((x1 + x2) / 2, (y1 + y2) / 2)
            j = idx[np.argmin([(uv[i, 0] - c[0]) ** 2 + (uv[i, 1] - c[1]) ** 2 for i in idx])]
            gx, gy = centres[j, 0], centres[j, 1]
            m = lidar.get((e["t"], p["id"]))
            out.append({"log": log, "t": e["t"], "truth_x": gx, "truth_y": gy,
                        "cam_err_x": abs(p["est_x_m"] - gx), "cam_err_y": abs(p["est_y_m"] - gy),
                        "lidar_err_x": abs(m["x_m"] - gx) if m else None,
                        "lidar_err_y": abs(m["y_m"] - gy) if m else None})
    return out


def evaluate_finegrained(logs: list[str], out_dir: str | Path) -> dict:
    truth = json.loads(Path("eval/ground_truth.json").read_text())
    moments = {s: [] for s in SETUPS}
    matches = []
    for log in logs:
        events = load_events(log)
        gt = {f["t"]: f["level"] for f in truth[log]["frames"]}
        for s, mods in SETUPS.items():
            pred = frame_levels(fused_people(EventLog(events, mods)))
            for t, g in gt.items():
                moments[s].append((g, pred.get(t, "none")))
        matches += _matches(log, events)

    result = {"moments": {}, "position_error": {}}
    for s, pairs in moments.items():
        serious = lambda lvl: lvl in ("medium", "high")  # noqa: E731
        tp = sum(serious(g) and serious(p) for g, p in pairs)
        fp = sum(not serious(g) and serious(p) for g, p in pairs)
        fn = sum(serious(g) and not serious(p) for g, p in pairs)
        result["moments"][s] = {
            "moments": len(pairs), "accuracy": round(sum(g == p for g, p in pairs) / len(pairs), 3),
            "false_alarms": sum(LEVEL_ORDER[p] > LEVEL_ORDER[g] for g, p in pairs),
            "misses": sum(LEVEL_ORDER[p] < LEVEL_ORDER[g] for g, p in pairs),
            "alert_recall": round(tp / (tp + fn), 3) if tp + fn else None,
            "alert_precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "alert_moments_in_truth": tp + fn}
    both = [m for m in matches if m["lidar_err_x"] is not None]
    med = lambda v: round(float(np.median(v)), 2) if len(v) else None  # noqa: E731
    p90 = lambda v: round(float(np.percentile(v, 90)), 2) if len(v) else None  # noqa: E731
    result["position_error"] = {
        "matched_people": len(matches),
        "with_lidar_measurement": len(both),
        "lidar_coverage": round(len(both) / len(matches), 3) if matches else None,
        "on_people_with_lidar": {
            "camera_median_m": med([m["cam_err_x"] for m in both]), "camera_p90_m": p90([m["cam_err_x"] for m in both]),
            "lidar_median_m": med([m["lidar_err_x"] for m in both]), "lidar_p90_m": p90([m["lidar_err_x"] for m in both]),
            "camera_lateral_median_m": med([m["cam_err_y"] for m in both]),
            "lidar_lateral_median_m": med([m["lidar_err_y"] for m in both])},
        "camera_median_all_m": med([m["cam_err_x"] for m in matches]),
        "within_1m": {"camera": round(np.mean([m["cam_err_x"] <= 1 for m in both]), 3) if both else None,
                      "lidar": round(np.mean([m["lidar_err_x"] <= 1 for m in both]), 3) if both else None},
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "finegrained.json").write_text(json.dumps(result, indent=1))
    (out_dir / "finegrained.md").write_text(markdown(result), encoding="utf-8")
    return result


def markdown(r: dict) -> str:
    pct = lambda v: "–" if v is None else f"{v:.0%}"  # noqa: E731
    names = {"vision_only": "Vision only", "vision_lidar": "Vision + LiDAR"}
    lines = ["**Per moment** (every sampled moment, 2 per second)", "",
             "| Setup | Moments | Accuracy | False alarms | Misses | Alert recall | Alert precision |",
             "|---|---|---|---|---|---|---|"]
    for s, v in r["moments"].items():
        lines.append(f"| {names[s]} | {v['moments']} | {pct(v['accuracy'])} | {v['false_alarms']} | {v['misses']} | "
                     f"{pct(v['alert_recall'])} | {pct(v['alert_precision'])} |")
    pe = r["position_error"]
    o = pe["on_people_with_lidar"]
    lines += ["", f"**Position error** ({pe['matched_people']} detected people matched to a human label; "
                  f"LiDAR measured {pe['with_lidar_measurement']} of them, {pct(pe['lidar_coverage'])})", "",
              "| Position from | Median error ahead | 90th percentile | Median error sideways | Within 1 m |",
              "|---|---|---|---|---|",
              f"| Camera estimate | {o['camera_median_m']} m | {o['camera_p90_m']} m | {o['camera_lateral_median_m']} m | "
              f"{pct(pe['within_1m']['camera'])} |",
              f"| LiDAR measurement | {o['lidar_median_m']} m | {o['lidar_p90_m']} m | {o['lidar_lateral_median_m']} m | "
              f"{pct(pe['within_1m']['lidar'])} |",
              "", "(Compared on the same people: those LiDAR could measure.)"]
    return "\n".join(lines) + "\n"
