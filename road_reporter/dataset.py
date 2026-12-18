"""Pick the recordings: a balanced TEST set (only for final scores) and a separate DEV set (for building/tuning)."""
from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import av2, config
from .ground_truth import log_truth

SPLITS = Path("eval/splits.json")


def make_splits(per_level_test: int = 10, per_level_dev: int = 5, seed: int = 0) -> dict:
    """Ground truth for every validation log, then a seeded, class-balanced draw."""
    logs = av2.list_logs()
    with ThreadPoolExecutor(8) as ex:
        truths = list(ex.map(log_truth, logs))
    by_level: dict[str, list[str]] = {lvl: [] for lvl in config.ALERT_LEVELS}
    for t in truths:
        by_level[t["alert_level"]].append(t["log"])
    rng = random.Random(seed)
    test, dev = [], []
    for lvl in config.ALERT_LEVELS:
        pool = sorted(by_level[lvl])
        rng.shuffle(pool)
        test += pool[:per_level_test]
        dev += pool[per_level_test:per_level_test + per_level_dev]
    splits = {"seed": seed, "pool_size": len(logs),
              "pool_levels": {k: len(v) for k, v in by_level.items()},
              "test": sorted(test), "dev": sorted(dev)}
    SPLITS.parent.mkdir(parents=True, exist_ok=True)
    SPLITS.write_text(json.dumps(splits, indent=1))
    truth_path = Path("eval/ground_truth.json")
    keep = set(test) | set(dev)
    truth_path.write_text(json.dumps({t["log"]: t for t in truths if t["log"] in keep}, indent=1))
    return splits


def load_splits() -> dict:
    return json.loads(SPLITS.read_text())


def download(logs: list[str], workers: int = 12) -> None:
    """Fetch the sampled camera frames and LiDAR sweeps (2 per second) for each log."""
    jobs = []
    for log in logs:
        av2.camera(log)
        for lidar_ts, cam_ts in av2.sample_pairs(log):
            jobs.append((log, f"sensors/lidar/{lidar_ts}.feather"))
            jobs.append((log, f"sensors/cameras/{config.CAMERA}/{cam_ts}.jpg"))
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: av2.fetch(*j), jobs))
