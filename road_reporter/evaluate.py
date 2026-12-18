"""Evaluation: every recording in a split, twice (vision only, vision + LiDAR), against the human labels.

  correct      predicted level == ground-truth level
  false alarm  predicted level is HIGHER than the truth
  miss         predicted level is LOWER than the truth
Also reported: how well "is this a medium-or-high situation?" is caught (recall)
and how often such alerts are right (precision), since that is what a safety
alert is for.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .dataset import load_splits
from .fusion import LEVEL_ORDER, EventLog
from .perception import load_events
from .tools import Toolbox

SETUPS = {"vision_only": ("camera",), "vision_lidar": ("camera", "lidar")}
NAMES = {"vision_only": "Vision only", "vision_lidar": "Vision + LiDAR"}
QUESTION = ("Review this recording from the front of the car. Was any pedestrian or cyclist in or near the car's "
            "path? Report what happened and the right alert level.")


def outcome(pred: str | None, truth: str) -> str:
    if pred is None:
        return "no_answer"
    d = LEVEL_ORDER[pred] - LEVEL_ORDER[truth]
    return "correct" if d == 0 else "false_alarm" if d > 0 else "miss"


def evaluate(agent, split: str = "test", out_dir: str | Path = "results/rules", logs: list[str] | None = None,
             setups=SETUPS, resume: bool = True) -> dict:
    truth = json.loads(Path("eval/ground_truth.json").read_text())
    logs = logs or load_splits()[split]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "traces.jsonl"
    done = {}
    if resume and trace_path.exists():  # an interrupted LLM run picks up where it stopped
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            done[(d["log"], d["setup"])] = d
    with open(trace_path, "a", encoding="utf-8") as traces:
        for i, log in enumerate(logs):
            events = load_events(log)
            for setup, mods in setups.items():
                if (log, setup) in done:
                    continue
                res = agent.run(QUESTION, Toolbox(EventLog(events, mods)))
                d = {"log": log, "setup": setup, "truth": truth[log]["alert_level"], **res.to_dict()}
                traces.write(json.dumps(d, default=str) + "\n")
                traces.flush()
                done[(log, setup)] = d
                print(f"  {i + 1:>2}/{len(logs)} {log[:8]} {setup:<13} truth {d['truth']:<6} "
                      f"got {str(res.alert_level):<6} {outcome(res.alert_level, d['truth'])}", flush=True)

    rows = []
    for log in logs:
        for setup in setups:
            d = done[(log, setup)]
            rows.append({"log": log, "setup": setup, "truth": d["truth"], "predicted": d["alert_level"] or "",
                         "confidence": d["confidence"] or "", "outcome": outcome(d["alert_level"], d["truth"]),
                         "tool_calls": len(d["trace"])})
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {s: score([r for r in rows if r["setup"] == s]) for s in setups}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    (out_dir / "summary.md").write_text(markdown(summary, rows), encoding="utf-8")
    return summary


def score(rows: list[dict]) -> dict:
    n = len(rows)
    c = sum(r["outcome"] == "correct" for r in rows)
    serious = lambda lvl: lvl in ("medium", "high")  # noqa: E731
    tp = sum(serious(r["truth"]) and serious(r["predicted"]) for r in rows)
    fp = sum(not serious(r["truth"]) and serious(r["predicted"]) for r in rows)
    fn = sum(serious(r["truth"]) and not serious(r["predicted"]) for r in rows)
    confusion = {t: {p: sum(r["truth"] == t and r["predicted"] == p for r in rows) for p in LEVEL_ORDER}
                 for t in LEVEL_ORDER}
    return {"recordings": n, "correct": c, "accuracy": round(c / n, 3),
            "within_one_level": round(sum(r["predicted"] in LEVEL_ORDER and
                                          abs(LEVEL_ORDER[r["predicted"]] - LEVEL_ORDER[r["truth"]]) <= 1
                                          for r in rows) / n, 3),
            "false_alarms": sum(r["outcome"] == "false_alarm" for r in rows),
            "misses": sum(r["outcome"] == "miss" for r in rows),
            "no_answer": sum(r["outcome"] == "no_answer" for r in rows),
            "alert_recall": round(tp / (tp + fn), 3) if tp + fn else None,
            "alert_precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "confusion": confusion}


def markdown(summary: dict, rows: list[dict]) -> str:
    pct = lambda v: "–" if v is None else f"{v:.0%}"  # noqa: E731
    lines = ["| Setup | Correct | Accuracy | False alarms | Misses | Alert recall | Alert precision |",
             "|---|---|---|---|---|---|---|"]
    for s, v in summary.items():
        lines.append(f"| {NAMES.get(s, s)} | {v['correct']}/{v['recordings']} | {pct(v['accuracy'])} | "
                     f"{v['false_alarms']} | {v['misses']} | {pct(v['alert_recall'])} | {pct(v['alert_precision'])} |")
    lines.append("")
    lines.append("Alert recall/precision: medium or high treated as \"raise an alert\".")
    for s, v in summary.items():
        lines += ["", f"**{NAMES.get(s, s)}**: confusion matrix (rows = truth, columns = predicted)", "",
                  "| truth \\ predicted | " + " | ".join(LEVEL_ORDER) + " |", "|---" * (len(LEVEL_ORDER) + 1) + "|"]
        for t, cols in v["confusion"].items():
            lines.append(f"| {t} | " + " | ".join(str(cols[p]) for p in LEVEL_ORDER) + " |")
    return "\n".join(lines) + "\n"
