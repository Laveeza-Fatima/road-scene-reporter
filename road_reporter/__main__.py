"""Command line: python -m road_reporter <command> ...  (-h for help)"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from . import config

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass


def make_agent(name: str, model: str | None = None):
    if name == "gemini":
        from .agent import GeminiAgent
        return GeminiAgent(model or config.GEMINI_MODEL)
    from .agent import RuleAgent
    return RuleAgent()


def cmd_prepare(a):
    from .dataset import download, load_splits, make_splits
    from .perception import events_path, process_log, save_events
    if a.resplit or not Path("eval/splits.json").exists():
        s = make_splits()
        print(f"Ground truth for {s['pool_size']} recordings: {s['pool_levels']}")
    s = load_splits()
    logs = s["dev"] + s["test"]
    print(f"Downloading sampled camera frames and LiDAR sweeps for {len(logs)} recordings…")
    download(logs)
    from .perception import load_events
    for i, log in enumerate(logs):
        if events_path(log).exists() and a.redo_lidar:
            camera = [e for e in load_events(log) if e["source"] == "camera"]
            save_events(log, process_log(log, camera))  # keep YOLO's output, redo the LiDAR stage
        elif events_path(log).exists() and not a.redo:
            continue
        else:
            save_events(log, process_log(log))
        print(f"  perception {i + 1}/{len(logs)} {log}")
    print("Done. Events are in eval/events/.")


def cmd_ask(a):
    from .fusion import EventLog
    from .perception import load_events
    from .tools import Toolbox
    if not Path(f"eval/events/{a.log}.jsonl").exists():  # allow a short id such as 02678d04
        hits = [f.stem for f in Path("eval/events").glob(f"{a.log}*.jsonl")]
        if len(hits) != 1:
            raise RuntimeError(f"no single recording matches '{a.log}' (try: python -m road_reporter logs)")
        a.log = hits[0]
    mods = ("camera",) if a.vision_only else ("camera", "lidar")
    tb = Toolbox(EventLog(load_events(a.log), mods))
    res = make_agent(a.agent, a.model).run(a.question, tb)
    if a.trace:
        for step in res.trace:
            print(f"→ {step['tool']}({json.dumps(step['args'])})")
            print("  " + json.dumps(step["result"], default=str)[:500])
        print()
    print(res.answer)
    truth = json.loads(Path("eval/ground_truth.json").read_text()).get(a.log)
    if truth:
        print(f"\n(ground truth from the human labels: {truth['alert_level']})")


def cmd_evaluate(a):
    from .evaluate import evaluate
    out = a.out or f"results/{a.agent}{'_' + a.split if a.split != 'test' else ''}"
    evaluate(make_agent(a.agent, a.model), a.split, out, resume=not a.fresh)
    print()
    print(Path(out, "summary.md").read_text(encoding="utf-8"))


def cmd_finegrained(a):
    from .dataset import load_splits
    from .finegrained import evaluate_finegrained
    out = a.out or f"results/finegrained{'_' + a.split if a.split != 'test' else ''}"
    evaluate_finegrained(load_splits()[a.split], out)
    print(Path(out, "finegrained.md").read_text(encoding="utf-8"))


def cmd_logs(a):
    from .dataset import load_splits
    truth = json.loads(Path("eval/ground_truth.json").read_text())
    for log in load_splits()[a.split]:
        t = truth[log]
        print(f"{log}  truth {t['alert_level']:<6} first at t={t['first_time_at_level']}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="road_reporter", description="Multimodal Road Scene Reporter")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare", help="ground truth, splits, download and perception (YOLO + LiDAR)")
    s.add_argument("--resplit", action="store_true", help="redo the test/dev split")
    s.add_argument("--redo", action="store_true", help="re-run perception even if events exist")
    s.add_argument("--redo-lidar", action="store_true", help="keep the YOLO output, re-run only the LiDAR stage")
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser("logs", help="list the recordings in a split with their ground truth")
    s.add_argument("--split", default="test", choices=["test", "dev"])
    s.set_defaults(fn=cmd_logs)

    s = sub.add_parser("ask", help="ask the agent about one recording")
    s.add_argument("log")
    s.add_argument("question", nargs="?", default="Was any pedestrian or cyclist in or near the car's path?")
    s.add_argument("--agent", choices=["gemini", "rules"], default="gemini")
    s.add_argument("--model", help=f"Gemini model (default {config.GEMINI_MODEL})")
    s.add_argument("--vision-only", action="store_true")
    s.add_argument("--trace", action="store_true")
    s.set_defaults(fn=cmd_ask)

    s = sub.add_parser("evaluate", help="score an agent: vision only vs vision + LiDAR")
    s.add_argument("--agent", choices=["gemini", "rules"], default="rules")
    s.add_argument("--model")
    s.add_argument("--split", default="test", choices=["test", "dev"])
    s.add_argument("--out")
    s.add_argument("--fresh", action="store_true", help="ignore saved traces and start over")
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("finegrained", help="per-moment scores and camera vs LiDAR position error")
    s.add_argument("--split", default="test", choices=["test", "dev"])
    s.add_argument("--out")
    s.set_defaults(fn=cmd_finegrained)

    a = p.parse_args(argv)
    try:
        a.fn(a)
    except (RuntimeError, FileNotFoundError, KeyError) as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
