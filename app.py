"""Streamlit page: pick a recording, scrub through time, compare camera vs LiDAR, ask the agent.

    streamlit run app.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from road_reporter import config
from road_reporter.dataset import load_splits
from road_reporter.fusion import EventLog, fused_people
from road_reporter.perception import events_path, load_events
from road_reporter.tools import Toolbox

st.set_page_config(page_title="Multimodal Road Scene Reporter", layout="wide")
st.title("Multimodal Road Scene Reporter")
st.caption("Front camera (YOLO) + LiDAR → one event log → a tool-calling LLM agent that decides on a safety alert. "
           "Data: Argoverse 2 (CC BY-NC-SA 4.0).")

truth = json.loads(Path("eval/ground_truth.json").read_text())
splits = load_splits()
split = st.sidebar.radio("Split", ["test", "dev"])
logs = [lg for lg in splits[split] if events_path(lg).exists()]
log = st.sidebar.selectbox("Recording", logs, format_func=lambda lg: f"{lg[:8]} · truth: {truth[lg]['alert_level']}")
has_key = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
agent_name = st.sidebar.radio("Agent", ["gemini", "rules"], index=0 if has_key else 1,
                              help=None if has_key else "Set GEMINI_API_KEY in .env to use the Gemini agent.")
vision_only = st.sidebar.checkbox("Vision only (hide LiDAR)")
mods = ("camera",) if vision_only else ("camera", "lidar")

events = load_events(log)
gt = truth[log]
times = sorted({e["t"] for e in events})
t = st.select_slider("Time (s)", options=times, value=gt["first_time_at_level"] if gt["first_time_at_level"] in times else times[0])

left, right = st.columns([2, 3])
with left:
    try:
        import cv2

        from road_reporter import av2
        pairs = av2.sample_pairs(log)
        t0 = pairs[0][0]
        cam_ts = next(c for lts, c in pairs if round((lts - t0) / 1e9, 2) == t)
        img = cv2.imread(str(av2.image_path(log, cam_ts)))
        cam_ev = next(e for e in events if e["t"] == t and e["source"] == "camera")
        lid = {p["id"]: p for e in events if e["t"] == t and e["source"] == "lidar" for p in e["people"]}
        for p in cam_ev["people"]:
            x1, y1, x2, y2 = map(int, p["box"])
            cv2.rectangle(img, (x1, y1), (x2, y2), (61, 106, 255), 4)
            m = lid.get(p["id"])
            label = f"cam {p['est_x_m']}m" + (f" | lidar {m['x_m']}m" if m and not vision_only else "")
            cv2.putText(img, label, (x1, max(30, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (61, 106, 255), 5)
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=f"Front camera at t={t}s")
    except Exception:  # images are not in the repo; run `python -m road_reporter prepare` to download them
        st.info("Camera frames are downloaded by `python -m road_reporter prepare` (not stored in the repo).")

with right:
    rows = []
    for r in fused_people(EventLog(events, ("camera",))):
        if r["t"] == t and r["x_m"] is not None:
            rows.append({"x": r["x_m"], "y": r["y_m"], "what": "camera estimate"})
    if not vision_only:
        for r in fused_people(EventLog(events, ("camera", "lidar"))):
            if r["t"] == t and r["position_from"] == "lidar":
                rows.append({"x": r["x_m"], "y": r["y_m"], "what": "LiDAR measurement"})
    frame = next((f for f in gt["frames"] if f["t"] == t), {"vrus": []})
    rows += [{"x": v["x"], "y": v["y"], "what": "human label (truth)"} for v in frame["vrus"]]
    rows = [r for r in rows if 0 <= r["x"] <= 45 and abs(r["y"]) <= 15]  # only what fits in the view
    df = pd.DataFrame(rows or [{"x": None, "y": None, "what": "human label (truth)"}])
    W, H, M = config.PATH_HALF_WIDTH_M, config.HIGH_RANGE_M, config.MEDIUM_RANGE_M
    zones = pd.DataFrame([{"y1": -W, "y2": W, "x1": 0, "x2": H, "zone": "high"},
                          {"y1": -W, "y2": W, "x1": H, "x2": M, "zone": "medium"}])
    axes = dict(x=alt.X("y1:Q", scale=alt.Scale(domain=[15, -15]), title="metres left (+) / right (−)"),
                x2="y2", y=alt.Y("x1:Q", scale=alt.Scale(domain=[0, 45]), title="metres ahead"), y2="x2")
    zone = (alt.Chart(zones[zones.zone == "high"]).mark_rect(opacity=0.12, color="#e5484d").encode(**axes)
            + alt.Chart(zones[zones.zone == "medium"]).mark_rect(opacity=0.12, color="#f5a524").encode(**axes))
    kinds = ["camera estimate", "LiDAR measurement", "human label (truth)"]
    enc = dict(x="y:Q", y="x:Q",
               color=alt.Color("what:N", title=None, scale=alt.Scale(domain=kinds, range=["#ff6a3d", "#3d8bff", "#2a9d4b"])),
               shape=alt.Shape("what:N", title=None, scale=alt.Scale(domain=kinds, range=["square", "circle", "diamond"])))
    measured = alt.Chart(df[df["what"] != kinds[2]]).mark_point(filled=True, size=120, opacity=0.9).encode(**enc)
    truth_pts = alt.Chart(df[df["what"] == kinds[2]]).mark_point(filled=False, size=320, strokeWidth=2.5).encode(**enc)
    chart = zone + truth_pts + measured
    st.altair_chart(chart.properties(height=430, title="Bird's-eye view: pedestrians and cyclists"), width="stretch")
    st.caption("Shaded: the car's path (red = high-alert zone, amber = medium).")

st.markdown(f"**Ground truth for this recording:** `{gt['alert_level']}`")
q = st.text_input("Ask the agent", "Was any pedestrian or cyclist in or near the car's path?")
if st.button("Ask", type="primary"):
    from road_reporter.agent import GeminiAgent, RuleAgent
    try:
        agent = GeminiAgent() if agent_name == "gemini" else RuleAgent()
    except RuntimeError as e:
        st.error(str(e))
        st.stop()
    with st.spinner("Thinking…"):
        res = agent.run(q, Toolbox(EventLog(events, mods)))
    colour = {"none": "green", "low": "blue", "medium": "orange", "high": "red"}.get(res.alert_level, "gray")
    st.markdown(f"### Alert level: :{colour}[{res.alert_level or '?'}] · confidence {res.confidence or '?'}")
    st.write(res.answer.rsplit("\n", 1)[0] if res.answer.strip().endswith("}") else res.answer)
    with st.expander(f"Tool calls ({len(res.trace)})"):
        for step in res.trace:
            st.markdown(f"**{step['tool']}** `{json.dumps(step['args'])}`")
            st.json(step["result"], expanded=False)
