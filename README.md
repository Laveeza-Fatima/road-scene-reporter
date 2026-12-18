# Multimodal Road Scene Reporter

**Camera + LiDAR → one event log → a tool-calling LLM agent that decides whether a self-driving car should raise a safety alert about pedestrians and cyclists, and explains why.**

Built on real driving data (Argoverse 2), scored against human 3D labels, and run as a controlled experiment: the same agent with **vision only** vs **vision + LiDAR**.

![The app: camera frame with YOLO boxes, bird's-eye view with camera estimate, LiDAR measurement and the human label](docs/app.png)

---

## What it does

For each ~15 s recording from a car driving in a US city:

1. **Camera perception.** YOLOv8 finds people (and bicycles, cars, …) in the front camera, 2 frames per second. From the box height alone, a pinhole model gives a rough estimate of where each person is.
2. **LiDAR perception.** The roof LiDAR sweep is projected into the image. The points that land inside a person's box are split into depth clusters, and the cluster that agrees with the camera's rough guess is kept ("gating"). That gives a **measured** position.
3. **One event log.** Both sensors write timestamped events into a single log.
4. **An LLM agent (Gemini, function calling) answers a question about the recording**: *"Was any pedestrian or cyclist in or near the car's path?"* It works only through tools:

| Tool | Returns |
|---|---|
| `get_scene_summary` | duration, sensors, how many people were seen, the closest one to the path |
| `find_people(max_distance_m, max_lateral_m)` | every observation in a region, each tagged *measured (LiDAR)* or *estimated (camera)* |
| `get_frame(t)` | everything seen at one moment |
| `get_path_clearance` | LiDAR only: distance to the nearest obstacle in the lane |
| `send_alert(level, message)` | raises an alert (medium/high only) |

The tools return **facts only**: positions, times and sources. They never return the alert level, so the agent has to apply the policy itself rather than copy an answer. It ends with a short report and a JSON verdict `{"alert_level", "confidence"}`.

### The alert policy

| Level | A pedestrian / cyclist / other road user on foot or wheels was… |
|---|---|
| **high** | in the car's path (within 2 m of the centre line), 0–20 m ahead |
| **medium** | in the path 20–40 m ahead, **or** beside it (within 5 m) and within 20 m |
| **low** | visible within 40 m, but not near the path |
| **none** | nobody within 40 m |

A recording's level is the most serious moment in it.

## Why this is "multimodal" and how the experiment is fair

- **Ground truth comes from people, not from my pipeline.** Argoverse 2 has human-annotated 3D boxes. The policy is applied to those boxes (only ones the camera can see, with ≥5 LiDAR points on them) to get the true level per moment and per recording.
- **Same agent, same question, same policy text, two setups.** In *vision only* the LiDAR events are removed from the log and the LiDAR tool is hidden. Nothing else changes.
- **Dev/test split.** 150 validation recordings got a ground-truth level. From them I drew a **test set of 40 (10 per level)** and a separate **dev set of 20 (5 per level)**, seed 0. Every design decision (thresholds, clustering, gating) was made on dev. The test set was run **once**, at the end.
- **A rule baseline (`RuleAgent`)** applies the policy mechanically to the same tools. It shows how good the *perception* is, separately from how good the LLM's reasoning is.

## Results (test set, 40 recordings, run once)

### 1. Where is the person? (perception)

On the same 1,309 people that YOLO detected and a human labelled, comparing each position with the human label:

| Position from | Median error ahead | 90th percentile | Median error sideways | Within 1 m |
|---|---|---|---|---|
| Camera estimate (box height) | 1.69 m | 9.73 m | 0.34 m | 36% |
| **LiDAR measurement** | **0.14 m** | **0.79 m** | **0.11 m** | **91%** |

LiDAR measured 89% of detected people (the rest were too far or hidden, and keep the camera estimate).

### 2. Should the car alert? (every moment, 2 per second)

Rule baseline, 1,280 moments:

| Setup | Accuracy | False alarms | Misses | Alert recall | Alert precision |
|---|---|---|---|---|---|
| Vision only | 84% | 24 | 182 | 75% | 93% |
| **Vision + LiDAR** | **88%** | **22** | **127** | **85%** | **94%** |

*Alert* = medium or high. Adding LiDAR cut missed moments by 30% without adding false alarms.

### 3. Whole recordings (the agent's final answer)

Rule baseline, 40 recordings:

| Setup | Correct | False alarms | Misses | Alert recall | Alert precision |
|---|---|---|---|---|---|
| Vision only | 32/40 (80%) | 5 | 3 | 95% | 95% |
| Vision + LiDAR | 32/40 (80%) | 6 | 2 | 95% | 90% |

At the level of whole recordings, the two setups tie. LiDAR **fixed two** recordings (a cyclist in the lane 17–20 m ahead, which the camera estimated as further away, so *medium* instead of *high*; and a pedestrian 38 m ahead and 1.5 m to the side, which the camera put just outside the path). It **broke two**, both explained below. Taking the worst moment of a 15 s recording hides most of the per-moment gain, because one bad frame decides the answer.

Full tables: [`results/rules/summary.md`](results/rules/summary.md), [`results/finegrained/finegrained.md`](results/finegrained/finegrained.md). Every agent run, with its tool calls, is in `results/rules/traces.jsonl`.

### Gemini agent

The Gemini agent is fully implemented (`road_reporter/agent.py`) and is evaluated with the same command:

```bash
python -m road_reporter evaluate --agent gemini
```

Its results go to `results/gemini/`. This needs a free Gemini API key in `.env`. 80 runs fit in the free tier, and runs are resumable.

## What went wrong, and what I learned

**Found on dev: LiDAR made things worse at first.** The first version took the *nearest* cluster of points in each person box. For a small, far-away person, the box also covers the parked car in front of them, so the "measurement" was the car. On dev, vision + LiDAR got 17/20 against 19/20 for vision only. The fix was gating: keep the cluster whose depth agrees with the camera's rough guess (within 50% or 3 m), otherwise don't trust LiDAR for that box. After the fix both setups scored 19/20 on dev, and at the moment level vision + LiDAR had fewer false alarms than vision only (8 against 14 of 640 moments). There is a unit test for this case.

**Test-set errors, looked at one by one** (after the single test run, so none of this was tuned):

- *A detection where no one is labelled* (2 recordings, both setups). Low-confidence (0.36–0.41) YOLO "people" in recordings with no labelled pedestrians at all. This is a camera false positive.
- *Camera-only false alarms that LiDAR couldn't check* (2 recordings). A low-confidence detection whose box has no LiDAR cluster near the camera's guess. The pipeline then falls back to the camera estimate, which put it in the path. A stricter rule ("LiDAR sees the box but finds nothing there → drop it") would probably fix this. It would need to be designed on dev, not on these recordings.
- *Borderline geometry* (`51bbdd4d`). A crowd on the pavement 5–6 m to the side. The only *medium* moment in the labels is one person 4.85 m to the side, 15 cm inside the line. LiDAR placed them at 5.2–5.9 m (low). The camera got "medium" only because its estimate happened to be wrong in the right direction.
- *Gate accepted the wrong object* (`472a240a`). The camera guessed 21 m; a cluster at 12 m was within the gate (50% of 21 m). The person was really 39 m away.
- *Too far to see* (`96dd6923`). A pedestrian at 38–39 m that YOLO never detected. Both setups miss it.

## Limitations

- **"The path" is a straight strip ahead.** At turns and junctions the real path curves. Using the car's future trajectory (available in the dataset) would fix this.
- **One camera.** Only the front-centre camera is used, so people beside the car are out of view (this is the same for both setups, and the ground truth is limited to what this camera sees).
- **Recording-level truth is the worst moment.** That is strict: one label 15 cm inside a zone decides a whole recording.
- **40 test recordings is small.** One recording is 2.5 percentage points. The moment-level and position results (1,280 moments, 1,309 people) are the more reliable evidence.
- **Camera distance assumes everyone is 1.7 m tall**, so children, sitting people and cyclists are estimated badly. That is part of the point of the experiment.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add GEMINI_API_KEY for the Gemini agent (optional)

python -m pytest -q                              # 24 fast tests, no downloads
python -m road_reporter prepare                  # ground truth + split, download ~2.5 GB, YOLO + LiDAR
python -m road_reporter logs                     # test recordings and their true level
python -m road_reporter ask e1d68dde --agent rules --vision-only   # → medium (truth: high)
python -m road_reporter ask e1d68dde --agent rules --trace         # with LiDAR → high
python -m road_reporter evaluate --agent rules   # → results/rules/
python -m road_reporter finegrained              # → results/finegrained/
streamlit run app.py                             # the page in the screenshot
```

`eval/events/` already holds the perception output for all 60 recordings, so `ask`, `evaluate` and `finegrained` work without downloading anything. The app and `prepare` need the raw data.

## Code map

```
road_reporter/
  config.py        thresholds and the alert policy text
  av2.py           Argoverse 2 access: public S3 bucket, caching, calibration, camera/LiDAR pairing
  geometry.py      projection car ↔ camera, the policy as a function level_for(x, y)
  ground_truth.py  human 3D labels → true level per moment and per recording
  dataset.py       pick test/dev recordings, download their frames
  perception.py    YOLO (camera) and LiDAR measurement with clustering + gating
  fusion.py        event log, best position per person, facts-only summary
  tools.py         the agent's tools (vision-only mode hides LiDAR everywhere)
  agent.py         Gemini function-calling loop, rule baseline, verdict parsing
  evaluate.py      recording-level scoring, confusion matrices
  finegrained.py   per-moment scoring and position error
app.py             Streamlit page
```

## Credits

- **Data:** Argoverse 2 Sensor Dataset, B. Wilson et al., NeurIPS Datasets and Benchmarks 2021, [argoverse.org](https://www.argoverse.org), licensed **CC BY-NC-SA 4.0**. The derived files in `eval/` and the screenshot in `docs/` are shared under the same licence (see [`eval/DATA_LICENSE.md`](eval/DATA_LICENSE.md)). Raw data is not in this repository.
- **Detector:** YOLOv8 by Ultralytics.
- **Built with AI assistance** (Claude). I directed the project, chose the design and checked the results.
