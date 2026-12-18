# Interview notes: Multimodal Road Scene Reporter

## 30-second pitch

I built a system where an LLM agent reviews a self-driving car's sensor recording and decides whether it should have raised a safety alert about pedestrians or cyclists. A camera with YOLO and a LiDAR both write into one event log. A Gemini agent queries the log through tools and gives a report and a verdict. I used real Argoverse 2 data with human 3D labels as ground truth. I ran it as a controlled experiment, vision only against vision + LiDAR, with a dev/test split. On the test set LiDAR cut the median position error from 1.7 m to 0.14 m, and it cut missed alert moments by 30%.

## Likely questions

**Why is it multimodal, and not just two models?**
The modalities do different jobs. The camera says *what* (it's a person); the LiDAR says *where* (12.1 m ahead, 1.2 m left). The camera alone can only guess distance from box height, assuming a 1.7 m person. Fusion happens at the box level: LiDAR points are projected into the image and associated with YOLO boxes.

**How did you get ground truth without labelling anything?**
Argoverse 2 has human-annotated 3D boxes. I applied my alert policy to those boxes, counting only ones the front camera can see and that have at least 5 LiDAR points on them, which gives a true level for every moment and every recording.

**How do you know the LLM isn't just copying an answer?**
The tools return facts only: positions, times, and whether each position was measured or estimated. They never return the alert level. The agent has to apply the policy itself. There is a test that checks no tool output contains a level.

**What was the hardest bug?**
On dev, adding LiDAR made results *worse* (17/20 against 19/20). For a small far-away person, the box also covers the car in front of them, and I was taking the nearest LiDAR points, which hit the car. The fix was to cluster the points by depth and keep the cluster that agrees with the camera's rough distance (gating), rejecting LiDAR if nothing agrees. After that, both setups scored 19/20 on dev and vision + LiDAR had fewer false alarms per moment.

**Why do both setups get 80% at the recording level if LiDAR is so much better?**
A recording's level is its single worst moment, so one bad frame decides 15 seconds. The camera's errors are large but often in a direction that doesn't change the level. At the moment level (1,280 moments) and the position level (1,309 people) the gain is clear. With 40 recordings, one recording is 2.5 points, so I trust the larger evaluations more. I also went through every test error by hand: two were camera false positives with no LiDAR support, one was a person 15 cm inside a zone boundary, and one was a pedestrian at 39 m that YOLO never detected.

**How did you avoid overfitting to the test set?**
Every design choice (thresholds, cluster gap, gate size, how many frames count) was made on a separate 20-recording dev set. The 40-recording test set was run once at the end. I wrote down the fix I would try next (drop camera-only detections when LiDAR sees the box but finds nothing there) but did not apply it, because I only noticed it by looking at test errors.

**What would you do next?**
- Use the car's real future trajectory as "the path" instead of a straight strip.
- Use all seven ring cameras.
- Track people over time instead of judging each frame separately.
- Try the stricter LiDAR rejection on dev.
- Compare LLMs (and the rule baseline) on the same tools.

**What's the rule baseline for?**
It applies the policy mechanically to the same tools. It separates "is the perception good?" from "does the LLM reason correctly over it?". If the LLM scores below the rule baseline, the problem is reasoning; if both are wrong, it's perception.

## Numbers to remember (test set)

- Position error, median: camera 1.69 m, LiDAR 0.14 m. Within 1 m: 36% against 91%.
- Moments: accuracy 84% → 88%; misses 182 → 127; alert recall 75% → 85%.
- Recordings: 32/40 for both; LiDAR fixed 2 and broke 2.
- Data: 150 recordings labelled; test 40 (10 per level), dev 20 (5 per level).
