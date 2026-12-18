"""Settings and the alert policy, in one place.

Distances are in metres in the car's frame (Argoverse 2 "egovehicle" frame):
x = forward from the rear axle, y = to the left, z = up.
"""
from __future__ import annotations

import os
from pathlib import Path

DATA_DIR = Path(os.getenv("RSR_DATA", "data"))
S3 = "https://argoverse.s3.amazonaws.com/datasets/av2/sensor/val"
CAMERA = "ring_front_center"
SAMPLE_HZ = 2.0                 # process 2 camera+LiDAR pairs per second of driving
MAX_PAIR_GAP_S = 0.06           # a camera frame and a LiDAR sweep are a pair if <= 60 ms apart

# ---- Who counts as a vulnerable road user (VRU) --------------------------
VRU_CATEGORIES = ("PEDESTRIAN", "BICYCLIST", "MOTORCYCLIST", "WHEELED_RIDER", "WHEELCHAIR", "STROLLER")
YOLO_VRU_LABELS = ("person",)   # riders on bikes are detected as "person" by COCO YOLO

# ---- Alert policy (used for the ground truth AND by both agents) ---------
PATH_HALF_WIDTH_M = 2.0         # "in the car's path" = within 2 m left/right of the centre line
NEAR_PATH_HALF_WIDTH_M = 5.0    # "next to the path" = within 5 m (kerb, crossing start)
HIGH_RANGE_M = 20.0
MEDIUM_RANGE_M = 40.0
LOW_RANGE_M = 40.0

ALERT_LEVELS = ("none", "low", "medium", "high")
ALERT_POLICY = f"""\
- high: a pedestrian or cyclist IN the car's path (within {PATH_HALF_WIDTH_M:.0f} m of the centre line) and
  less than {HIGH_RANGE_M:.0f} m ahead.
- medium: a pedestrian or cyclist in the path less than {MEDIUM_RANGE_M:.0f} m ahead, OR next to the path
  (within {NEAR_PATH_HALF_WIDTH_M:.0f} m of the centre line) less than {HIGH_RANGE_M:.0f} m ahead.
- low: a pedestrian or cyclist visible ahead, less than {LOW_RANGE_M:.0f} m away, but not near the path.
- none: no pedestrian or cyclist within {LOW_RANGE_M:.0f} m ahead.
Distances are measured forward from the car's rear axle. Vehicles do not raise alerts on their own.
"""

# ---- Perception ----------------------------------------------------------
YOLO_MODEL = os.getenv("YOLO_MODEL", "yolov8s.pt")
YOLO_IMGSZ = 1280               # the camera is 1550x2048; 1280 keeps distant pedestrians visible
CONF_THRESHOLD = 0.35
PERSON_HEIGHT_M = 1.70          # used by the camera-only distance estimate
MIN_LIDAR_POINTS = 5            # LiDAR points inside a box needed to trust its measured distance
GROUND_CLEARANCE_M = 0.3        # LiDAR points lower than this are road surface
CLUSTER_GAP_M = 1.0             # LiDAR points in a box more than 1 m apart in depth = different objects
GATE_FRACTION = 0.5             # accept a LiDAR cluster only within 50% of the camera's distance guess...
GATE_MIN_M = 3.0                # ...or 3 m, whichever is larger (chosen on the dev set)

# ---- Agent ---------------------------------------------------------------
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
MAX_AGENT_STEPS = 8
