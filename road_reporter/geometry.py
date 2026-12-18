"""Geometry shared by the ground truth and the perception code."""
from __future__ import annotations

import math

import numpy as np

from . import config


def level_for(x: float, y: float) -> str:
    """Alert level for one pedestrian/cyclist at (x ahead, y left) metres. See config.ALERT_POLICY."""
    if x <= 0 or x > config.LOW_RANGE_M:
        return "none"
    ay = abs(y)
    if ay <= config.PATH_HALF_WIDTH_M and x <= config.HIGH_RANGE_M:
        return "high"
    if (ay <= config.PATH_HALF_WIDTH_M and x <= config.MEDIUM_RANGE_M) or \
            (ay <= config.NEAR_PATH_HALF_WIDTH_M and x <= config.HIGH_RANGE_M):
        return "medium"
    return "low"


def max_level(levels) -> str:
    order = {lvl: i for i, lvl in enumerate(config.ALERT_LEVELS)}
    return max(levels, key=order.__getitem__, default="none")


def to_camera(points_car: np.ndarray, cam) -> np.ndarray:
    """Car-frame points (N,3) -> camera frame (x right, y down, z forward)."""
    return (points_car - cam.t) @ cam.R


def project(points_car: np.ndarray, cam) -> tuple[np.ndarray, np.ndarray]:
    """Project car-frame points into the image. Returns (uv pixels, depth z in metres)."""
    p = to_camera(points_car, cam)
    z = p[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cam.fx * p[:, 0] / z + cam.cx
        v = cam.fy * p[:, 1] / z + cam.cy
    return np.stack([u, v], axis=1), z


def in_image(points_car: np.ndarray, cam, margin_px: float = 0) -> np.ndarray:
    uv, z = project(points_car, cam)
    return (z > 0.5) & (uv[:, 0] >= -margin_px) & (uv[:, 0] < cam.width + margin_px) & \
        (uv[:, 1] >= -margin_px) & (uv[:, 1] < cam.height + margin_px)


def pixel_to_car(u: float, v: float, depth: float, cam) -> np.ndarray:
    """Back-project a pixel at a given camera depth (m) into the car frame."""
    p_cam = np.array([(u - cam.cx) / cam.fx * depth, (v - cam.cy) / cam.fy * depth, depth])
    return cam.R @ p_cam + cam.t


def horizontal_fov_deg(cam) -> float:
    return math.degrees(2 * math.atan(cam.width / 2 / cam.fx))
