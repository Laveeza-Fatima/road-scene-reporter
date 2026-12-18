"""Fast tests: no downloads, no YOLO, no API."""
import numpy as np
import pytest

from road_reporter import config
from road_reporter.agent import LLMAgent, Reply, RuleAgent, ToolCall, parse_verdict
from road_reporter.av2 import Camera, quat_to_R
from road_reporter.evaluate import outcome, score
from road_reporter.fusion import EventLog, fused_people, policy_level, summarize, worst_level
from road_reporter.geometry import level_for, project
from road_reporter.perception import lidar_measure, path_clear
from road_reporter.tools import Toolbox


# ---- alert policy -------------------------------------------------------
@pytest.mark.parametrize("x,y,level", [
    (10, 0, "high"), (19.9, -1.9, "high"), (25, 1, "medium"), (15, 4, "medium"), (30, 4, "low"),
    (15, 8, "low"), (45, 0, "none"), (-5, 0, "none")])
def test_level_for(x, y, level):
    assert level_for(x, y) == level


def test_worst_level_needs_min_frames():
    levels = {0.0: "low", 0.5: "high", 1.0: "medium"}
    assert worst_level(levels, 1) == ("high", 0.5)
    assert worst_level(levels, 2) == ("medium", 0.5)
    assert worst_level({}, 1) == ("none", None)


# ---- geometry -----------------------------------------------------------
def front_camera():
    # Same rotation as the real Argoverse 2 front camera: camera z (forward) = car x, camera x (right) = -car y
    R = quat_to_R(0.5, -0.5, 0.5, -0.5)
    return Camera(R, np.array([1.6, 0.0, 1.4]), 1780.0, 1780.0, 775.0, 1024.0, 1550, 2048)


def test_projection_centre_and_sides():
    cam = front_camera()
    uv, z = project(np.array([[21.6, 0.0, 1.4], [21.6, 2.0, 1.4], [21.6, 0, 0.4]]), cam)
    assert z[0] == pytest.approx(20.0)
    assert uv[0] == pytest.approx([775, 1024])
    assert uv[1][0] < 775          # a point to the LEFT of the car is left in the image
    assert uv[2][1] > 1024         # a lower point is lower in the image


def test_lidar_measure_picks_the_person_not_the_wall():
    cam = front_camera()
    person = np.array([[12.0, 0.2 + dy, z] for dy in np.linspace(-0.2, 0.2, 5) for z in np.linspace(0.4, 1.7, 6)])
    wall = np.array([[30.0, dy, z] for dy in np.linspace(-1.5, 1.5, 15) for z in np.linspace(0.4, 3, 10)])
    pts = np.vstack([person, wall]).astype(np.float32)
    uv, depth = project(pts, cam)
    box = [uv[:30, 0].min() - 20, uv[:30, 1].min() - 20, uv[:30, 0].max() + 20, uv[:30, 1].max() + 20]
    m = lidar_measure(box, uv, depth, pts)
    assert m["x_m"] == pytest.approx(12.0, abs=0.05) and m["y_m"] == pytest.approx(0.2, abs=0.1)


def test_lidar_gating_rejects_a_car_in_front_of_a_far_person():
    """The dev-set bug: a small far-away person box also covers a car in front of them."""
    cam = front_camera()
    car = np.array([[10.0, dy, z] for dy in np.linspace(-0.3, 0.3, 6) for z in np.linspace(0.4, 1.4, 6)])
    person = np.array([[35.0, dy, z] for dy in np.linspace(-0.2, 0.2, 4) for z in np.linspace(0.4, 1.7, 4)])
    pts = np.vstack([car, person]).astype(np.float32)
    uv, depth = project(pts, cam)
    box = [uv[:, 0].min() - 20, uv[:, 1].min() - 20, uv[:, 0].max() + 20, uv[:, 1].max() + 20]
    assert lidar_measure(box, uv, depth, pts)["x_m"] == pytest.approx(10.0, abs=0.1)   # no gate: wrong
    m = lidar_measure(box, uv, depth, pts, camera_depth=33.0)                          # gated: right
    assert m["x_m"] == pytest.approx(35.0, abs=0.1)
    only_car = car.astype(np.float32)
    uv2, d2 = project(only_car, cam)
    assert lidar_measure(box, uv2, d2, only_car, camera_depth=33.0) is None            # nothing near 33 m


def test_path_clear_ignores_ground_and_sides():
    pts = np.array([[8, 0, 0.1]] * 10 + [[9, 5, 1.0]] * 10 + [[15, 0.5, 1.0]] * 10, dtype=np.float32)
    assert path_clear(pts) == 15.0
    assert path_clear(np.zeros((0, 3), np.float32)) is None


# ---- fusion and tools ---------------------------------------------------
def events(camera_people, lidar_people=None):
    """camera_people: {t: [(est_x, est_y)]}; lidar_people: {t: [(id, x, y)]}"""
    ev = []
    for t, people in camera_people.items():
        ev.append({"t": t, "source": "camera", "objects": {"person": len(people)},
                   "people": [{"id": i, "conf": 0.8, "box": [0, 0, 1, 1], "est_x_m": x, "est_y_m": y,
                               "level": level_for(x, y)} for i, (x, y) in enumerate(people)]})
        lp = (lidar_people or {}).get(t, [])
        ev.append({"t": t, "source": "lidar", "path_clear_m": None,
                   "people": [{"id": i, "x_m": x, "y_m": y, "n_points": 20, "level": level_for(x, y)} for i, x, y in lp]})
    return ev


def test_lidar_replaces_camera_estimate():
    # The camera thinks the person is 25 m ahead (medium); LiDAR measures 15 m (high).
    ev = events({0.0: [(25, 0.5)], 0.5: [(24, 0.5)]}, {0.0: [(0, 15.2, 0.4)], 0.5: [(0, 14.5, 0.4)]})
    assert policy_level(EventLog(ev, ("camera",)))[0] == "medium"
    assert policy_level(EventLog(ev, ("camera", "lidar")))[0] == "high"
    rows = fused_people(EventLog(ev, ("camera", "lidar")))
    assert {r["position_from"] for r in rows} == {"lidar"}


def test_vision_only_hides_lidar_everywhere():
    ev = events({0.0: [(15, 0)]}, {0.0: [(0, 15, 0)]})
    tb = Toolbox(EventLog(ev, ("camera",)))
    assert "get_path_clearance" not in [d["name"] for d in tb.declarations()]
    assert "lidar" not in tb.get_scene_summary()
    assert all(e["source"] == "camera" for e in tb.get_frame(0)["events"])
    assert "error" in tb.call("get_path_clearance", {})


def test_tools_never_reveal_the_policy_level():
    ev = events({0.0: [(15, 0)]}, {0.0: [(0, 15, 0)]})
    tb = Toolbox(EventLog(ev))
    blob = str(tb.get_scene_summary()) + str(tb.find_people(40)) + str(tb.get_frame(0))
    assert "'level'" not in blob


def test_find_people_filters():
    tb = Toolbox(EventLog(events({0.0: [(10, 0.5), (30, 6)], 0.5: [(50, 0)]})))
    assert tb.find_people(40)["count"] == 2
    assert tb.find_people(20, 2)["count"] == 1


def test_summary_counts():
    s = summarize(EventLog(events({0.0: [(10, 0.5), (30, 6)], 0.5: []})))
    assert s["frames_with_person"] == 1 and s["max_people_in_one_frame"] == 2
    assert s["closest_person_to_path"]["x_m"] == 10


# ---- agents -------------------------------------------------------------
@pytest.mark.parametrize("mods,level", [(("camera",), "medium"), (("camera", "lidar"), "high")])
def test_rule_agent(mods, level):
    ev = events({0.0: [(25, 0.5)]}, {0.0: [(0, 15.2, 0.4)]})
    res = RuleAgent().run("?", Toolbox(EventLog(ev, mods)))
    assert res.alert_level == level and len(res.alerts) == 1


class Scripted:
    def __init__(self, turns):
        self.turns, self.sent = list(turns), []

    def start(self, system, decls):
        self.system, self.decls = system, decls

    def send_user(self, text):
        self.sent.append(text)
        return self.turns.pop(0)

    def send_tool_results(self, results):
        self.sent.append(results)
        return self.turns.pop(0)


def test_llm_loop():
    ev = events({0.0: [(25, 0.5)]}, {0.0: [(0, 15.2, 0.4)]})
    b = Scripted([Reply("", [ToolCall("find_people", {"max_distance_m": 20, "max_lateral_m": 2})]),
                  Reply("", [ToolCall("send_alert", {"level": "high", "message": "Pedestrian 15 m ahead"})]),
                  Reply('Pedestrian 15.2 m ahead in path (LiDAR).\n{"alert_level": "high", "confidence": "high"}', [])])
    res = LLMAgent(b).run("?", Toolbox(EventLog(ev)))
    assert (res.alert_level, res.confidence) == ("high", "high")
    assert res.trace[0]["result"]["observations"][0]["position_from"] == "lidar"
    assert "MEASURED by LiDAR" in b.system and len(res.alerts) == 1


def test_llm_vision_prompt_mentions_estimates_only():
    b = Scripted([Reply('{"alert_level": "none", "confidence": "low"}', [])])
    LLMAgent(b).run("?", Toolbox(EventLog(events({0.0: []}), ("camera",))))
    assert "no LiDAR" in b.system and "MEASURED" not in b.system


def test_parse_verdict():
    assert parse_verdict('x {"alert_level": "high"} y\n{"alert_level": "low", "confidence": "medium"}') == ("low", "medium")
    assert parse_verdict("nothing") == (None, None)


# ---- evaluation ---------------------------------------------------------
def test_outcome_and_score():
    assert outcome("high", "medium") == "false_alarm" and outcome("low", "high") == "miss"
    rows = [{"truth": t, "predicted": p, "outcome": outcome(p, t)}
            for t, p in [("high", "high"), ("medium", "low"), ("none", "medium"), ("low", "low")]]
    s = score(rows)
    assert s["accuracy"] == 0.5 and s["alert_recall"] == 0.5 and s["alert_precision"] == 0.5
    assert s["confusion"]["medium"]["low"] == 1
    assert config.ALERT_LEVELS == ("none", "low", "medium", "high")
