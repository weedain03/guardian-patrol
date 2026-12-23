import csv
import math
from pathlib import Path

import numpy as np
import pytest

from guardian_patrol.config import load_config, make_localizer, make_patrol
from guardian_patrol.controller import Gains, LineController, point_ahead
from guardian_patrol.fall import AngleRule, FallMonitor, PoseClassifier, torso_angle
from guardian_patrol.localization import ArucoLocalizer
from guardian_patrol.patrol import STOP, Patrol, State
from sim.run import CONFIG, DOLL_POSE, simulate
from sim.world import World

DATA = Path(__file__).resolve().parents[1] / "data" / "poses.csv"
STANDING_POSE = "person_800.jpg"
FALLEN_POSE = "person_52.jpg"  # 발이 카메라 쪽이라 상체가 세로로 보인다


@pytest.fixture(scope="module")
def config():
    return load_config(CONFIG)


def load_pose(name: str) -> np.ndarray:
    with open(DATA, encoding="utf-8") as file:
        row = next(row for row in csv.DictReader(file) if row["image_name"] == name)
    return np.array([[float(row[f"x{i}"]) * 640, float(row[f"y{i}"]) * 480, 0.9] for i in range(17)])


def make_world(config, marker_id=None):
    camera = config["camera"]
    world = World(config["patrol"]["waypoints"], marker_id or camera["robot_marker_id"], (0.8, 0.5, 0.0), DOLL_POSE)
    points = camera["world_points"]
    return world, ArucoLocalizer(world.calibration_points(points), points, camera["robot_marker_id"])


# ---------- 제어 ----------

def test_turns_in_place_when_goal_is_behind():
    controller = LineController()
    for _ in range(20):
        linear, angular = controller.step((0, 0, math.pi), (0, 0), (1, 0), 0.05)
    assert linear == 0 and abs(angular) > 0.5


def test_aligns_before_moving_and_keeps_moving_on_small_errors():
    controller = LineController()
    assert controller.step((0, 0, 0.2), (0, 0), (1, 0), 0.05)[0] == 0   # 아직 정렬 전
    assert controller.step((0, 0, 0.0), (0, 0), (1, 0), 0.05)[0] > 0    # 정렬 끝
    assert controller.step((0, 0, 0.2), (0, 0), (1, 0), 0.05)[0] > 0    # 작은 오차는 가면서 고친다


def test_integral_removes_constant_drift():
    """좌우 모터 차이로 계속 쏠리는 로봇이 직선에서 벗어난 채 남지 않아야 한다."""
    def final_offset(ki):
        controller, x, y, yaw = LineController(Gains(ki_ang=ki)), 0.0, 0.0, 0.0
        for _ in range(400):
            linear, angular = controller.step((x, y, yaw), (0, 0), (100, 0), 0.05)
            yaw += (angular + 0.6 * linear) * 0.05
            x, y = x + linear * math.cos(yaw) * 0.05, y + linear * math.sin(yaw) * 0.05
        return abs(y)
    assert final_offset(1.5) < 0.01 < 0.02 < final_offset(0.0)


def test_point_ahead_stays_on_the_line():
    assert point_ahead((0.5, 0.1), (0, 0), (2, 0), 0.25) == pytest.approx((0.75, 0))
    assert point_ahead((1.9, 0.1), (0, 0), (2, 0), 0.25) == pytest.approx((2, 0))
    assert point_ahead((0, 0), (1, 1), (1, 1), 0.25) == (1, 1)


def test_speed_and_acceleration_are_limited():
    gains, controller, previous = Gains(), LineController(), 0.0
    for _ in range(100):
        linear, _ = controller.step((0, 0, 0), (0, 0), (5, 0), 0.05)
        assert linear - previous <= gains.lin_acc * 0.05 + 1e-9
        previous = linear
    assert previous == pytest.approx(gains.max_lin)


def test_angle_error_wraps_around():
    controller = LineController()
    # 179도를 보고 있고 목표는 -179도 방향이면 왼쪽으로 조금만 돌면 된다.
    goal = (math.cos(math.radians(-170)), math.sin(math.radians(-170)))
    _, angular = controller.step((0, 0, math.radians(170)), (0, 0), goal, 0.05)
    assert angular > 0


# ---------- 순찰 ----------

def test_patrol_repeats_laps_and_returns_to_start():
    patrol = Patrol([(0, 0), (1, 0)], laps=2)
    assert patrol.route == [(0, 0), (1, 0), (0, 0), (1, 0), (0, 0)]
    for i, point in enumerate(patrol.route):
        patrol.update_pose((*point, 0.0), i * 0.05)
        command = patrol.step(i * 0.05)
    assert patrol.state is State.DONE and command == STOP


def test_stops_when_robot_is_lost():
    patrol = Patrol([(1, 0)])
    assert patrol.step(0.0) == STOP and patrol.state is State.LOST
    patrol.update_pose((0, 0, 0), 0.05)
    assert patrol.step(0.05)[0] > 0
    assert patrol.step(0.5) == STOP and patrol.state is State.LOST


def test_stops_on_fall_and_resumes_smoothly():
    patrol = Patrol([(5, 0)])
    for i in range(40):
        patrol.update_pose((0, 0, 0), i * 0.05)
        patrol.step(i * 0.05)
    patrol.set_fall(True)
    assert patrol.step(2.0) == STOP and patrol.state is State.FALL_STOP
    patrol.set_fall(False)
    patrol.update_pose((0, 0, 0), 2.05)
    linear, _ = patrol.step(2.05)
    assert 0 < linear <= 0.5 * 0.05 + 1e-9  # 이전 속도로 튀지 않고 0에서 다시 가속한다


def test_rejects_empty_route():
    with pytest.raises(ValueError):
        Patrol([])


# ---------- 위치 추정 ----------

def test_locates_robot_from_rendered_image(config):
    world, localizer = make_world(config)
    for pose in [(0.3, 0.05, 0.0), (1.6, 0.95, 2.0), (0.8, 0.5, -1.2), (1.6, 0.05, 3.1)]:
        world.place_robot(pose)
        found = localizer.locate(world.render("ceiling", noisy=True))
        assert found is not None
        assert math.dist(found[:2], pose[:2]) < 0.01
        assert abs((found[2] - pose[2] + math.pi) % (2 * math.pi) - math.pi) < math.radians(5)
    world.close()


def test_ignores_other_markers(config):
    world, localizer = make_world(config, marker_id=3)
    assert localizer.locate(world.render("ceiling")) is None
    world.close()


def test_rectify_applies_calibration_and_resizes(config):
    frame = np.zeros((960, 1280, 3), np.uint8)
    assert make_localizer(config).rectify(frame).shape == (480, 640, 3)


# ---------- 쓰러짐 감지 ----------

def test_model_finds_fall_that_rule_misses():
    fallen = load_pose(FALLEN_POSE)
    assert torso_angle(fallen) > 45
    assert not AngleRule().is_fallen(fallen)
    assert PoseClassifier().is_fallen(fallen)


def test_standing_person_is_not_fallen():
    standing = load_pose(STANDING_POSE)
    assert not AngleRule().is_fallen(standing)
    assert not PoseClassifier().is_fallen(standing)


def test_result_does_not_depend_on_position_or_size():
    model, pose = PoseClassifier(), load_pose(FALLEN_POSE)
    moved = pose.copy()
    moved[:, :2] = moved[:, :2] * 0.4 + (300, 50)
    assert model.probability(moved) == pytest.approx(model.probability(pose))


def test_hidden_torso_is_not_judged():
    pose = load_pose(FALLEN_POSE)
    pose[11, 2] = 0.1
    assert not PoseClassifier().is_fallen(pose)


def test_monitor_ignores_short_glitches():
    monitor = FallMonitor(confirm=0.3, hold=0.5)
    assert monitor.update(True, 0.0) is None
    assert monitor.update(False, 0.1) is None
    assert monitor.update(True, 1.0) is None
    assert monitor.update(True, 1.3) == "fall"
    assert monitor.update(True, 1.4) is None
    assert monitor.update(False, 2.0) is None
    assert monitor.update(True, 2.2) is None
    assert monitor.update(False, 3.0) is None
    assert monitor.update(False, 3.5) == "clear"


# ---------- 전체 ----------

def test_full_patrol_stops_for_fallen_doll():
    result = simulate("model")
    assert result.finished and result.fell
    assert result.stop_delay is not None and result.stop_delay < 1.5
    assert result.stop_distance < 0.05
    assert result.false_alarms == 0
    assert np.mean(result.line_errors) < 0.03


def test_rule_misses_the_same_fall():
    result = simulate("rule")
    assert result.fell and result.stop_delay is None


def test_config_builds_patrol(config):
    assert len(make_patrol(config).route) == 9
