"""MuJoCo 순찰 시뮬레이션.

  python -m sim.run                      결과만 출력
  python -m sim.run --show               MuJoCo 창으로 보기
  python -m sim.run --method rule        기존 각도 규칙으로 실행
  python -m sim.run --save out/demo.gif  GIF로 저장
"""
from __future__ import annotations

import argparse
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from guardian_patrol.config import load_config, make_patrol
from guardian_patrol.controller import Gains
from guardian_patrol.fall import AngleRule, FallMonitor, PoseClassifier
from guardian_patrol.localization import ArucoLocalizer
from guardian_patrol.patrol import State

from .world import World

CONFIG = Path(__file__).resolve().parents[1] / "config" / "patrol.yaml"
DT = 0.05
TIME_LIMIT = 200.0
ROBOT_START = (0.10, 0.10, 0.0)
DOLL_POSE = (1.95, 0.95, math.pi)  # 3번 지점 뒤에서 로봇을 마주 보고 선다
FALL_X, FALL_Y = 0.8, 0.8          # 위쪽 직선에서 x가 0.8 m를 넘으면 인형을 민다
PUSH_TIME, PUSH_FORCE = 0.4, 0.6   # 초, N
DOWN_TIME = 6.0                    # 쓰러져 있는 시간(초)


@dataclass
class Result:
    finished: bool = False
    seconds: float = 0.0
    fell: bool = False
    stop_delay: float | None = None  # 인형을 민 순간부터 정지 명령까지 걸린 시간
    stop_distance: float = 0.0       # 정지 명령 뒤에 움직인 거리(m)
    false_alarms: int = 0
    line_errors: list[float] = field(default_factory=list)      # 직선 경로에서 벗어난 거리(m)
    position_errors: list[float] = field(default_factory=list)  # 위치 추정 오차(m)
    lost_frames: int = 0


class DollScript:
    """정해진 때에 인형을 밀어 넘어뜨리고, 잠시 뒤 다시 세운다."""

    def __init__(self, world: World):
        self.world = world
        self.pushed_at: float | None = None
        self.recovered = False

    def update(self, now: float, x: float, y: float) -> None:
        if self.pushed_at is None:
            if x > FALL_X and y > FALL_Y:
                self.pushed_at = now
                self.world.push_doll(0.0, PUSH_FORCE)  # 로봇 반대쪽으로 넘어져 발이 카메라를 향한다
        elif now - self.pushed_at >= PUSH_TIME + DOWN_TIME and not self.recovered:
            self.recovered = True
            self.world.stand_doll()
        elif now - self.pushed_at >= PUSH_TIME:
            self.world.push_doll(0.0, 0.0)

    @property
    def falling(self) -> bool:
        return self.pushed_at is not None and not self.recovered


def distance_to_line(point, start, goal) -> float:
    dx, dy = goal[0] - start[0], goal[1] - start[1]
    return abs(dx * (point[1] - start[1]) - dy * (point[0] - start[0])) / math.hypot(dx, dy)


def simulate(method: str = "model", gains: Gains | None = None, seed: int = 0, on_step=None, setup=None) -> Result:
    """setup(patrol)으로 시작 전에 제어기를 바꿀 수 있다."""
    config = load_config(CONFIG)
    camera = config["camera"]
    patrol = make_patrol(config, gains)
    if setup:
        setup(patrol)
    world = World(config["patrol"]["waypoints"], camera["robot_marker_id"], ROBOT_START, DOLL_POSE, seed=seed)
    localizer = ArucoLocalizer(
        world.calibration_points(camera["world_points"]), camera["world_points"], camera["robot_marker_id"]
    )
    detector = PoseClassifier() if method == "model" else AngleRule()
    monitor, script, result = FallMonitor(), DollScript(world), Result()

    try:
        for step in range(int(TIME_LIMIT / DT)):
            now = step * DT
            truth = world.robot_pose()

            # 순찰 노드: 천장 카메라 화면에서 위치를 구한다.
            pose = localizer.locate(world.render("ceiling", noisy=True))
            if pose is None:
                result.lost_frames += 1
            else:
                patrol.update_pose(pose, now)
                result.position_errors.append(math.dist(pose[:2], truth[:2]))

            # 쓰러짐 감지 노드: 로봇 카메라에 보이는 관절로 판단한다.
            script.update(now, *truth[:2])
            person = world.see_person()
            fallen = person is not None and detector.is_fallen(person)
            event = monitor.update(fallen, now)
            if event:
                patrol.set_fall(event == "fall")
            if event == "fall":
                if not script.falling:
                    result.false_alarms += 1
                elif result.stop_delay is None:
                    result.stop_delay = now - script.pushed_at

            world.step(*patrol.step(now), DT)
            result.fell |= world.doll_is_down()
            if patrol.state is State.FALL_STOP:
                result.stop_distance += math.dist(world.robot_pose()[:2], truth[:2])
            elif patrol.state is State.PATROL and patrol.index > 0:
                result.line_errors.append(distance_to_line(world.robot_pose()[:2], patrol.leg_start, patrol.goal))

            if on_step and on_step(now, world, patrol, person, detector) is False:
                break
            if patrol.state is State.DONE:
                result.finished, result.seconds = True, now
                break
    finally:
        world.close()
    return result


def show_window(speed: float):
    """MuJoCo 창에 순찰 장면을 실시간으로 보여 준다."""
    from mujoco import viewer

    state = {}

    def on_step(now, world, patrol, person, detector) -> bool:
        if "window" not in state:
            window = state["window"] = viewer.launch_passive(world.model, world.data, show_left_ui=False, show_right_ui=False)
            window.cam.lookat[:] = (1.0, 0.45, 0.0)
            window.cam.distance, window.cam.azimuth, window.cam.elevation = 2.2, 90, -50
            state["start"] = time.monotonic()
        window = state["window"]
        if not window.is_running():
            return False
        window.sync()
        if patrol.state is not state.get("shown"):
            state["shown"] = patrol.state
            print(f"{now:5.1f}초  {patrol.state.value}")
        time.sleep(max(0.0, state["start"] + now / speed - time.monotonic()))
        return True

    def close() -> None:
        if "window" not in state:
            return
        state["window"].close()
        for thread in threading.enumerate():  # 창 스레드보다 먼저 끝나면 프로그램이 비정상 종료된다
            if thread is not threading.current_thread():
                thread.join(timeout=3)

    return on_step, close


def main() -> None:
    parser = argparse.ArgumentParser(description="로봇 순찰과 쓰러짐 감지 시뮬레이션")
    parser.add_argument("--method", choices=["model", "rule"], default="model", help="쓰러짐 판단 방식")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--show", action="store_true", help="MuJoCo 창으로 보기")
    output.add_argument("--save", type=Path, help="GIF로 저장할 경로")
    parser.add_argument("--speed", type=float, default=2.0, help="창에서 볼 때 배속")
    args = parser.parse_args()
    if args.speed <= 0:
        parser.error("--speed는 0보다 커야 합니다.")

    on_step, close = None, None
    if args.show:
        on_step, close = show_window(args.speed)
    elif args.save:
        from .recorder import Recorder

        on_step = Recorder(args.save)
        close = on_step.close
    result = simulate(args.method, on_step=on_step)
    if close:
        close()

    print(f"순찰 완료: {'예' if result.finished else '아니요'} ({result.seconds:.1f}초)")
    if result.stop_delay is None:
        print("쓰러짐: 놓침" if result.fell else "쓰러짐: 없었음")
    else:
        print(f"쓰러짐: 넘어지기 시작한 뒤 {result.stop_delay:.2f}초에 정지 명령, {result.stop_distance * 100:.1f} cm 더 가서 멈춤")
    print(f"오경보: {result.false_alarms}번")
    if result.line_errors:
        print(f"직선에서 벗어난 거리: 평균 {np.mean(result.line_errors) * 100:.1f} cm, 최대 {max(result.line_errors) * 100:.1f} cm")
    if result.position_errors:
        print(f"위치 추정 오차: 평균 {np.mean(result.position_errors) * 1000:.1f} mm, 마커를 놓친 프레임 {result.lost_frames}개")


if __name__ == "__main__":
    main()
