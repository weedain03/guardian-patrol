"""순찰 순서와 정지 조건을 관리한다."""
from __future__ import annotations

import math
from enum import Enum

from .controller import Gains, LineController, Pose

STOP = (0.0, 0.0)


class State(Enum):
    PATROL = "순찰"
    FALL_STOP = "쓰러짐 감지, 정지"
    LOST = "위치 모름, 정지"
    DONE = "순찰 완료"


class Patrol:
    def __init__(
        self,
        waypoints: list[tuple[float, float]],
        laps: int = 1,
        goal_radius: float = 0.04,
        pose_timeout: float = 0.3,
        gains: Gains | None = None,
    ):
        if not waypoints or laps < 1:
            raise ValueError("웨이포인트와 바퀴 수는 1개 이상이어야 합니다.")
        # 마지막에는 출발점으로 돌아온다.
        self.route = [tuple(map(float, p)) for p in waypoints] * laps + [tuple(map(float, waypoints[0]))]
        self.goal_radius = goal_radius
        self.pose_timeout = pose_timeout
        self.controller = LineController(gains)
        self.index = 0
        self.leg_start: tuple[float, float] | None = None  # 지금 따라가는 직선의 시작점
        self.state = State.LOST
        self.pose: Pose | None = None
        self._pose_time = -math.inf
        self._last_step: float | None = None
        self._fall = False

    @property
    def goal(self) -> tuple[float, float] | None:
        return self.route[self.index] if self.index < len(self.route) else None

    def update_pose(self, pose: Pose, now: float) -> None:
        self.pose = pose
        self._pose_time = now

    def set_fall(self, detected: bool) -> None:
        self._fall = detected

    def step(self, now: float) -> tuple[float, float]:
        """이번 주기에 보낼 (선속도, 각속도)를 돌려준다."""
        dt = 0.05 if self._last_step is None else now - self._last_step
        self._last_step = now

        if self.goal is None:
            return self._stop(State.DONE)
        if self._fall:
            return self._stop(State.FALL_STOP)
        if self.pose is None or now - self._pose_time > self.pose_timeout:
            return self._stop(State.LOST)

        if math.dist(self.pose[:2], self.goal) <= self.goal_radius:
            self.leg_start = self.goal
            self.index += 1
            self.controller.reset()
            if self.goal is None:
                return self._stop(State.DONE)
        if self.leg_start is None:
            self.leg_start = self.pose[:2]
        self.state = State.PATROL
        return self.controller.step(self.pose, self.leg_start, self.goal, dt)

    def _stop(self, state: State) -> tuple[float, float]:
        self.state = state
        self.controller.reset()
        return STOP
