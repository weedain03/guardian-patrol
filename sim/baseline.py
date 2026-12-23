"""비교용: 2025년 로봇에 쓴 제어. 목표 지점만 보고 간다 (선속도 P, 각속도 PD)."""
from __future__ import annotations

import math
from dataclasses import dataclass

from guardian_patrol.controller import Point, Pose, _clamp, wrap_angle


@dataclass
class BaselineGains:
    kp_lin: float = 0.24
    max_lin: float = 0.35          # m/s
    min_lin: float = 0.06          # m/s, 정지 마찰을 이기는 최소 속도
    slowdown_radius: float = 0.55  # m, 이 안에서는 거리에 비례해 더 줄인다
    kp_ang: float = 0.90
    kd_ang: float = 0.30
    d_lpf_alpha: float = 0.20      # D항 저역 통과 필터. 작을수록 부드럽다
    max_ang: float = 1.20          # rad/s
    turn_in_place: float = 1.00    # rad, 오차가 이보다 크면 제자리에서 돈다
    ang_deadband: float = 0.04     # rad
    lin_acc: float = 0.5           # m/s^2
    ang_acc: float = 2.0           # rad/s^2


class BaselineController:
    def __init__(self, gains: BaselineGains | None = None):
        self.gains = gains or BaselineGains()
        self.reset()

    def reset(self) -> None:
        """정지한 뒤 다시 출발할 때 이전 속도와 미분값이 남지 않게 한다."""
        self._lin = 0.0
        self._ang = 0.0
        self._prev_error: float | None = None
        self._d_filtered = 0.0

    def step(self, pose: Pose, start: Point, goal: Point, dt: float) -> tuple[float, float]:
        """목표로 가는 (선속도, 각속도)를 계산한다. start는 쓰지 않는다."""
        g = self.gains
        dt = max(dt, 1e-3)
        x, y, yaw = pose
        dx, dy = goal[0] - x, goal[1] - y
        distance = math.hypot(dx, dy)

        error = wrap_angle(math.atan2(dy, dx) - yaw)
        if abs(error) < g.ang_deadband:
            error = 0.0

        lin = g.kp_lin * distance
        if distance < g.slowdown_radius:
            lin *= distance / g.slowdown_radius
        if abs(error) > g.turn_in_place:
            lin = 0.0
        elif distance >= 0.05:
            lin = max(lin, g.min_lin)

        # 카메라로 잰 방향에는 노이즈가 있어 미분값을 그대로 쓰면 로봇이 떨린다.
        derivative = 0.0 if self._prev_error is None else wrap_angle(error - self._prev_error) / dt
        self._d_filtered += g.d_lpf_alpha * (derivative - self._d_filtered)
        self._prev_error = error
        ang = g.kp_ang * error + g.kd_ang * self._d_filtered

        lin, ang = _clamp(lin, g.max_lin), _clamp(ang, g.max_ang)
        self._lin += _clamp(lin - self._lin, g.lin_acc * dt)
        self._ang += _clamp(ang - self._ang, g.ang_acc * dt)
        return self._lin, self._ang
