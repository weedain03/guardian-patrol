"""직선 경로 추종 제어: 제자리에서 방향을 맞춘 뒤, PID로 방향을 잡으며 직선을 따라간다."""
from __future__ import annotations

import math
from dataclasses import dataclass

Point = tuple[float, float]
Pose = tuple[float, float, float]  # x(m), y(m), yaw(rad)


@dataclass
class Gains:
    kp_lin: float = 0.50
    max_lin: float = 0.35          # m/s
    min_lin: float = 0.06          # m/s, 정지 마찰을 이기는 최소 속도
    slowdown_radius: float = 0.30  # m, 이 안에서는 거리에 비례해 더 줄인다
    kp_ang: float = 1.40
    ki_ang: float = 1.50
    kd_ang: float = 0.30
    max_i: float = 0.30            # rad/s, 적분항이 낼 수 있는 최대 각속도
    d_lpf_alpha: float = 0.20      # D항 저역 통과 필터. 작을수록 부드럽다
    max_ang: float = 1.20          # rad/s
    turn_start: float = 0.35       # rad, 오차가 이보다 크면 멈추고 제자리에서 돈다
    turn_done: float = 0.05        # rad, 오차가 이보다 작아지면 다시 나아간다
    lookahead: float = 0.25        # m, 직선 위에서 이만큼 앞을 보고 간다
    ang_deadband: float = 0.02     # rad
    lin_acc: float = 0.5           # m/s^2
    ang_acc: float = 2.0           # rad/s^2


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def point_ahead(position: Point, start: Point, goal: Point, lookahead: float) -> Point:
    """start와 goal을 잇는 직선에서, 로봇과 가장 가까운 곳보다 lookahead만큼 앞선 점."""
    dx, dy = goal[0] - start[0], goal[1] - start[1]
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return goal
    along = ((position[0] - start[0]) * dx + (position[1] - start[1]) * dy) / length
    ratio = min(1.0, max(0.0, along + lookahead) / length)
    return start[0] + dx * ratio, start[1] + dy * ratio


class LineController:
    def __init__(self, gains: Gains | None = None):
        self.gains = gains or Gains()
        self.reset()

    def reset(self) -> None:
        """정지한 뒤 다시 출발할 때 이전 속도와 미분값이 남지 않게 한다."""
        self._lin = 0.0
        self._ang = 0.0
        self._prev_error: float | None = None
        self._d_filtered = 0.0
        self._i_term = 0.0
        self._turning = True  # 출발할 때는 항상 방향부터 맞춘다

    def step(self, pose: Pose, start: Point, goal: Point, dt: float) -> tuple[float, float]:
        """start에서 goal까지 직선으로 가는 (선속도, 각속도)를 계산한다."""
        g = self.gains
        dt = max(dt, 1e-3)
        x, y, yaw = pose
        distance = math.dist((x, y), goal)
        target = point_ahead((x, y), start, goal, g.lookahead)

        error = wrap_angle(math.atan2(target[1] - y, target[0] - x) - yaw)
        # 시작과 끝 기준을 다르게 두어 경계에서 돌다 가다를 반복하지 않게 한다.
        self._turning = abs(error) > (g.turn_done if self._turning else g.turn_start)
        if abs(error) < g.ang_deadband:
            error = 0.0

        lin = g.kp_lin * distance
        if distance < g.slowdown_radius:
            lin *= distance / g.slowdown_radius
        if self._turning:
            lin = 0.0
        else:
            lin = max(lin, g.min_lin)

        # 카메라로 잰 방향에는 노이즈가 있어 미분값을 그대로 쓰면 로봇이 떨린다.
        derivative = 0.0 if self._prev_error is None else wrap_angle(error - self._prev_error) / dt
        self._d_filtered += g.d_lpf_alpha * (derivative - self._d_filtered)
        self._prev_error = error

        # 좌우 모터 출력이 달라 한쪽으로 쏠리는 것은 P와 D만으로는 남으므로 적분으로 없앤다.
        # 제자리 회전 중에는 오차가 커서 적분이 과하게 쌓이므로 나아갈 때만 더한다.
        if not self._turning:
            self._i_term = _clamp(self._i_term + g.ki_ang * error * dt, g.max_i)
        ang = g.kp_ang * error + self._i_term + g.kd_ang * self._d_filtered

        lin, ang = _clamp(lin, g.max_lin), _clamp(ang, g.max_ang)
        self._lin += _clamp(lin - self._lin, g.lin_acc * dt)
        self._ang += _clamp(ang - self._ang, g.ang_acc * dt)
        return self._lin, self._ang
