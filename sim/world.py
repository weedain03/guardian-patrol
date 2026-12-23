"""MuJoCo로 만든 순찰 공간: 차동 구동 로봇, 천장 카메라, 넘어지는 관절 인형."""
from __future__ import annotations

import math
import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")  # 모니터가 없어도 카메라 화면을 그릴 수 있다

import cv2
import mujoco
import numpy as np

from guardian_patrol.controller import Pose
from guardian_patrol.localization import DICTIONARY, IMAGE_SIZE

# 실제 로봇(Pinky)의 바퀴 치수
WHEEL_RADIUS = 0.028
WHEEL_BASE = 0.0811
RIGHT_MOTOR_RATIO = 0.95  # 오른쪽 모터가 약해 로봇이 한쪽으로 쏠린다

MARKER_LENGTH = 0.10
MARKER_CELLS = 7
MARKER_HEIGHT = 0.095     # 바닥에서 마커까지의 높이(m)
TIMESTEP = 0.004

# 키 30 cm 관절 인형의 COCO 17점 (앞, 왼쪽, 위). 단위 m
JOINTS = np.array([
    [0.018, 0.000, 0.272], [0.014, 0.008, 0.280], [0.014, -0.008, 0.280],   # 코, 눈
    [0.000, 0.016, 0.276], [0.000, -0.016, 0.276],                          # 귀
    [0.000, 0.036, 0.235], [0.000, -0.036, 0.235],                          # 어깨
    [0.000, 0.056, 0.188], [0.000, -0.056, 0.188],                          # 팔꿈치
    [0.010, 0.068, 0.142], [0.010, -0.068, 0.142],                          # 손목
    [0.000, 0.020, 0.145], [0.000, -0.020, 0.145],                          # 엉덩이
    [0.003, 0.023, 0.078], [0.003, -0.023, 0.078],                          # 무릎
    [0.000, 0.026, 0.014], [0.000, -0.026, 0.014],                          # 발목
])
LIMBS = [(5, 7, .008), (7, 9, .007), (6, 8, .008), (8, 10, .007), (11, 13, .011), (13, 15, .009),
         (12, 14, .011), (14, 16, .009), (5, 6, .012), (11, 12, .014)]


def marker_image(marker_id: int) -> np.ndarray:
    """흰 테두리를 두른 마커 그림."""
    size = MARKER_CELLS * 32
    if hasattr(cv2.aruco, "generateImageMarker"):
        marker = cv2.aruco.generateImageMarker(DICTIONARY, marker_id, size)
    else:
        marker = cv2.aruco.drawMarker(DICTIONARY, marker_id, size)
    marker = cv2.copyMakeBorder(marker, 32, 32, 32, 32, cv2.BORDER_CONSTANT, value=255)
    return cv2.rotate(marker, cv2.ROTATE_90_CLOCKWISE)  # 그림의 위쪽이 로봇 앞을 향하게 한다


def _doll_geoms() -> str:
    wood = 'rgba=".82 .68 .47 1"'
    parts = "".join(
        f'<geom type="capsule" fromto="{" ".join(map(str, JOINTS[a]))} {" ".join(map(str, JOINTS[b]))}" size="{r}" {wood}/>'
        for a, b, r in LIMBS
    )
    parts += f'<geom type="capsule" fromto="0 0 .155 0 0 .225" size=".026" {wood}/>'
    parts += f'<geom type="ellipsoid" pos="0 0 .275" size=".017 .016 .023" {wood}/>'
    for y in (0.026, -0.026):
        parts += f'<geom type="box" pos=".008 {y} .005" size=".024 .012 .005" {wood}/>'
    return parts


def build_xml(waypoints, doll_pose: Pose) -> str:
    spots = "".join(
        f'<geom type="cylinder" pos="{x} {y} .001" size=".022 .001" contype="0" conaffinity="0" rgba=".25 .45 .85 1"/>'
        for x, y in waypoints
    )
    plate = MARKER_LENGTH / 2 * (MARKER_CELLS * 32 + 64) / (MARKER_CELLS * 32)
    doll_x, doll_y, doll_yaw = doll_pose
    return f"""
<mujoco model="guardian_patrol">
  <compiler angle="radian"/>
  <option timestep="{TIMESTEP}" integrator="implicitfast"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight ambient=".45 .45 .45" diffuse=".3 .3 .3" specular="0 0 0"/>
    <map znear=".01"/>
    <quality offsamples="8"/>
  </visual>
  <statistic center=".9 .5 0" extent="2"/>
  <asset>
    <texture type="skybox" builtin="flat" rgb1=".90 .92 .93" rgb2=".90 .92 .93" width="32" height="32"/>
    <texture name="marker" type="cube" filefront="marker.png"/>
    <material name="marker" texture="marker" specular="0" shininess="0"/>
  </asset>
  <default>
    <default class="wheel">
      <geom type="cylinder" size="{WHEEL_RADIUS} .006" euler="1.5708 0 0" mass=".04" friction="1.2" rgba=".12 .12 .12 1"/>
    </default>
    <default class="caster">
      <geom type="sphere" size=".008" mass=".01" friction=".02" priority="1" rgba=".5 .5 .5 1"/>
    </default>
  </default>
  <worldbody>
    <light pos=".8 .5 3" dir="0 0 -1" directional="true" diffuse=".4 .4 .4" specular="0 0 0"/>
    <geom type="plane" pos=".9 .5 0" size="3 3 .1" rgba=".72 .75 .76 1"/>
    {spots}
    <camera name="ceiling" pos=".95 -.30 2.1" xyaxes="1 0 0 0 .934 .357" fovy="42"/>
    <camera name="overview" pos="1.05 -1.0 1.15" xyaxes="1 0 0 0 .62 .785" fovy="50"/>
    <body name="robot" pos="0 0 0">
      <freejoint name="robot"/>
      <geom type="box" pos="0 0 .050" size=".055 .033 .030" mass=".5" rgba=".55 .40 .75 1"/>
      <geom type="box" pos="0 0 {MARKER_HEIGHT - .002}" size="{plate} {plate} .002" mass=".02"
            material="marker" contype="0" conaffinity="0"/>
      <geom class="caster" pos=".045 0 .0082"/>
      <geom class="caster" pos="-.045 0 .0082"/>
      <camera name="robot" pos=".058 0 .075" xyaxes="0 -1 0 0 0 1" fovy="44"/>
      <body pos="0 {WHEEL_BASE / 2} {WHEEL_RADIUS}">
        <joint name="left" axis="0 1 0" damping="1e-4"/><geom class="wheel"/>
      </body>
      <body pos="0 {-WHEEL_BASE / 2} {WHEEL_RADIUS}">
        <joint name="right" axis="0 1 0" damping="1e-4"/><geom class="wheel"/>
      </body>
    </body>
    <body name="doll" pos="{doll_x} {doll_y} 0" euler="0 0 {doll_yaw}">
      <freejoint name="doll"/>
      {_doll_geoms()}
    </body>
  </worldbody>
  <actuator>
    <velocity joint="left" kv=".06" forcerange="-.04 .04"/>
    <velocity joint="right" kv=".06" forcerange="-.04 .04"/>
  </actuator>
</mujoco>"""


class World:
    def __init__(self, waypoints, marker_id: int, robot_pose: Pose, doll_pose: Pose, noise: float = 4.0, seed: int = 0):
        ok, png = cv2.imencode(".png", cv2.cvtColor(marker_image(marker_id), cv2.COLOR_GRAY2BGR))
        self.model = mujoco.MjModel.from_xml_string(build_xml(waypoints, doll_pose), {"marker.png": png.tobytes()})
        self.data = mujoco.MjData(self.model)
        self._renderer = mujoco.Renderer(self.model, IMAGE_SIZE[1], IMAGE_SIZE[0])
        self._noise = noise
        self._random = np.random.default_rng(seed)
        self._robot = self.model.body("robot").id
        self._doll = self.model.body("doll").id
        self._push = np.zeros(6)
        self.place_robot(robot_pose)
        self._doll_start = self.data.joint("doll").qpos.copy()
        for _ in range(50):  # 바닥에 내려앉기
            mujoco.mj_step(self.model, self.data)

    # ---------- 로봇 ----------

    def place_robot(self, pose: Pose) -> None:
        x, y, yaw = pose
        joint = self.data.joint("robot")
        joint.qpos[:] = [x, y, 0.0, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        joint.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def robot_pose(self) -> Pose:
        x, y, _ = self.data.xpos[self._robot]
        forward = self.data.xmat[self._robot].reshape(3, 3)[:, 0]
        return float(x), float(y), math.atan2(forward[1], forward[0])

    def step(self, linear: float, angular: float, dt: float) -> None:
        """/cmd_vel처럼 (선속도, 각속도)를 받아 바퀴를 굴린다."""
        turn = angular * WHEEL_BASE / 2
        self.data.ctrl[0] = (linear - turn) / WHEEL_RADIUS
        self.data.ctrl[1] = (linear + turn) / WHEEL_RADIUS * RIGHT_MOTOR_RATIO
        self.data.xfrc_applied[self._doll] = self._push  # MuJoCo 창이 매번 지우므로 여기서 다시 넣는다
        for _ in range(round(dt / TIMESTEP)):
            mujoco.mj_step(self.model, self.data)

    # ---------- 인형 ----------

    def push_doll(self, direction: float, force: float = 0.0) -> None:
        """direction(rad) 쪽으로 가슴을 민다. force가 0이면 힘을 거둔다."""
        push = np.array([math.cos(direction), math.sin(direction), 0]) * force
        arm = np.array([0, 0, 0.12])
        self._push = np.concatenate([push, np.cross(arm, push)])

    def stand_doll(self) -> None:
        self.data.joint("doll").qpos[:] = self._doll_start
        self.data.joint("doll").qvel[:] = 0

    def doll_is_down(self) -> bool:
        return bool(self.data.xmat[self._doll].reshape(3, 3)[2, 2] < 0.5)

    # ---------- 카메라 ----------

    def render(self, camera: str, noisy: bool = False) -> np.ndarray:
        """BGR 640x480 화면."""
        self._renderer.update_scene(self.data, camera)
        image = cv2.cvtColor(self._renderer.render(), cv2.COLOR_RGB2BGR)
        if noisy:
            image = np.clip(image + self._random.normal(0, self._noise, image.shape), 0, 255).astype(np.uint8)
        return image

    def project(self, camera: str, points) -> tuple[np.ndarray, np.ndarray]:
        """실제 좌표를 카메라 화면의 픽셀로 바꾼다. (픽셀, 카메라까지의 깊이)"""
        view = self.data.camera(camera)
        local = (np.asarray(points, float) - view.xpos) @ view.xmat.reshape(3, 3)
        depth = -local[:, 2]
        focal = IMAGE_SIZE[1] / 2 / math.tan(math.radians(self.model.camera(camera).fovy[0]) / 2)
        safe = np.where(depth > 1e-3, depth, np.nan)
        pixels = np.stack([local[:, 0], -local[:, 1]], axis=1) / safe[:, None] * focal
        return pixels + np.array(IMAGE_SIZE) / 2, depth

    def calibration_points(self, world_points) -> np.ndarray:
        """기준점 4개가 천장 카메라 화면의 어디에 보이는지. 실제로는 화면에서 직접 찍는 값이다."""
        return self.project("ceiling", [(x, y, MARKER_HEIGHT) for x, y in world_points])[0]

    def see_person(self, pixel_noise: float = 1.5) -> np.ndarray | None:
        """로봇 카메라에 보이는 인형의 관절. YOLO Pose 결과와 같은 (17, 3) 배열이다."""
        body = self.data.body("doll")
        pixels, depth = self.project("robot", JOINTS @ body.xmat.reshape(3, 3).T + body.xpos)
        inside = (depth > 0.05) & (pixels >= 0).all(axis=1) & (pixels < IMAGE_SIZE).all(axis=1)
        if not inside.any():
            return None
        pixels = np.nan_to_num(pixels) + self._random.normal(0, pixel_noise, pixels.shape)
        return np.column_stack([pixels, np.where(inside, 0.9, 0.0)])

    def close(self) -> None:
        self._renderer.close()
