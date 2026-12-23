"""사람의 관절 좌표(COCO 17점)로 쓰러짐을 판단한다."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

SHOULDERS = (5, 6)
HIPS = (11, 12)
MODEL_PATH = Path(__file__).with_name("fall_model.json")


def torso_visible(keypoints: np.ndarray, min_confidence: float = 0.5) -> bool:
    """어깨와 엉덩이가 모두 보이는지 확인한다. 안 보이는 관절로 판단하면 오경보가 난다."""
    return bool((keypoints[list(SHOULDERS + HIPS), 2] >= min_confidence).all())


def torso_angle(points: np.ndarray) -> float:
    """화면에서 상체가 수평선과 이루는 각도(도). 서 있으면 90, 옆으로 누우면 0에 가깝다."""
    shoulder = points[list(SHOULDERS), :2].mean(axis=0)
    hip = points[list(HIPS), :2].mean(axis=0)
    dx, dy = np.abs(shoulder - hip)
    return math.degrees(math.atan2(dy, dx))


def normalize_pose(points: np.ndarray) -> np.ndarray:
    """엉덩이를 원점으로 옮기고 몸 크기로 나눈다.

    화면 속 위치나 카메라와의 거리가 아니라 자세만 보고 판단하게 만든다.
    """
    centered = points[:, :2] - points[list(HIPS), :2].mean(axis=0)
    scale = math.sqrt(float((centered**2).sum(axis=1).mean()))
    return centered / max(scale, 1e-6)


class AngleRule:
    """처음에 쓰던 방식. 상체 각도가 45도보다 작으면 쓰러짐이다."""

    def __init__(self, threshold: float = 45.0):
        self.threshold = threshold

    def is_fallen(self, keypoints: np.ndarray) -> bool:
        return torso_visible(keypoints) and torso_angle(keypoints) < self.threshold


class PoseClassifier:
    """학습한 로지스틱 회귀 모델. 만드는 방법은 train/train_fall.py에 있다."""

    def __init__(self, path: str | Path = MODEL_PATH, threshold: float = 0.5):
        model = json.loads(Path(path).read_text(encoding="utf-8"))
        self._mean = np.array(model["mean"])
        self._std = np.array(model["std"])
        self._weights = np.array(model["weights"])
        self._bias = float(model["bias"])
        self.threshold = threshold

    def probability(self, points: np.ndarray) -> float:
        """쓰러진 자세일 확률."""
        features = (normalize_pose(points).ravel() - self._mean) / self._std
        logit = float(features @ self._weights) + self._bias
        return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit))))

    def is_fallen(self, keypoints: np.ndarray) -> bool:
        return torso_visible(keypoints) and self.probability(keypoints) >= self.threshold


class FallMonitor:
    """한두 프레임의 오판으로 상태가 바뀌지 않게 한다.

    쓰러짐이 confirm초 이어지면 알리고, 정상이 hold초 이어지면 해제한다.
    """

    def __init__(self, confirm: float = 0.3, hold: float = 0.5):
        self.confirm = confirm
        self.hold = hold
        self.active = False
        self._since: float | None = None  # 현재 상태와 다른 판단이 시작된 시각

    def update(self, fallen: bool, now: float) -> str | None:
        """상태가 바뀐 순간에만 'fall' 또는 'clear'를 돌려준다."""
        if fallen == self.active:
            self._since = None
            return None
        if self._since is None:
            self._since = now
        if now - self._since < (self.hold if self.active else self.confirm):
            return None
        self.active = fallen
        self._since = None
        return "fall" if fallen else "clear"
