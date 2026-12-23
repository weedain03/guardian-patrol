"""천장 카메라 영상에서 ArUco 마커를 찾아 로봇의 위치와 방향을 구한다."""
from __future__ import annotations

import math

import cv2
import numpy as np

from .controller import Pose

IMAGE_SIZE = (640, 480)
DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50)


def _make_detector():
    # OpenCV 4.7에서 ArUco API가 바뀌어 두 버전을 모두 지원한다.
    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(DICTIONARY, cv2.aruco.DetectorParameters())
        return detector.detectMarkers
    parameters = cv2.aruco.DetectorParameters_create()
    return lambda gray: cv2.aruco.detectMarkers(gray, DICTIONARY, parameters=parameters)


class ArucoLocalizer:
    def __init__(self, image_points, world_points, marker_id: int, camera_matrix=None, dist_coeffs=None):
        """image_points는 왜곡을 보정하고 640x480으로 줄인 화면의 픽셀 좌표다."""
        self.homography, _ = cv2.findHomography(
            np.asarray(image_points, np.float32), np.asarray(world_points, np.float32)
        )
        if self.homography is None:
            raise ValueError("기준점 4개로 호모그래피를 구할 수 없습니다.")
        self.marker_id = marker_id
        self._camera = None if camera_matrix is None else np.asarray(camera_matrix, np.float64)
        self._dist = None if dist_coeffs is None else np.asarray(dist_coeffs, np.float64)
        self._maps = None
        self._maps_size = None
        self._detect = _make_detector()

    def rectify(self, frame: np.ndarray) -> np.ndarray:
        """렌즈 왜곡을 보정하고 기준 크기로 바꾼다."""
        size = (frame.shape[1], frame.shape[0])
        if self._camera is not None and self._dist is not None:
            if self._maps_size != size:
                matrix, _ = cv2.getOptimalNewCameraMatrix(self._camera, self._dist, size, 1, size)
                self._maps = cv2.initUndistortRectifyMap(
                    self._camera, self._dist, None, matrix, size, cv2.CV_16SC2
                )
                self._maps_size = size
            frame = cv2.remap(frame, *self._maps, cv2.INTER_LINEAR)
        return frame if size == IMAGE_SIZE else cv2.resize(frame, IMAGE_SIZE)

    def to_world(self, points) -> np.ndarray:
        points = np.asarray(points, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(points, self.homography).reshape(-1, 2)

    def locate(self, rectified: np.ndarray) -> Pose | None:
        """마커가 보이면 (x, y, yaw), 안 보이면 None."""
        gray = cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY) if rectified.ndim == 3 else rectified
        corners, ids, _ = self._detect(gray)
        if ids is None:
            return None
        for marker, found_id in zip(corners, ids.flatten()):
            if found_id == self.marker_id:
                # 모서리 순서: 왼쪽 위, 오른쪽 위, 오른쪽 아래, 왼쪽 아래. 위쪽 변이 로봇 앞이다.
                world = self.to_world(marker[0])
                x, y = world.mean(axis=0)
                front = world[:2].mean(axis=0) - world[2:].mean(axis=0)
                return float(x), float(y), math.atan2(front[1], front[0])
        return None
