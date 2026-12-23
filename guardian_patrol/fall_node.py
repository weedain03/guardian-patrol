"""ROS 2 쓰러짐 감지 노드: 로봇 카메라 영상에서 사람 자세를 보고 /fall_status를 보낸다."""
from __future__ import annotations

import datetime
import json
import time
from pathlib import Path

import cv2
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String
from ultralytics import YOLO

from .fall import AngleRule, FallMonitor, PoseClassifier


class FallNode(Node):
    def __init__(self):
        super().__init__("guardian_fall")
        self.declare_parameter("source", "0")  # 장치 번호, 영상 파일, MJPEG 주소
        self.declare_parameter("model", "yolo11n-pose.pt")
        self.declare_parameter("method", "model")  # model(학습 모델) 또는 rule(각도 규칙)
        self.declare_parameter("image_dir", "fall_events")

        self.model = YOLO(self.get_parameter("model").value)
        self.image_dir = Path(self.get_parameter("image_dir").value)
        method = self.get_parameter("method").value
        if method not in ("model", "rule"):
            raise ValueError(f"method는 model 또는 rule이어야 합니다: {method}")
        self.detector = PoseClassifier() if method == "model" else AngleRule()
        self.monitor = FallMonitor()

        source = str(self.get_parameter("source").value)
        self.capture = cv2.VideoCapture(int(source) if source.isdigit() else source)
        if not self.capture.isOpened():
            raise RuntimeError(f"영상을 열 수 없습니다: {source}")
        self.publisher = self.create_publisher(String, "/fall_status", 10)
        self.create_timer(0.05, self.on_timer)

    def on_timer(self) -> None:
        ok, frame = self.capture.read()
        if not ok:
            return
        keypoints = self.model(frame, verbose=False)[0].keypoints
        people = [] if keypoints is None or keypoints.conf is None else keypoints.data.cpu().numpy()
        fallen = any(self.detector.is_fallen(person) for person in people)

        event = self.monitor.update(fallen, time.monotonic())
        if event == "fall":
            self.publish(True, self.save_image(frame))
        elif event == "clear":
            self.publish(False)

    def save_image(self, frame) -> str:
        self.image_dir.mkdir(parents=True, exist_ok=True)
        path = self.image_dir / f"fall_{datetime.datetime.now():%Y%m%d_%H%M%S}.png"
        return str(path) if cv2.imwrite(str(path), frame) else ""

    def publish(self, fallen: bool, image: str = "") -> None:
        now = datetime.datetime.now().isoformat(timespec="seconds")
        self.publisher.publish(String(data=json.dumps({"fallen": fallen, "time": now, "image": image})))
        self.get_logger().info("쓰러짐 감지" if fallen else "쓰러짐 해제")


def main() -> None:
    rclpy.init()
    node = FallNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.capture.release()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
