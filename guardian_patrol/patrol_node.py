"""ROS 2 순찰 노드: 천장 카메라로 위치를 구해 /cmd_vel을 보낸다."""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import cv2
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

from .config import load_config, make_localizer, make_patrol

EVENT_FIELDS = ["time", "x", "y", "image"]


class PatrolNode(Node):
    def __init__(self):
        super().__init__("guardian_patrol")
        self.declare_parameter("config", "config/patrol.yaml")
        self.declare_parameter("camera", "0")  # 장치 번호 또는 영상 주소
        self.declare_parameter("event_log", "fall_events/events.csv")

        config = load_config(self.get_parameter("config").value)
        self.localizer = make_localizer(config)
        self.patrol = make_patrol(config)
        self.event_log = Path(self.get_parameter("event_log").value)
        self._state = None

        source = str(self.get_parameter("camera").value)
        self.capture = cv2.VideoCapture(int(source) if source.isdigit() else source)
        if not self.capture.isOpened():
            raise RuntimeError(f"카메라를 열 수 없습니다: {source}")

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.pose_pub = self.create_publisher(PoseStamped, "/robot_pose", 10)
        self.create_subscription(String, "/fall_status", self.on_fall_status, 10)
        self.create_timer(0.05, self.on_timer)

    def on_fall_status(self, message: String) -> None:
        try:
            status = json.loads(message.data)
            fallen = bool(status["fallen"])
        except (ValueError, KeyError, TypeError):
            self.get_logger().error(f"잘못된 /fall_status 메시지: {message.data!r}")
            return
        self.patrol.set_fall(fallen)
        if fallen:
            self.record_event(status)

    def record_event(self, status: dict) -> None:
        x, y = self.patrol.pose[:2] if self.patrol.pose else ("", "")
        self.event_log.parent.mkdir(parents=True, exist_ok=True)
        is_new = not self.event_log.exists()
        with open(self.event_log, "a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, EVENT_FIELDS)
            if is_new:
                writer.writeheader()
            writer.writerow({"time": status.get("time", ""), "x": x, "y": y, "image": status.get("image", "")})

    def on_timer(self) -> None:
        now = time.monotonic()
        ok, frame = self.capture.read()
        pose = self.localizer.locate(self.localizer.rectify(frame)) if ok else None
        if pose is not None:
            self.patrol.update_pose(pose, now)
            self.publish_pose(pose)

        linear, angular = self.patrol.step(now)
        command = Twist()
        command.linear.x, command.angular.z = linear, angular
        self.cmd_pub.publish(command)

        if self.patrol.state is not self._state:
            self._state = self.patrol.state
            self.get_logger().info(f"상태: {self._state.value}, 다음 목표: {self.patrol.goal}")

    def publish_pose(self, pose) -> None:
        message = PoseStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = "map"
        message.pose.position.x, message.pose.position.y = pose[0], pose[1]
        message.pose.orientation.z = math.sin(pose[2] / 2)
        message.pose.orientation.w = math.cos(pose[2] / 2)
        self.pose_pub.publish(message)

    def close(self) -> None:
        if rclpy.ok():
            self.cmd_pub.publish(Twist())
        self.capture.release()


def main() -> None:
    rclpy.init()
    node = PatrolNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
