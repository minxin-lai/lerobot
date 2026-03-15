#!/usr/bin/env python3

import threading
import time

import rclpy
from franky import Gripper
from rclpy.node import Node
from std_msgs.msg import Float32


class FrankaGripperBridge(Node):
    def __init__(self):
        super().__init__("franka_gripper_bridge")
        self.declare_parameter("robot_ip", "172.16.1.2")
        robot_ip = self.get_parameter("robot_ip").value
        self.gripper = Gripper(robot_ip)
        self.width_pub = self.create_publisher(Float32, "/franka/gripper_width", 10)
        self.cmd_sub = self.create_subscription(Float32, "/franka/gripper_cmd", self.cmd_callback, 10)
        self.target_width = None
        self.lock = threading.Lock()
        self.timer = self.create_timer(1.0 / 30, self.loop)

    def cmd_callback(self, msg: Float32) -> None:
        with self.lock:
            self.target_width = float(msg.data)

    def loop(self) -> None:
        try:
            width = self.gripper.width
            msg = Float32()
            msg.data = float(width)
            self.width_pub.publish(msg)
        except Exception as exc:
            self.get_logger().warn(f"gripper read error: {exc}")
            return

        with self.lock:
            target = self.target_width

        if target is None:
            return

        try:
            if abs(width - target) > 0.02:
                self.gripper.move(target, speed=1)
                time.sleep(0.1)
        except Exception as exc:
            self.get_logger().warn(f"gripper command error: {exc}")


def main():
    rclpy.init()
    node = FrankaGripperBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
