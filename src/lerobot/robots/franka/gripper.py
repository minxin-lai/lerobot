import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32


class GripperWorker(Node):
    """ROS2 bridge for the Franka gripper topics."""

    def __init__(self):
        if not rclpy.ok():
            rclpy.init()
        super().__init__("franka_gripper_client")

        self._lock = threading.Lock()
        self._width = 0.0

        self.width_sub = self.create_subscription(
            Float32,
            "/franka/gripper_width",
            self._width_callback,
            10,
        )
        self.cmd_pub = self.create_publisher(Float32, "/franka/gripper_cmd", 10)

        self._ros_thread = threading.Thread(target=rclpy.spin, args=(self,), daemon=True)
        self._ros_thread.start()

    def _width_callback(self, msg: Float32) -> None:
        with self._lock:
            self._width = float(msg.data)

    def get_width(self) -> float:
        with self._lock:
            return self._width

    def set_target_width(self, width: float) -> None:
        msg = Float32()
        msg.data = float(width)
        self.cmd_pub.publish(msg)

    def close(self) -> None:
        if self.context.ok():
            self.destroy_node()
