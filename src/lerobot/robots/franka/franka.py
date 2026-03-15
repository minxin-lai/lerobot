import logging
import time
from functools import cached_property
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from lerobot.cameras.realsense import RealSenseCamera

from ..robot import Robot
from .config_franka import FrankaConfig

try:
    import franky
    from franky import CartesianVelocityMotion, Duration, JointMotion, Twist
except ImportError:
    franky = None
    CartesianVelocityMotion = Duration = JointMotion = Twist = None

try:
    from .gripper import GripperWorker
except ImportError:
    GripperWorker = None


logger = logging.getLogger(__name__)

_HAND_JOINT_RZ_RAD = -np.pi / 4
_PANDA_EE_Z_OFFSET_M = 0.1468

HOME_JOINT_ANGLES = np.array([17.5, -3.9, -3.4, -141.2, -1.0, 138.4, 60.6], dtype=float)


def _build_flange_to_tcp() -> np.ndarray:
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("z", _HAND_JOINT_RZ_RAD).as_matrix()
    offset = np.eye(4)
    offset[2, 3] = _PANDA_EE_Z_OFFSET_M
    return transform @ offset


def _affine_to_np(affine: Any) -> np.ndarray:
    return np.asarray(affine.matrix)


class Franka(Robot):
    config_class = FrankaConfig
    name = "franka"

    def __init__(self, config: FrankaConfig):
        super().__init__(config)
        self.config = config
        self.robot_type = self.config.type
        self.robot: Any | None = None
        self.gripper_worker: GripperWorker | None = None
        self.logs: dict[str, float] = {}
        self._tcp_transform = _build_flange_to_tcp()
        self._camera_configs = {
            "fixed_camera": self.config.fixed_camera_config,
            "wrist_camera": self.config.wrist_camera_config,
        }
        self.cameras = {
            name: cfg for name, cfg in self._camera_configs.items() if cfg is not None
        }
        self._camera_devices: dict[str, RealSenseCamera] = {}
        self.deadzone_pos = 5e-4
        self.deadzone_rot = np.radians(0.2)

    @property
    def is_connected(self) -> bool:
        return self.robot is not None

    @property
    def is_calibrated(self) -> bool:
        return True

    @cached_property
    def observation_features(self) -> dict[str, type | tuple[int | None, int | None, int]]:
        state_features: dict[str, type | tuple[int | None, int | None, int]] = {
            "ee_x": float,
            "ee_y": float,
            "ee_z": float,
            "ee_roll": float,
            "ee_pitch": float,
            "ee_yaw": float,
            "gripper": float,
        }
        for i in range(7):
            state_features[f"ang_joint{i}"] = float
            state_features[f"effort_joint{i}"] = float
        for name, cfg in self.cameras.items():
            state_features[name] = (cfg.height, cfg.width, 3)
        return state_features

    @cached_property
    def action_features(self) -> dict[str, type]:
        return {
            "ee_x": float,
            "ee_y": float,
            "ee_z": float,
            "ee_roll": float,
            "ee_pitch": float,
            "ee_yaw": float,
            "gripper": float,
        }

    def calibrate(self) -> None:
        return None

    def configure(self) -> None:
        return None

    def connect(self, calibrate: bool = False) -> None:
        del calibrate
        if franky is None:
            raise ImportError("franky library is required but not installed.")
        if GripperWorker is None:
            raise ImportError("ROS2 Python dependencies are required for the Franka gripper bridge.")
        if self.is_connected:
            return

        self.robot = franky.Robot(self.config.robot_ip)
        self.robot.recover_from_errors()
        self.robot.relative_dynamics_factor = 0.05
        self.gripper_worker = GripperWorker()
        self.gripper_worker.set_target_width(0.1)

        for name, cfg in self.cameras.items():
            camera = RealSenseCamera(cfg)
            camera.connect()
            self._camera_devices[name] = camera

        logger.info("Connected Franka at %s", self.config.robot_ip)

    def disconnect(self) -> None:
        for camera in self._camera_devices.values():
            if camera.is_connected:
                camera.disconnect()
        self._camera_devices.clear()

        if self.gripper_worker is not None:
            self.gripper_worker.close()
            self.gripper_worker = None

        self.robot = None

    def _get_tcp_pose(self) -> np.ndarray:
        if self.robot is None:
            raise ConnectionError("Franka robot is not connected.")
        base_to_flange = _affine_to_np(self.robot.current_cartesian_state.pose.end_effector_pose)
        return base_to_flange @ self._tcp_transform

    def get_observation(self) -> dict[str, Any]:
        if not self.is_connected:
            raise ConnectionError("Franka robot is not connected.")

        obs: dict[str, Any] = {}
        state = self.robot.state
        for i in range(7):
            obs[f"ang_joint{i}"] = float(state.q[i])
            obs[f"effort_joint{i}"] = float(state.tau_J[i])

        tcp_pose = self._get_tcp_pose()
        position = tcp_pose[:3, 3]
        euler = Rotation.from_matrix(tcp_pose[:3, :3]).as_euler("xyz", degrees=False)
        obs["ee_x"] = float(position[0])
        obs["ee_y"] = float(position[1])
        obs["ee_z"] = float(position[2])
        obs["ee_roll"] = float(euler[0])
        obs["ee_pitch"] = float(euler[1])
        obs["ee_yaw"] = float(euler[2])
        obs["gripper"] = float(self.gripper_worker.get_width()) if self.gripper_worker is not None else 0.0

        for name, camera in self._camera_devices.items():
            try:
                obs[name] = camera.async_read()
            except Exception as exc:
                logger.warning("Failed to read %s frame: %s", name, exc)
                obs[name] = None

        return obs

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        if not self.is_connected:
            raise ConnectionError("Franka robot is not connected.")

        reset = bool(action.get("reset", False))
        target_gripper = 0.1 if float(action.get("gripper", 0.0)) >= 1.0 else 0.02

        if reset:
            joint_motion = JointMotion(
                target=np.deg2rad(HOME_JOINT_ANGLES).tolist(),
                return_when_finished=True,
            )
            try:
                self.robot.move(joint_motion)
            except Exception:
                self.robot.recover_from_errors()
                raise

            if self.gripper_worker is not None:
                self.gripper_worker.set_target_width(target_gripper)

            reset_pose = self._get_tcp_pose()
            reset_rpy = Rotation.from_matrix(reset_pose[:3, :3]).as_euler("xyz", degrees=False)
            return {
                "ee_x": float(reset_pose[0, 3]),
                "ee_y": float(reset_pose[1, 3]),
                "ee_z": float(reset_pose[2, 3]),
                "ee_roll": float(reset_rpy[0]),
                "ee_pitch": float(reset_rpy[1]),
                "ee_yaw": float(reset_rpy[2]),
                "gripper": target_gripper,
            }

        lin_vel = np.array(
            [
                float(action.get("delta_y", 0.0)),
                -float(action.get("delta_x", 0.0)),
                float(action.get("delta_z", 0.0)),
            ],
            dtype=float,
        )
        ang_vel = np.array(
            [
                float(action.get("delta_roll", 0.0)),
                float(action.get("delta_pitch", 0.0)),
                -float(action.get("delta_yaw", 0.0)),
            ],
            dtype=float,
        )

        if not self.config.allow_rot_x:
            ang_vel[0] = 0.0
        if not self.config.allow_rot_y:
            ang_vel[1] = 0.0
        if not self.config.allow_rot_z:
            ang_vel[2] = 0.0

        max_lin_vel = float(getattr(self.config, "max_lin_vel", 0.05))
        max_ang_vel = float(getattr(self.config, "max_ang_vel", 0.5))

        lin_norm = np.linalg.norm(lin_vel)
        if lin_norm > max_lin_vel > 0:
            lin_vel = lin_vel / lin_norm * max_lin_vel

        ang_norm = np.linalg.norm(ang_vel)
        if ang_norm > max_ang_vel > 0:
            ang_vel = ang_vel / ang_norm * max_ang_vel

        current_pose = self._get_tcp_pose()
        current_position = current_pose[:3, 3]
        current_rotation = Rotation.from_matrix(current_pose[:3, :3])

        if np.linalg.norm(lin_vel) < self.deadzone_pos and np.linalg.norm(ang_vel) < self.deadzone_rot:
            if self.gripper_worker is not None:
                self.gripper_worker.set_target_width(target_gripper)
            current_rpy = current_rotation.as_euler("xyz", degrees=False)
            return {
                "ee_x": float(current_position[0]),
                "ee_y": float(current_position[1]),
                "ee_z": float(current_position[2]),
                "ee_roll": float(current_rpy[0]),
                "ee_pitch": float(current_rpy[1]),
                "ee_yaw": float(current_rpy[2]),
                "gripper": target_gripper,
            }

        duration_ms = int(getattr(self.config, "cycle_ms", 34))
        self.robot.move(
            CartesianVelocityMotion(
                Twist(linear_velocity=lin_vel, angular_velocity=ang_vel),
                Duration(duration_ms),
            ),
            asynchronous=True,
        )

        if self.gripper_worker is not None:
            self.gripper_worker.set_target_width(target_gripper)

        dt = duration_ms / 1000.0
        predicted_position = current_position + lin_vel * dt
        predicted_rotation = Rotation.from_rotvec(ang_vel * dt) * current_rotation
        predicted_rpy = predicted_rotation.as_euler("xyz", degrees=False)
        return {
            "ee_x": float(predicted_position[0]),
            "ee_y": float(predicted_position[1]),
            "ee_z": float(predicted_position[2]),
            "ee_roll": float(predicted_rpy[0]),
            "ee_pitch": float(predicted_rpy[1]),
            "ee_yaw": float(predicted_rpy[2]),
            "gripper": target_gripper,
        }
