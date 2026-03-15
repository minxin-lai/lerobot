from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig
from lerobot.cameras.realsense import RealSenseCameraConfig

from ..config import RobotConfig


@RobotConfig.register_subclass("franka")
@dataclass
class FrankaConfig(RobotConfig):
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    mode: str | None = None
    robot_ip: str = "172.16.1.2"
    wrist_camera_config: RealSenseCameraConfig | None = field(
        default_factory=lambda: RealSenseCameraConfig(
            serial_number_or_name="Intel RealSense D435I",
            fps=30,
            width=640,
            height=480,
            use_depth=False,
        )
    )
    fixed_camera_config: RealSenseCameraConfig | None = field(
        default_factory=lambda: RealSenseCameraConfig(
            serial_number_or_name="Intel RealSense D455",
            fps=30,
            width=640,
            height=360,
            use_depth=False,
        )
    )
    allow_rot_x: bool = False
    allow_rot_y: bool = False
    allow_rot_z: bool = True
