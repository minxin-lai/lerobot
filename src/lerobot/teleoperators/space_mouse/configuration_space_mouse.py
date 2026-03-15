from dataclasses import dataclass

from ..config import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("space_mouse")
@dataclass
class SpaceMouseTeleopConfig(TeleoperatorConfig):
    use_gripper: bool = True
    scale_x: float = 0.2
    scale_y: float = 0.2
    scale_z: float = 0.2
    scale_roll: float = 0.5
    scale_pitch: float = 0.5
    scale_yaw: float = 0.5
