import sys
import threading
from typing import Any

from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..teleoperator import Teleoperator
from .configuration_space_mouse import SpaceMouseTeleopConfig

try:
    import pyspacemouse
except ImportError:
    pyspacemouse = None


class SpaceMouseReader(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.running = False
        self.state = None
        self.lock = threading.Lock()

    def run(self) -> None:
        self.running = True
        while self.running:
            state = pyspacemouse.read()
            with self.lock:
                self.state = state

    def get_state(self):
        with self.lock:
            return self.state

    def stop(self) -> None:
        self.running = False


class SpaceMouseTeleop(Teleoperator):
    config_class = SpaceMouseTeleopConfig
    name = "space_mouse"

    def __init__(self, config: SpaceMouseTeleopConfig):
        super().__init__(config)
        self.config = config
        self.robot_type = config.type
        self.thread_reader: SpaceMouseReader | None = None
        self.gripper_state = 0
        self.last_button_state = 0

    @property
    def action_features(self) -> dict:
        names = {
            "delta_x": 0,
            "delta_y": 1,
            "delta_z": 2,
            "delta_roll": 3,
            "delta_pitch": 4,
            "delta_yaw": 5,
            "gripper": 6,
            "reset": 7,
        }
        return {"dtype": "float32", "shape": (len(names),), "names": names}

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self.thread_reader is not None and self.thread_reader.is_alive()

    @property
    def is_calibrated(self) -> bool:
        return True

    def configure(self) -> None:
        return None

    def calibrate(self) -> None:
        return None

    def connect(self, calibrate: bool = False) -> None:
        del calibrate
        if self.is_connected:
            raise DeviceAlreadyConnectedError("SpaceMouseTeleop is already connected.")
        if pyspacemouse is None:
            raise ImportError("pyspacemouse is required to use SpaceMouseTeleop.")
        if not pyspacemouse.open():
            print("Could not connect to Space Mouse.")
            sys.exit(1)
        self.thread_reader = SpaceMouseReader()
        self.thread_reader.start()

    def disconnect(self) -> None:
        if not self.is_connected:
            raise DeviceNotConnectedError("SpaceMouseTeleop is not connected.")
        assert self.thread_reader is not None
        self.thread_reader.stop()
        self.thread_reader.join()
        self.thread_reader = None

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        del feedback
        return None

    def get_action(self) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError("SpaceMouseTeleop is not connected.")
        assert self.thread_reader is not None
        state = self.thread_reader.get_state()
        if state is None:
            return {}

        if state.buttons[0] and not self.last_button_state:
            self.gripper_state = 0 if self.gripper_state == 1 else 1
        self.last_button_state = state.buttons[0]

        cfg = self.config
        return {
            "delta_x": state.x * cfg.scale_x,
            "delta_y": state.y * cfg.scale_y,
            "delta_z": state.z * cfg.scale_z,
            "delta_roll": state.roll * cfg.scale_roll,
            "delta_pitch": state.pitch * cfg.scale_pitch,
            "delta_yaw": state.yaw * cfg.scale_yaw,
            "gripper": self.gripper_state,
            "reset": bool(state.buttons[1]),
        }
