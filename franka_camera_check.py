#!/usr/bin/env python3

import argparse
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lerobot.cameras.realsense import RealSenseCamera
from lerobot.robots.franka.config_franka import FrankaConfig


class CameraReaderWorker:
    def __init__(self, name, config, timeout_ms=200, read_hz=30.0):
        self.name = name
        self.config = config
        self.timeout_ms = timeout_ms
        self.read_hz = read_hz
        self.camera = RealSenseCamera(config)
        self._lock = threading.Lock()
        self._thread = None
        self._running = False
        self.latest_frame = None
        self.latest_timestamp = None
        self.success_count = 0
        self.failure_count = 0
        self.consecutive_failures = 0
        self.max_consecutive_failures = 0
        self.last_error = None
        self.start_time = None

    def connect(self):
        self.camera.connect()
        self.start_time = time.perf_counter()

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, name=f"{self.name}_reader", daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self.camera.is_connected:
            self.camera.disconnect()

    def snapshot(self):
        with self._lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()
            return {
                "frame": frame,
                "success_count": self.success_count,
                "failure_count": self.failure_count,
                "consecutive_failures": self.consecutive_failures,
                "max_consecutive_failures": self.max_consecutive_failures,
                "last_error": self.last_error,
                "elapsed_s": 0.0 if self.start_time is None else time.perf_counter() - self.start_time,
            }

    def _loop(self):
        target_interval = 0.0 if self.read_hz <= 0 else 1.0 / self.read_hz
        while self._running:
            loop_start = time.perf_counter()
            try:
                frame = self.camera.read(timeout_ms=self.timeout_ms)
                with self._lock:
                    self.latest_frame = frame
                    self.latest_timestamp = time.time()
                    self.success_count += 1
                    self.consecutive_failures = 0
                    self.last_error = None
            except Exception as exc:
                with self._lock:
                    self.failure_count += 1
                    self.consecutive_failures += 1
                    self.max_consecutive_failures = max(
                        self.max_consecutive_failures, self.consecutive_failures
                    )
                    self.last_error = f"{type(exc).__name__}: {exc}"
                print(f"[{self.name}] read error: {type(exc).__name__}: {exc}", flush=True)

            if target_interval > 0:
                remaining = target_interval - (time.perf_counter() - loop_start)
                if remaining > 0:
                    time.sleep(remaining)


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Standalone RealSense camera checker for Franka.")
    parser.add_argument("--camera", choices=("fixed", "wrist", "both"), default="fixed")
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--save-dir", type=Path, default=None)
    parser.add_argument("--timeout-ms", type=int, default=200)
    parser.add_argument("--read-hz", type=float, default=30.0)
    parser.add_argument("--report-interval", type=float, default=1.0)
    parser.add_argument("--fixed-name", type=str, default=None)
    parser.add_argument("--wrist-name", type=str, default=None)
    return parser


def build_camera_configs(args):
    franka_cfg = FrankaConfig()
    configs = {}
    if args.camera in ("fixed", "both"):
        fixed_cfg = franka_cfg.fixed_camera_config
        if args.fixed_name:
            fixed_cfg = replace(fixed_cfg, serial_number_or_name=args.fixed_name)
        configs["fixed_camera"] = fixed_cfg
    if args.camera in ("wrist", "both"):
        wrist_cfg = franka_cfg.wrist_camera_config
        if args.wrist_name:
            wrist_cfg = replace(wrist_cfg, serial_number_or_name=args.wrist_name)
        configs["wrist_camera"] = wrist_cfg
    return configs


def maybe_show_frames(workers):
    for name, worker in workers.items():
        snapshot = worker.snapshot()
        frame = snapshot["frame"]
        if frame is None:
            continue
        display_frame = frame if frame.dtype == np.uint8 else cv2.convertScaleAbs(frame)
        cv2.imshow(name, cv2.cvtColor(display_frame, cv2.COLOR_RGB2BGR))
    key = cv2.waitKey(1) & 0xFF
    return key in (27, ord("q"))


def maybe_save_frames(workers, save_dir):
    if save_dir is None:
        return
    save_dir.mkdir(parents=True, exist_ok=True)
    for name, worker in workers.items():
        snapshot = worker.snapshot()
        frame = snapshot["frame"]
        if frame is None:
            print(f"[{name}] no frame available to save.", flush=True)
            continue
        output_path = save_dir / f"{name}.png"
        cv2.imwrite(str(output_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        print(f"[{name}] saved latest frame to {output_path}", flush=True)


def main():
    args = build_arg_parser().parse_args()
    camera_configs = build_camera_configs(args)
    workers = {
        name: CameraReaderWorker(name=name, config=config, timeout_ms=args.timeout_ms, read_hz=args.read_hz)
        for name, config in camera_configs.items()
    }

    try:
        for worker in workers.values():
            worker.connect()
            worker.start()

        start_time = time.perf_counter()
        next_report_time = start_time + args.report_interval
        while True:
            now = time.perf_counter()
            if args.duration > 0 and now - start_time >= args.duration:
                break
            if now >= next_report_time:
                for name, worker in workers.items():
                    snapshot = worker.snapshot()
                    elapsed_s = max(snapshot["elapsed_s"], 1e-6)
                    fps = snapshot["success_count"] / elapsed_s
                    print(
                        f"[{name}] fps={fps:.2f} ok={snapshot['success_count']} fail={snapshot['failure_count']} "
                        f"max_consecutive_fail={snapshot['max_consecutive_failures']} last_error={snapshot['last_error'] or '-'}",
                        flush=True,
                    )
                next_report_time = now + args.report_interval
            if args.show and maybe_show_frames(workers):
                break
            time.sleep(0.01)
    finally:
        maybe_save_frames(workers, args.save_dir)
        for worker in workers.values():
            worker.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
