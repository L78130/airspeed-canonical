"""One-way handoff and asynchronous trajectory output for the supervised pilot."""

import json
import math
from pathlib import Path
from queue import Full, Queue
from threading import Lock, Thread

import cv2
import numpy as np

DIMS = {"left": 7, "right": 7, "hand": 6}
CANDIDATE_MAX_AGE = 0.2
ARM_PARTS = ("left", "right")
ARM_ALIGN_LIMIT_RAD = 0.15
HAND_TRIGGER_DEADZONE = 0.07
HAND_MAX_RATE_RAD_S = 1.0
OUTCOMES = {"lifted", "placed", "missed", "aborted", "timeout"}


class Takeover:
    def __init__(self):
        self.mode = "policy"
        self.button_ns = 0
        self.align_at = None
        self.hold = None
        self.offset = None
        self.alignment = {}
        self._candidates = {}
        self._lock = Lock()

    def update(self, part, position, now):
        values = np.asarray(position, dtype=np.float32)
        # IK can publish a separate gripper angle after the seven arm joints.
        if values.shape == (8,):
            values = values[:7]
        if values.shape != (DIMS[part],) or not np.isfinite(values).all():
            return
        with self._lock:
            self._candidates[part] = values, now

    def request(self, state, button_ns):
        self.mode = "waiting_calibration"
        self.button_ns = button_ns
        self.align_at = None
        self.hold = state.copy()
        self.offset = None
        self.alignment = {}

    def calibration(self, event, button_ns, now):
        if button_ns <= self.button_ns:
            return False
        if event == "calibrated" and self.mode in (
            "waiting_calibration", "waiting_start", "waiting"
        ):
            self.mode = "waiting_start"
            self.align_at = None
        elif event == "align" and self.mode == "waiting_start":
            self.mode = "waiting"
            self.align_at = now
        else:
            return False
        self.button_ns = button_ns
        return True

    def choose(self, state, now):
        if self.mode == "policy":
            raise RuntimeError("manual command requested before takeover")
        if self.mode not in ("waiting", "human"):
            return "hold", self.hold
        with self._lock:
            samples = [self._candidates.get(part) for part in ARM_PARTS]
        cutoff = max(self.align_at, now - CANDIDATE_MAX_AGE)
        fresh = all(sample is not None and sample[1] > cutoff for sample in samples)
        if self.mode == "waiting":
            for i, (side, sample) in enumerate(zip(ARM_PARTS, samples)):
                if sample is None or sample[1] <= cutoff:
                    self.alignment[side] = None
                    continue
                # The operator must bring the VR target toward the measured arm angle.
                correction = state[7 * i:7 * (i + 1)] - sample[0]
                self.alignment[side] = correction.tolist()
            if fresh and all(
                abs(delta) <= ARM_ALIGN_LIMIT_RAD
                for correction in self.alignment.values() for delta in correction
            ):
                self.offset = state[:14] - np.concatenate([sample[0] for sample in samples])
                self.mode = "human"
                return "human", state.copy()
        elif fresh:
            candidate = np.concatenate([sample[0] for sample in samples])
            return "human", np.concatenate([candidate + self.offset, self.hold[14:]])
        else:
            self.hold = state.copy()
            self.mode = "lost"
        return "hold", self.hold


class HandClutch:
    """Hold measured fingers through takeover, then accept deliberate VR input."""

    def __init__(self, grasp_pose):
        self.grasp_pose = np.asarray(grasp_pose, dtype=np.float32)

    def capture(self, measured, now):
        self.anchor = measured.copy()
        self.command = measured.copy()
        self.captured_at = self.updated_at = now
        self.trigger_ready = self.open_ready = False

    def step(self, buttons, now):
        elapsed = max(0.0, min(0.05, now - self.updated_at))
        self.updated_at = now
        if buttons is None or buttons[2] <= max(self.captured_at, now - CANDIDATE_MAX_AGE):
            if now - self.captured_at > CANDIDATE_MAX_AGE:
                # Preserve the last target and require a fresh release on reconnect.
                self.capture(self.command, now)
            return self.command

        trigger, open_pressed, _ = buttons
        if open_pressed and self.open_ready:
            self.anchor = np.zeros_like(self.anchor)
            self.trigger_ready = False
        self.open_ready = not open_pressed
        if trigger <= HAND_TRIGGER_DEADZONE and not open_pressed:
            self.trigger_ready = True

        fraction = max(0.0, (trigger - HAND_TRIGGER_DEADZONE) / (1.0 - HAND_TRIGGER_DEADZONE))
        target = self.anchor
        if self.trigger_ready:
            target = self.anchor + fraction * (self.grasp_pose - self.anchor)
        step_limit = HAND_MAX_RATE_RAD_S * elapsed
        self.command += np.clip(target - self.command, -step_limit, step_limit)
        return self.command


class RolloutWriter:
    """Save selected commands at control rate; encode each camera image only once."""

    def __init__(self, directory, metadata, *, queue_size=180):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        self._queue = Queue(maxsize=queue_size)
        self._error = None
        self._worker = Thread(target=self._write, name="rollout-writer", daemon=True)
        self._worker.start()

    def add(self, record, images=None):
        if self._error is not None:
            raise RuntimeError("rollout recorder failed") from self._error
        try:
            self._queue.put_nowait((record, images))
        except Full as exc:
            raise RuntimeError("rollout recorder overflow; ending trial") from exc

    def close(self):
        while self._worker.is_alive():
            try:
                self._queue.put(None, timeout=0.1)
                break
            except Full:
                continue
        self._worker.join()
        if self._error is not None:
            raise RuntimeError("rollout recorder failed") from self._error

    def _write(self):
        last_images = {}
        image_paths = {}
        image_index = 0
        try:
            (self.directory / "frames").mkdir()
            with (self.directory / "timeline.jsonl").open("w") as stream:
                while (entry := self._queue.get()) is not None:
                    record, images = entry
                    if images is not None:
                        for name, img in images.items():
                            if last_images.get(name) is img:
                                continue
                            rel = f"frames/{image_index:08d}_{name}.jpg"
                            bgr = cv2.cvtColor(img.transpose(1, 2, 0), cv2.COLOR_RGB2BGR)
                            if not cv2.imwrite(str(self.directory / rel), bgr):
                                raise OSError(f"could not save {rel}")
                            image_paths[name] = rel
                            last_images[name] = img
                            image_index += 1
                        record["images"] = dict(image_paths)
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                    if images is None:
                        stream.flush()
        except Exception as exc:
            self._error = exc


def finite_or_none(values):
    return [float(v) if math.isfinite(v) else None for v in values]
