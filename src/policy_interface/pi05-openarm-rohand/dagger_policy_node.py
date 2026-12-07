#!/usr/bin/env python3
"""Record one supervised rollout with a one-way VR takeover."""

from pathlib import Path
from queue import Empty, SimpleQueue
import sys
import time
from uuid import uuid4

import numpy as np
from sensor_msgs.msg import JointState, Joy
from std_msgs.msg import String

from dagger_core import (
    ARM_ALIGN_LIMIT_RAD, DIMS, OUTCOMES, HandClutch, RolloutWriter, Takeover, finite_or_none,
)
from policy_node import CAMERA_KEYS, REALTIME_QOS, PolicyNode, main

CONTROL_TOPIC = "/dagger/control"
CANDIDATE_TOPICS = {
    "left": "/dagger/vr/left_arm_candidate",
    "right": "/dagger/vr/right_arm_candidate",
}
# VR axes after B pins the headset heading. Commands refer to that heading.
VR_DIRECTIONS = (("left", "right"), ("down", "up"), ("forward", "backward"))
WRIST_POSITION_TOLERANCE_M = 0.02


def hand_direction(side, delta_vr, angle_deg):
    axis = int(np.argmax(np.abs(delta_vr)))
    delta = delta_vr[axis]
    if abs(delta) >= WRIST_POSITION_TOLERANCE_M:
        direction = VR_DIRECTIONS[axis][int(delta > 0)]
        return f"Move your {side} hand {direction} {abs(delta) * 100:.0f} cm."
    if angle_deg >= 10:
        return f"Keep your {side} hand here and adjust your wrist angle."
    return f"{side.capitalize()} hand position close. Try a small hand reposition."


class WristAlignment:
    def __init__(self, adapter):
        from yourdfpy import URDF
        import yaml

        robot = yaml.safe_load((adapter / "config/robot.yaml").read_text())
        mapping = yaml.safe_load((adapter / "config/vr.yaml").read_text())["axis_mapping"]
        self._model = URDF.load(adapter / robot["urdf_path"], load_meshes=False,
                                load_collision_meshes=False)
        self._end_effectors = robot["end_effectors"]
        self._robot_to_vr = np.linalg.inv(mapping["native_to_intermediate"]) / mapping["position_scale"]
        self._joints = [f"openarm_{side}_joint{i}" for side in CANDIDATE_TOPICS for i in range(1, 8)]

    def _poses(self, joints):
        self._model.update_cfg(dict(zip(self._joints, joints, strict=True)))
        return {side: self._model.get_transform(link) for side, link in self._end_effectors.items()}

    def report(self, state, alignment):
        corrections = np.zeros(14)
        for i, side in enumerate(CANDIDATE_TOPICS):
            if alignment[side] is not None:
                corrections[7 * i:7 * (i + 1)] = alignment[side]
        measured = self._poses(state[:14])
        virtual = self._poses(state[:14] - corrections)
        messages = []
        for side, correction in alignment.items():
            if correction is None:
                messages.append(f"{side.capitalize()} hand: waiting for VR tracking.")
                continue
            if max(map(abs, correction)) <= ARM_ALIGN_LIMIT_RAD:
                messages.append(f"{side.capitalize()} hand aligned.")
                continue

            target_pose, current_pose = measured[side], virtual[side]
            delta_vr = self._robot_to_vr @ (target_pose[:3, 3] - current_pose[:3, 3])
            relative = target_pose[:3, :3] @ current_pose[:3, :3].T
            angle_deg = np.degrees(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
            messages.append(hand_direction(side, delta_vr, angle_deg))
        return messages


def configured_grasp_pose():
    adapter = Path(__file__).resolve().parents[2] / "robot_interface/openarm/roh-hand-ros2-adaptor"
    sys.path.append(str(adapter))
    from roh_units import counts_to_rad
    from roh_vr_controller_node import GESTURE_POSITIONS, load_hand_configs

    hands = load_hand_configs(adapter / "config/roh_hand.yaml")
    right = next(hand for hand in hands if hand.driver.side == "right")
    return [
        counts_to_rad(count, limit)
        for count, limit in zip(
            GESTURE_POSITIONS["five_finger_grasp"], right.vr.fsm.closed_rad, strict=True
        )
    ]


class DaggerPolicyNode(PolicyNode):
    def __init__(self, args):
        super().__init__(args)
        self.takeover = Takeover()
        self._hand_clutch = HandClutch(configured_grasp_pose())
        self._hand_buttons = None
        self._next_alignment_log = 0.0
        self._wrist_alignment = WristAlignment(
            Path(__file__).resolve().parents[2] / "robot_interface/openarm/openarm-ik-ros2-adaptor"
        )
        self._events = SimpleQueue()
        self._outcome = None
        self._pending_hold = False
        self._current = None
        self._grip_ready = False
        self._left_y_ready = False
        self._trial_active = False
        self.create_subscription(String, CONTROL_TOPIC, self._control, 10)
        self.create_subscription(Joy, "/vr/left_buttons", self._vr_left_buttons, REALTIME_QOS)
        self.create_subscription(Joy, "/vr/right_buttons", self._vr_buttons, REALTIME_QOS)
        self.create_subscription(String, "/dagger/vr/calibration", self._vr_calibration, 10)
        self.create_subscription(JointState, "/roh/right/joint_state", self._hand_feedback, REALTIME_QOS)
        for part, topic in CANDIDATE_TOPICS.items():
            self.create_subscription(
                JointState, topic, lambda msg, p=part: self.takeover.update(p, msg.position, time.monotonic()),
                REALTIME_QOS)
        trial = Path(args.record_dir) / (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8])
        arms = [f"{side}_joint_{i}" for side in ("left", "right") for i in range(1, 8)]
        hand = [f"right_hand_{f}" for f in ("thumb", "index", "middle", "ring", "pinky", "thumb_root")]
        self._rollout = RolloutWriter(trial, {
            "schema_version": 1,
            "prompt": args.prompt,
            "action_hz": args.action_hz,
            "joint_order": arms + hand,
            "camera_names": list(CAMERA_KEYS),
            "dry_run": args.dry_run,
        })
        self.get_logger().info(f"Recording pilot rollout in {trial}; control topic: {CONTROL_TOPIC}")

    def _control(self, msg):
        command = msg.data.strip().lower()
        if command == "takeover" or command in OUTCOMES:
            self._events.put((command, self.get_clock().now().nanoseconds))
        else:
            self.get_logger().warning(f"Ignoring unknown rollout command: {command!r}")

    def _vr_left_buttons(self, msg):
        # Pico left controller: axes[5] is Y (symmetric to B on the right controller).
        if len(msg.axes) <= 5 or not getattr(self, "_trial_active", False):
            return
        y_btn = msg.axes[5]
        if not np.isfinite(y_btn):
            return
        if y_btn <= 0.35:
            self._left_y_ready = True
        elif y_btn >= 0.55 and getattr(self, "_left_y_ready", False):
            self._left_y_ready = False
            stamp = msg.header.stamp
            outcome = getattr(self.args, "finish_outcome", "placed")
            self._events.put((outcome, stamp.sec * 10**9 + stamp.nanosec))

    def _vr_buttons(self, msg):
        # Pico axes: index trigger, side grip, ..., right thumbstick click.
        if len(msg.axes) < 2:
            return
        trigger, grip = msg.axes[:2]
        if np.isfinite(trigger):
            button_open = len(msg.axes) > 3 and msg.axes[3] > 0.5
            self._hand_buttons = (min(1.0, max(0.0, trigger)), button_open, time.monotonic())
        if grip <= 0.35:
            self._grip_ready = True
        elif grip >= 0.55 and self._grip_ready:
            self._grip_ready = False
            stamp = msg.header.stamp
            self._events.put(("takeover", stamp.sec * 10**9 + stamp.nanosec))

    def _vr_calibration(self, msg):
        event, _, stamp = msg.data.partition(" ")
        if event in ("calibrated", "align") and stamp.isascii() and stamp.isdigit():
            self._events.put((event, int(stamp)))

    def _hand_feedback(self, msg):
        if len(msg.effort) == DIMS["hand"]:
            self._current = time.monotonic(), finite_or_none(msg.effort)

    def _observation(self):
        return self.obs.snapshot(copy_images=False)

    def _should_stop(self):
        return self._outcome is not None

    def _accept_policy_result(self):
        return self.takeover.mode == "policy" and not self._should_stop()

    def _override_step(self, state, images, oldest_age):
        self._trial_active = True
        now = time.monotonic()
        while True:
            try:
                command, button_ns = self._events.get_nowait()
            except Empty:
                break
            if command in OUTCOMES:
                with self._infer_lock:
                    self._outcome = command
                    self._chunk = None
                fresh = oldest_age <= self.args.stale_timeout and np.isfinite(state).all()
                self.get_logger().info(
                    f"Trial finished (outcome={command!r}, mode={self.takeover.mode!r}). Stopping recording."
                )
                self._rollout.add({"event": "outcome", "t": now, "outcome": command,
                                   "control_mode": self.takeover.mode,
                                   "state": state.tolist() if fresh else None}, images if fresh else None)
                return True
            if command == "takeover":
                with self._infer_lock:
                    self.takeover.request(state, button_ns)
                    self._chunk = None
                self._pending_hold = True
                self.get_logger().info("Takeover requested. Holding measured pose when feedback is fresh. Press right B.")
                self._rollout.add({"event": "takeover_requested", "t": now})
            elif (command == "calibrated" and self.takeover.mode == "human"
                  and button_ns > self.takeover.button_ns):
                # A new VR origin would invalidate the active joint offset.
                self.takeover.mode = "lost"
                self._pending_hold = True
                self.get_logger().warning("VR recalibrated during human control. Grip, then B and A to re-engage.")
                self._rollout.add({"event": "control_mode", "t": now, "mode": "lost"})
            elif self.takeover.calibration(command, button_ns, now):
                self._rollout.add({"event": "control_mode", "t": now, "mode": self.takeover.mode})
                if command == "calibrated":
                    self.get_logger().info("VR calibrated. Press right A.")
                else:
                    self._next_alignment_log = 0.0
                    self.get_logger().info("Move the VR targets to match both arms. Hand pose stays held.")
        if self.takeover.mode == "policy":
            return False
        if oldest_age > self.args.stale_timeout or not np.isfinite(state).all():
            if self.takeover.mode == "human":
                self.takeover.mode = "lost"
                self._rollout.add({"event": "stale_observation", "t": now})
            self._pending_hold = True
            return True
        if self._pending_hold:
            self.takeover.hold = state.copy()
            self._pending_hold = False
            self._record_action("hold", self.takeover.hold, state, images, oldest_age)
            return True
        prior = self.takeover.mode
        source, action = self.takeover.choose(state, now)
        if prior != self.takeover.mode:
            self._rollout.add({"event": "control_mode", "t": now, "mode": self.takeover.mode})
            if self.takeover.mode == "human":
                self._hand_clutch.capture(state[14:], now)
                self.get_logger().info("Both arms matched. HUMAN CONTROL selected. Hand pose held.")
            else:
                self.get_logger().warning("VR arm targets expired. Holding pose. Grip, then B and A to re-engage.")
        elif source == "human":
            action[14:] = self._hand_clutch.step(self._hand_buttons, now)
        elif prior == "waiting" and now >= self._next_alignment_log:
            self._next_alignment_log = now + 1.0
            alignment = self.takeover.alignment.copy()
            for message in self._wrist_alignment.report(state, alignment):
                self.get_logger().info(message)
            self._rollout.add({"event": "arm_alignment", "t": now, "target_correction_rad": alignment})
        self._record_action(source, action, state, images, oldest_age)
        return True

    def _send_step(self, action, state, images, oldest_age):
        return self._record_action("policy", action, state, images, oldest_age)

    def _record_action(self, source, action, state, images, oldest_age):
        if not np.isfinite(action).all() or not np.isfinite(state).all():
            raise RuntimeError("non-finite robot action or observation")
        sent = False
        if not self.args.dry_run and self._push_arm_cmd(action[:7], action[7:14]):
            self._send_hand_cmd(action[14:20])
            sent = True
        now = time.monotonic()
        current = self._current
        self._rollout.add({
            "event": "action", "t": now, "source": source, "dispatched": sent,
            "state": state.tolist(), "action": action.tolist(),
            "oldest_observation_age_s": oldest_age,
            "hand_current_ma": current[1] if current and now-current[0] <= 0.2 else None,
            "chunk_id": self._chunk_seq if source == "policy" else None,
            "action_idx": self._chunk_idx - 1 if source == "policy" else None,
        }, images)
        return sent

    def destroy_node(self):
        try:
            if self._outcome is None:
                self._rollout.add({"event": "outcome", "t": time.monotonic(),
                                   "outcome": "aborted", "control_mode": self.takeover.mode})
        finally:
            try:
                self._rollout.close()
            finally:
                super().destroy_node()


def configure_parser(parser):
    parser.description = __doc__
    parser.add_argument("--record-dir", type=Path, required=True,
                        help="parent directory for the new rollout recording")
    parser.add_argument("--finish-outcome", default="placed", choices=sorted(OUTCOMES),
                        help="terminal outcome label recorded when pressing left Y (default: placed)")


if __name__ == "__main__":
    main(DaggerPolicyNode, configure_parser=configure_parser)
