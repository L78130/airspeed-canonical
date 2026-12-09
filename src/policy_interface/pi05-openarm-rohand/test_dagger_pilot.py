"""Offline checks for one-way control and expert-data integrity."""

import json
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from sensor_msgs.msg import Joy
from std_msgs.msg import String

from dagger_core import ARM_PARTS, DIMS, HandClutch, RolloutWriter, Takeover
from dagger_policy_node import DaggerPolicyNode, hand_direction
from export_dagger import export


class TestTakeover(unittest.TestCase):
    def setUp(self):
        self.gate = Takeover()
        self.pose = np.zeros(20, dtype=np.float32)
        # Measured partial grasp from a rollout that never passed the old gate.
        self.pose[14:] = [0.36, 0.388, 0.0, 0.0, 0.0, 0.659]

    def publish(self, t, angle=0.0):
        for part in ARM_PARTS:
            self.gate.update(part, [angle] * DIMS[part], t)

    def test_handoff_waits_for_new_aligned_targets_and_anchors_first_command(self):
        self.gate.request(self.pose, 100)
        self.publish(2.01)
        self.assertFalse(self.gate.calibration("calibrated", 99, 2.02))
        self.assertFalse(self.gate.calibration("align", 101, 2.02))
        self.assertEqual(self.gate.choose(self.pose, 2.02)[0], "hold")
        self.assertTrue(self.gate.calibration("calibrated", 102, 2.03))
        self.assertEqual(self.gate.choose(self.pose, 2.03)[0], "hold")
        self.assertFalse(self.gate.calibration("align", 102, 2.04))
        self.assertTrue(self.gate.calibration("align", 103, 2.04))
        self.assertEqual(self.gate.choose(self.pose, 2.04)[0], "hold")
        self.assertEqual(self.gate.alignment, {"left": None, "right": None})
        self.gate.update("left", [0, 0, 0.4, 0, 0, 0, 0], 2.05)
        self.assertEqual(self.gate.choose(self.pose, 2.06)[0], "hold")
        np.testing.assert_allclose(self.gate.alignment["left"], [0, 0, -0.4, 0, 0, 0, 0])
        self.assertIsNone(self.gate.alignment["right"])
        self.publish(2.07, angle=0.05)
        source, action = self.gate.choose(self.pose, 2.08)
        self.assertEqual(source, "human")
        np.testing.assert_array_equal(action, self.pose)
        self.publish(2.09, angle=0.08)
        action = self.gate.choose(self.pose, 2.10)[1]
        np.testing.assert_allclose(action[:14], 0.03)
        np.testing.assert_array_equal(action[14:], self.pose[14:])
        self.assertEqual(self.gate.choose(self.pose, 2.3)[0], "hold")
        self.publish(2.31)
        self.assertEqual(self.gate.choose(self.pose, 2.32)[0], "hold")
        self.assertEqual(self.gate.mode, "lost")

    def test_node_takeover_blocks_policy_and_toggles_both_output_routes(self):
        node = DaggerPolicyNode.__new__(DaggerPolicyNode)
        node.args = SimpleNamespace(stale_timeout=0.5, dry_run=False)
        node.takeover = self.gate
        node._hand_clutch = HandClutch(np.ones(6))
        node._hand_buttons = None
        node._next_alignment_log = 0.0
        node._wrist_alignment = Mock()
        node._wrist_alignment.report.return_value = ["Move your right hand up 4 cm."]
        node._events = SimpleQueue()
        node._grip_ready = False
        node.get_logger = Mock()
        node._outcome = None
        node._pending_hold = False
        node._current = None
        node._infer_lock = Lock()
        node._chunk = np.ones((5, 20))
        node._chunk_seq = 3
        node._chunk_idx = 1
        node._rollout = Mock()
        node._push_arm_cmd = Mock(return_value=True)
        node._send_hand_cmd = Mock()

        self.assertTrue(node._accept_policy_result())
        # The index trigger alone leaves policy in charge.
        node._vr_buttons(Joy(axes=[1.0, 0.0]))
        self.assertFalse(node._override_step(self.pose, {}, 0.0))
        grip = Joy(axes=[0.0, 0.8])
        grip.header.stamp.sec = 1
        node._vr_buttons(grip)
        node._vr_buttons(grip)
        self.assertEqual(node._events.qsize(), 1)
        self.assertTrue(node._override_step(self.pose, {}, 0.0))
        self.assertIsNone(node._chunk)
        self.assertFalse(node._accept_policy_result())
        self.assertFalse(node._install_policy_chunk(np.ones((5, 20))))
        self.assertIsNone(node._chunk)
        self.assertEqual(node._rollout.add.call_args.args[0]["source"], "hold")
        self.assertEqual(node._push_arm_cmd.call_count, 1)
        self.assertEqual(node._send_hand_cmd.call_count, 1)

        # A disconnected arm route must not dispatch a hand-only command.
        node._push_arm_cmd.return_value = False
        self.assertTrue(node._override_step(self.pose, {}, 0.0))
        self.assertFalse(node._rollout.add.call_args.args[0]["dispatched"])
        self.assertEqual(node._send_hand_cmd.call_count, 1)

        node._vr_calibration(String(data="align 1000000010"))
        node._vr_calibration(String(data="calibrated 1000000005"))
        node._vr_calibration(String(data="align 1000000011"))
        self.assertTrue(node._override_step(self.pose, {}, 0.0))
        self.assertEqual(node.takeover.mode, "waiting")
        self.assertEqual(node._rollout.add.call_args.args[0]["source"], "hold")
        self.assertTrue(any(
            call.args[0]["event"] == "arm_alignment" for call in node._rollout.add.call_args_list
        ))
        now = self.gate.align_at
        self.publish(now + 0.01)
        node._push_arm_cmd.return_value = True
        with patch("dagger_policy_node.time.monotonic", return_value=now + 0.02):
            self.assertTrue(node._override_step(self.pose, {}, 0.0))
        self.assertEqual(node.takeover.mode, "human")
        self.assertEqual(node._rollout.add.call_args.args[0]["source"], "human")
        np.testing.assert_array_equal(node._send_hand_cmd.call_args.args[0], self.pose[14:])
        self.assertTrue(any(
            "HUMAN CONTROL selected" in call.args[0]
            for call in node.get_logger.return_value.info.call_args_list
        ))
        node._events.put(("lifted", 0))
        self.assertTrue(node._override_step(self.pose, {}, 0.0))
        self.assertTrue(node._should_stop())
        self.assertEqual(node._rollout.add.call_args.args[0]["outcome"], "lifted")
        self.assertEqual(node._push_arm_cmd.call_count, 4)

    def test_left_y_button_ends_trial_and_stops_recording(self):
        node = DaggerPolicyNode.__new__(DaggerPolicyNode)
        node.args = SimpleNamespace(stale_timeout=0.5, dry_run=False, finish_outcome="placed")
        node.takeover = self.gate
        node._hand_clutch = HandClutch(np.ones(6))
        node._hand_buttons = None
        node._next_alignment_log = 0.0
        node._wrist_alignment = Mock()
        node._events = SimpleQueue()
        node._grip_ready = False
        node._left_y_ready = False
        node._trial_active = False
        node.get_logger = Mock()
        node._outcome = None
        node._pending_hold = False
        node._current = None
        node._infer_lock = Lock()
        node._chunk = np.ones((5, 20))
        node._chunk_seq = 1
        node._chunk_idx = 0
        node._rollout = Mock()
        node._push_arm_cmd = Mock(return_value=True)
        node._send_hand_cmd = Mock()

        # Left Y before the trial loop starts must be ignored.
        y_pressed = Joy(axes=[0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        y_released = Joy(axes=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        node._vr_left_buttons(y_released)
        node._vr_left_buttons(y_pressed)
        self.assertEqual(node._events.qsize(), 0)

        # Once active, Y must be seen released first, then rising edge finishes the trial.
        self.assertFalse(node._override_step(self.pose, {}, 0.0))
        self.assertTrue(node._trial_active)
        node._vr_left_buttons(y_pressed)  # held without release -> ignored
        self.assertEqual(node._events.qsize(), 0)
        node._vr_left_buttons(Joy(axes=[0.0, 0.0, 0.0, 0.0, 1.0, 0.0]))  # X button -> arms Y (y=0), does not end
        self.assertEqual(node._events.qsize(), 0)
        y_pressed.header.stamp.sec = 5
        node._vr_left_buttons(y_pressed)
        node._vr_left_buttons(y_pressed)  # held -> single edge only
        self.assertEqual(node._events.qsize(), 1)
        self.assertTrue(node._override_step(self.pose, {}, 0.0))
        self.assertTrue(node._should_stop())
        self.assertIsNone(node._chunk)
        self.assertEqual(node._rollout.add.call_args.args[0]["outcome"], "placed")


class TestHandDirection(unittest.TestCase):
    def test_largest_component_gives_one_controller_direction(self):
        cases = (
            ([0.05, 0.01, 0.01], "right"),
            ([-0.05, 0.01, 0.01], "left"),
            ([0.01, 0.05, 0.01], "up"),
            ([0.01, -0.05, 0.01], "down"),
            ([0.01, 0.01, -0.05], "forward"),
            ([0.01, 0.01, 0.05], "backward"),
        )
        for delta, direction in cases:
            with self.subTest(direction=direction):
                self.assertEqual(hand_direction("right", delta, 0), f"Move your right hand {direction} 5 cm.")

    def test_close_position_suggests_wrist_adjustment_or_repositioning(self):
        self.assertIn("wrist angle", hand_direction("left", [0.01, 0.0, 0.01], 20))
        self.assertIn("small hand reposition", hand_direction("left", [0.0, 0.01, 0.0], 0))


class TestHandClutch(unittest.TestCase):
    def test_partial_grasp_held_until_fresh_deliberate_input(self):
        clutch = HandClutch(np.ones(6, dtype=np.float32))
        measured = np.array([0.36, 0.388, 0.0, 0.0, 0.0, 0.659], dtype=np.float32)
        clutch.capture(measured, 1.0)
        np.testing.assert_array_equal(clutch.step(None, 1.02), measured)
        np.testing.assert_array_equal(clutch.step((0.8, True, 0.99), 1.04), measured)
        np.testing.assert_array_equal(clutch.step((0.8, True, 1.05), 1.06), measured)
        np.testing.assert_array_equal(clutch.step((0.0, False, 1.07), 1.08), measured)
        closing = clutch.step((0.8, False, 1.09), 1.10).copy()
        self.assertTrue(np.all(closing > measured))
        self.assertLessEqual(float(np.max(closing - measured)), 0.020001)
        np.testing.assert_allclose(clutch.step((0.0, False, 1.11), 1.12), measured, atol=1e-6)
        opened = clutch.step((0.0, True, 1.13), 1.14).copy()
        self.assertLess(opened[0], measured[0])
        self.assertLessEqual(float(np.max(measured - opened)), 0.020001)
        np.testing.assert_array_equal(clutch.step((0.0, True, 1.13), 1.5), opened)
        np.testing.assert_array_equal(clutch.step((0.9, False, 1.51), 1.52), opened)


class TestRecording(unittest.TestCase):
    def test_camera_refs_outcome_and_expert_boundaries(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            trial = root / "trial"
            writer = RolloutWriter(trial, {"prompt": "pick can", "action_hz": 60.0, "dry_run": False})
            camera = {"head": np.zeros((3, 12, 12), dtype=np.uint8)}
            for t, source, sent in [
                (1.00, "policy", True),
                (1.02, "human", True),
                (1.04, "human", True),
                (1.20, "human", True),
                (1.21, "hold", True),
                (1.22, "human", False),
            ]:
                writer.add({"event": "action", "t": t, "source": source, "dispatched": sent}, camera)
            writer.add({"event": "outcome", "t": 1.3, "outcome": "lifted"})
            writer.close()
            self.assertEqual(len(list((trial / "frames").glob("*.jpg"))), 1)
            out = root / "expert.jsonl"
            self.assertEqual(export(trial, out), 2)
            segments = [json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual([[x["t"] for x in s["steps"]] for s in segments], [[1.02, 1.04], [1.20]])
            self.assertTrue(all(s["outcome"] == "lifted" for s in segments))


if __name__ == "__main__":
    unittest.main()
