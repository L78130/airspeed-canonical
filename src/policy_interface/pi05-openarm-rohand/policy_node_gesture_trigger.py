#!/usr/bin/env python3
"""π0.5 policy deployment node, gesture-trigger action encoding.

Same as policy_node.py except the hand command path: the policy's hand dims
(14:20 of each action) carry [gesture_id, trigger, 0,0,0,0] instead of 6
motor commands. This node interprets them exactly like the VR teleop FSM
(roh_gesture_fsm.py):

  gesture_id > 0.5  -> five-finger grasp, else two-finger pinch
  trigger (0..1)    -> ready pose at 0, grasp pose at 1 (binary, with
                       hysteresis: fires above 0.6, releases below 0.4)
  hand6 = ready[gesture] + trigger * (grasp[gesture] - ready[gesture])

Poses are the counts table from roh_gesture_controller.py converted with
closed_rad = 1.6 (rad = counts / 65535 * 1.6), matching the teleop demos.
While trigger = 0 the hand holds the *ready* pose of the predicted gesture
— this reproduces the training-time thumb_root preset distribution.

Arms, cameras, chunking, staleness safety: identical to policy_node.py.
Train with repo airspeed/gesture_trigger_mix100 (config
pi05_openarm_rohand_gesture_trigger). Prompt must match training:
'pinch pen into bowl' or 'grasp can into bowl'.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState

import cv2
import zenoh
from websockets.sync.server import serve as ws_serve

from openpi_client import websocket_client_policy

REALTIME_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)

STATE_TOPICS = {
    "left_arm": "/arm/left/joint_state",
    "right_arm": "/arm/right/joint_state",
    "right_hand": "/roh/right/joint_state",
}
HAND_COMMAND_TOPIC = "/roh/right/joint_command"
CAMERA_KEYS = {
    "camera_head": "camera/head/image_raw",
    "camera_left_wrist": "camera/left_wrist/image_raw",
    "camera_right_wrist": "camera/right_wrist/image_raw",
}
ZENOH_ENVELOPE = "<QQHHB"

STATE_DIM = 20  # L arm 7 + R arm 7 + R hand 6

_COUNTS_TO_RAD = 1.6 / 65535.0

# (thumb, index, middle, ring, pinky, thumb_root), from
# roh_gesture_controller.GESTURE_POSITIONS.
READY_RAD = {
    0: np.array([15000, 0, 0, 0, 0, 45000], dtype=np.float64) * _COUNTS_TO_RAD,      # pinch ready
    1: np.array([0, 0, 0, 0, 0, 65000], dtype=np.float64) * _COUNTS_TO_RAD,           # five-finger ready
}
GRASP_RAD = {
    0: np.array([35000, 48000, 0, 0, 0, 56000], dtype=np.float64) * _COUNTS_TO_RAD,   # pinch grasp
    1: np.array([45000, 65535, 65535, 65535, 65535, 65000], dtype=np.float64) * _COUNTS_TO_RAD,  # five-finger grasp
}


class ObsCache:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: dict[str, np.ndarray] = {}
        self._images: dict[str, np.ndarray] = {}
        self._stamp: dict[str, float] = {}

    def put_state(self, name: str, position: np.ndarray) -> None:
        with self._lock:
            self._state[name] = position
            self._stamp[name] = time.monotonic()

    def put_image(self, name: str, img_chw: np.ndarray) -> None:
        with self._lock:
            self._images[name] = img_chw
            self._stamp[name] = time.monotonic()

    def snapshot(self) -> tuple[np.ndarray, dict[str, np.ndarray], float]:
        with self._lock:
            missing = [n for n in STATE_TOPICS if n not in self._state] + [
                n for n in CAMERA_KEYS if n not in self._images
            ]
            if missing:
                raise RuntimeError(f"waiting for streams: {missing}")
            state = np.concatenate(
                [self._state["left_arm"], self._state["right_arm"], self._state["right_hand"]]
            ).astype(np.float32)
            images = {k: v.copy() for k, v in self._images.items()}
            oldest_age = time.monotonic() - min(self._stamp[n] for n in list(STATE_TOPICS) + list(CAMERA_KEYS))
        if state.shape != (STATE_DIM,):
            raise RuntimeError(f"state has {state.shape[0]} dims, expected {STATE_DIM}")
        return state, images, oldest_age


def decode_camera_frame(payload: bytes) -> np.ndarray:
    import struct

    ts_ns, _seq, width, height, enc_len = struct.unpack(ZENOH_ENVELOPE, payload[: struct.calcsize(ZENOH_ENVELOPE)])
    del ts_ns
    encoding = payload[struct.calcsize(ZENOH_ENVELOPE) : struct.calcsize(ZENOH_ENVELOPE) + enc_len].decode()
    body = payload[struct.calcsize(ZENOH_ENVELOPE) + enc_len :]
    if encoding == "jpeg":
        bgr = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("cv2 failed to decode jpeg frame")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    elif encoding == "rgb8":
        rgb = np.frombuffer(body, np.uint8).reshape(height, width, 3)
    elif encoding == "bgr8":
        rgb = np.frombuffer(body, np.uint8).reshape(height, width, 3)[:, :, ::-1]
    else:
        raise ValueError(f"unsupported camera encoding {encoding!r}")
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


class GestureInterpreter:
    """[gesture_id, trigger] stream -> hand6 rad, with latching.

    Gesture latch: switch only after `gesture_hold_steps` consecutive
    disagreeing predictions. Trigger latch: fire above 0.6, release below
    0.4 (predictions are a learned 0/1 step; hysteresis kills boundary flicker).
    """

    def __init__(self, gesture_hold_steps: int = 10) -> None:
        self.gesture = 0
        self._disagree = 0
        self._hold = gesture_hold_steps
        self.triggered = False

    def step(self, gesture_raw: float, trigger_raw: float) -> np.ndarray:
        gid = 1 if gesture_raw > 0.5 else 0
        if gid != self.gesture:
            self._disagree += 1
            if self._disagree >= self._hold:
                self.gesture, self._disagree = gid, 0
        else:
            self._disagree = 0
        if not self.triggered and trigger_raw > 0.6:
            self.triggered = True
        elif self.triggered and trigger_raw < 0.4:
            self.triggered = False
        ready, grasp = READY_RAD[self.gesture], GRASP_RAD[self.gesture]
        return ready + (1.0 if self.triggered else 0.0) * (grasp - ready)


class PolicyNode(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("pi05_policy_node_gesture_trigger")
        self.args = args
        self.obs = ObsCache()
        self.gesture_interp = GestureInterpreter(gesture_hold_steps=args.gesture_hold_steps)

        for name, topic in STATE_TOPICS.items():
            self.create_subscription(
                JointState, topic,
                lambda msg, n=name: self.obs.put_state(n, np.asarray(msg.position, dtype=np.float64)),
                REALTIME_QOS,
            )
        self._hand_pub = self.create_publisher(JointState, HAND_COMMAND_TOPIC, REALTIME_QOS)

        conf = zenoh.Config()
        conf.insert_json5("connect/endpoints", json.dumps([args.zenoh_endpoint]))
        self._zenoh = zenoh.open(conf)
        for name, key in CAMERA_KEYS.items():
            self._zenoh.declare_subscriber(key, self._make_camera_handler(name))

        self._policy = websocket_client_policy.WebsocketClientPolicy(
            host=args.policy_host, port=args.policy_port
        )

        self._arm_cmd_lock = threading.Lock()
        self._arm_cmd: dict | None = None
        self._ws_clients: set = set()

        self._infer_lock = threading.Lock()
        self._chunk: np.ndarray | None = None
        self._chunk_idx = 0
        self._infer_busy = False
        self._infer_error: Exception | None = None

        self.get_logger().info(
            f"policy={args.policy_host}:{args.policy_port} prompt={args.prompt!r} "
            f"dry_run={args.dry_run} (gesture-trigger encoding)"
        )

    def _make_camera_handler(self, name: str):
        def handler(sample) -> None:
            try:
                payload = sample.payload
                data = payload.to_bytes() if hasattr(payload, "to_bytes") else bytes(payload)
                self.obs.put_image(name, decode_camera_frame(data))
            except Exception as exc:
                self.get_logger().error(f"{name}: bad camera frame: {exc}", throttle_duration_sec=5.0)

        return handler

    # ------------------------------------------------------------------ arms

    def serve_arm_ws(self) -> None:
        def on_connect(ws) -> None:
            self._ws_clients.add(ws)
            self.get_logger().info(f"arm_controller connected ({ws.remote_address})")
            try:
                for _ in ws:
                    pass
            finally:
                self._ws_clients.discard(ws)
                self.get_logger().info("arm_controller disconnected")

        with ws_serve(on_connect, self.args.ws_host, self.args.ws_port) as server:
            server.serve_forever()

    def _push_arm_cmd(self, left7: np.ndarray, right7: np.ndarray) -> None:
        with self._arm_cmd_lock:
            self._arm_cmd = {
                "type": "arm_commands",
                "joints": [*left7.tolist(), *right7.tolist()],
                "left": left7.tolist(),
                "right": right7.tolist(),
                "left_gripper_deg": None,
                "right_gripper_deg": None,
            }
            data = json.dumps(self._arm_cmd)
            clients = list(self._ws_clients)
        for ws in clients:
            try:
                ws.send(data)
            except Exception:
                self._ws_clients.discard(ws)

    # ------------------------------------------------------------------ hand

    def _send_hand_cmd(self, hand6: np.ndarray) -> None:
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.position = [float(v) for v in hand6]
        self._hand_pub.publish(msg)

    # --------------------------------------------------------------- policy

    def _infer_async(self, state: np.ndarray, images: dict[str, np.ndarray]) -> None:
        with self._infer_lock:
            if self._infer_busy:
                return
            self._infer_busy = True

        def work() -> None:
            t0 = time.perf_counter()
            try:
                obs = {"state": state, "images": images, "prompt": self.args.prompt}
                result = self._policy.infer(obs)
                chunk = np.asarray(result["actions"], dtype=np.float32)
                if chunk.ndim != 2 or chunk.shape[1] != STATE_DIM:
                    raise RuntimeError(f"policy returned actions with shape {chunk.shape}")
                self._chunk = chunk
                self._chunk_idx = 0
                self._infer_error = None
                self.get_logger().info(
                    f"infer {1e3 * (time.perf_counter() - t0):.0f} ms, chunk {chunk.shape[0]} steps",
                    throttle_duration_sec=2.0,
                )
            except Exception as exc:
                self._infer_error = exc
                self.get_logger().error(f"policy inference failed: {exc}")
            finally:
                with self._infer_lock:
                    self._infer_busy = False

        threading.Thread(target=work, daemon=True, name="policy-infer").start()

    # ----------------------------------------------------------------- loop

    def run(self) -> None:
        period = 1.0 / self.args.action_hz
        print("Waiting for all observation streams...")
        while rclpy.ok():
            try:
                self.obs.snapshot()
                break
            except RuntimeError as e:
                print(f"\r  {e}          ", end="", flush=True)
                time.sleep(0.2)
        print("\nAll streams live. Starting control loop (Ctrl+C to stop).")

        last_rate_print = time.perf_counter()
        steps = 0
        while rclpy.ok():
            loop_start = time.perf_counter()

            state, images, oldest_age = self.obs.snapshot()
            if oldest_age > self.args.stale_timeout:
                self.get_logger().error(
                    f"stale observation ({oldest_age:.2f}s) — halting command stream"
                )
                self._chunk = None
                time.sleep(period)
                continue
            if self._infer_error is not None:
                raise self._infer_error

            if self._chunk is None or self._chunk_idx >= len(self._chunk):
                self._infer_async(state, images)
                time.sleep(period)
                continue
            elif self._chunk_idx == len(self._chunk) - self.args.infer_margin:
                self._infer_async(state, images)

            action = self._chunk[self._chunk_idx]
            self._chunk_idx += 1
            hand6 = self.gesture_interp.step(float(action[14]), float(action[15]))
            if not self.args.dry_run:
                self._push_arm_cmd(action[0:7], action[7:14])
                self._send_hand_cmd(hand6)

            steps += 1
            now = time.perf_counter()
            if now - last_rate_print >= 2.0:
                g = "grasp" if self.gesture_interp.gesture else "pinch"
                print(f"  {steps / (now - last_rate_print):.1f} Hz | chunk step {self._chunk_idx} "
                      f"| {g} {'TRIGGERED' if self.gesture_interp.triggered else 'ready'}")
                last_rate_print = time.perf_counter()
                steps = 0

            elapsed = time.perf_counter() - loop_start
            if (sleep := period - elapsed) > 0:
                time.sleep(sleep)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy-host", default="localhost")
    parser.add_argument("--policy-port", type=int, default=8000)
    parser.add_argument("--ws-host", default="0.0.0.0")
    parser.add_argument("--ws-port", type=int, default=5200,
                        help="arm WS port; arm_controller connects to ws://<host>:5200/ws/arm")
    parser.add_argument("--zenoh-endpoint", default="tcp/127.0.0.1:7447")
    parser.add_argument("--prompt", default="grasp can into bowl",
                        help="must match the training prompts: 'pinch pen into bowl' / 'grasp can into bowl'")
    parser.add_argument("--action-hz", type=float, default=60.0)
    parser.add_argument("--infer-margin", type=int, default=25)
    parser.add_argument("--stale-timeout", type=float, default=0.5)
    parser.add_argument("--gesture-hold-steps", type=int, default=10,
                        help="consecutive disagreeing predictions before switching gesture")
    parser.add_argument("--dry-run", action="store_true",
                        help="no arm WS server, no hand commands — observation + inference only")
    args = parser.parse_args()

    rclpy.init()
    node = PolicyNode(args)
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    if not args.dry_run:
        threading.Thread(target=node.serve_arm_ws, daemon=True, name="arm-ws-server").start()
        print(f"Arm WS server on ws://{args.ws_host}:{args.ws_port}/ws/arm — "
              f"start arm_controller.py with --ws-uri ws://<this-host>:{args.ws_port}/ws/arm")

    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
