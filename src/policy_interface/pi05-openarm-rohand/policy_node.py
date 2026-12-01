#!/usr/bin/env python3
"""π0.5 policy deployment node for OpenArm dual-arm + ROHand Lite (right hand).

Replaces the IK server + VR teleop path at deployment time:

- Observations:
  - /arm/left/joint_state, /arm/right/joint_state (rclpy JointState, 7+7 rad)
  - /roh/right/joint_state (rclpy JointState, 6 rad: thumb, index, middle,
    ring, pinky, thumb_root)
  - camera_head / camera_left_wrist / camera_right_wrist over the zenoh side
    channel (same envelope as the data collector: keys are the ROS topic paths
    without the leading slash, payload <QQHHB + encoding + frame)
- Inference: openpi_client WebsocketClientPolicy against a serve_policy.py
  server (config pi05_openarm_rohand). State is sent raw; normalization and
  224x224 resize happen server-side. Returns action chunks (horizon, 20).
- Commands:
  - arms: WebSocket server on /ws/arm broadcasting the exact JSON contract of
    the IK server ({type: arm_commands, left: [7 rad], right: [7 rad], ...}).
    arm_controller.py connects as a client and applies its own safety clamping
    and stream-timeout return-home.
  - hand: JointState position (rad) published to /roh/right/joint_command;
    roh_hand_node applies its safety gates (contact latch etc.).

Chunk execution is open-loop at --action-hz (60, matching the training
dataset's canonical fps). A background inference thread refills the chunk so
the policy call does not stall the command stream; the refill margin is picked
per call: --infer-margin when the next call reuses a cached subtask, and the
larger --infer-margin-fresh when it has to decode a fresh one (~0.45 s).

Subtask-stage servers (pi05_openarm_rohand_subtask_*): the server decodes the
subtask text on every call unless the request carries obs["subtask"]. This node
caches the last decoded subtask and re-sends it for --subtask-refresh-interval
seconds (default 1.0), so the server skips decoding in between and consecutive
chunks share one low-level condition. 0 = decode on every replan (old behavior).

Safety: if any observation stream goes stale (> --stale-timeout s) or the
policy call fails, arm command streaming stops — arm_controller's own stream
timeout then returns the arms home — and no further hand commands are sent.
Use --dry-run first: no arm WS server, no hand commands, timing printed only.

Requires: ROS2 sourced (rclpy, sensor_msgs), eclipse-zenoh, opencv-python,
numpy, websockets, and openpi_client (pip install -e <openpi>/packages/openpi-client).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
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

from subtask_cache import SubtaskCache, infer_with_subtask

# Topic contract — mirrors the hand-session YAML and the adaptors' QoS.
REALTIME_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)

STATE_TOPICS = {
    "left_arm": "/arm/left/joint_state",     # 7 rad
    "right_arm": "/arm/right/joint_state",   # 7 rad
    "right_hand": "/roh/right/joint_state",  # 6 rad
}
HAND_COMMAND_TOPIC = "/roh/right/joint_command"
CAMERA_KEYS = {
    "camera_head": "camera/head/image_raw",
    "camera_left_wrist": "camera/left_wrist/image_raw",
    "camera_right_wrist": "camera/right_wrist/image_raw",
}
ZENOH_ENVELOPE = "<QQHHB"  # ts_ns, seq, width, height, enc_len

STATE_DIM = 20  # L arm 7 + R arm 7 + R hand 6


class ObsCache:
    """Latest-message cache with arrival timestamps, shared by all subscribers."""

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
        """(state[20], images CHW uint8, oldest stream age in s).

        Raises RuntimeError if any stream is missing.
        """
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
    """Zenoh image envelope → CHW uint8 RGB (the policy's expected layout)."""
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
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))  # HWC → CHW


class PolicyNode(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("pi05_policy_node")
        self.args = args
        self.obs = ObsCache()

        for name, topic in STATE_TOPICS.items():
            self.create_subscription(
                JointState, topic,
                lambda msg, n=name: self.obs.put_state(n, np.asarray(msg.position, dtype=np.float64)),
                REALTIME_QOS,
            )
        self._hand_pub = self.create_publisher(JointState, HAND_COMMAND_TOPIC, REALTIME_QOS)

        # Camera frames over the zenoh side channel (rclpy is too slow for images).
        conf = zenoh.Config()
        conf.insert_json5("connect/endpoints", json.dumps([args.zenoh_endpoint]))
        self._zenoh = zenoh.open(conf)
        for name, key in CAMERA_KEYS.items():
            self._zenoh.declare_subscriber(key, self._make_camera_handler(name))

        self._policy = websocket_client_policy.WebsocketClientPolicy(
            host=args.policy_host, port=args.policy_port
        )

        # Latest arm command broadcast to connected arm_controller clients.
        self._arm_cmd_lock = threading.Lock()
        self._arm_cmd: dict | None = None
        self._ws_clients: set = set()

        # Async inference: at most one call in flight.
        self._infer_lock = threading.Lock()
        self._chunk: np.ndarray | None = None
        self._chunk_idx = 0
        self._infer_busy = False
        self._infer_error: Exception | None = None
        self._last_infer_s = 0.2  # RTC delay estimate until the first call measures it

        # Subtask cache ("1 s refresh"): only inference threads touch it, and at
        # most one inference is in flight at a time (guarded by _infer_busy).
        self._subtask_cache = SubtaskCache(
            args.subtask_refresh_interval, log=self.get_logger().info
        )

        # Per-trial obs/chunk dump for post-hoc failure analysis (off by default).
        self._dump_dir = None
        self._dump_count = 0
        if args.dump_dir:
            self._dump_dir = pathlib.Path(args.dump_dir) / time.strftime("%Y%m%d_%H%M%S")
            self._dump_dir.mkdir(parents=True, exist_ok=True)
            self.get_logger().info(f"dumping obs+chunks to {self._dump_dir}")

        self.get_logger().info(
            f"policy={args.policy_host}:{args.policy_port} prompt={args.prompt!r} "
            f"dry_run={args.dry_run} subtask_refresh_interval={args.subtask_refresh_interval}"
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
        """Blocking WS server (run in a daemon thread); arm_controller connects here."""

        def on_connect(ws) -> None:
            self._ws_clients.add(ws)
            self.get_logger().info(f"arm_controller connected ({ws.remote_address})")
            try:
                for _ in ws:
                    pass  # arm_controller never sends; just detect close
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
                # Hand session: no gripper motors — fields kept for protocol
                # compatibility, ignored by arm_controller when disabled.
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

    def _dump(self, state: np.ndarray, images: dict[str, np.ndarray], chunk: np.ndarray,
              delay: int, infer_s: float, subtask: str | None, subtask_source: str) -> None:
        try:
            i = self._dump_count
            self._dump_count += 1
            np.savez(self._dump_dir / f"call_{i:04d}.npz", state=state, chunk=chunk,
                     delay=delay, infer_s=infer_s, prompt=self.args.prompt,
                     subtask="" if subtask is None else subtask, subtask_source=subtask_source)
            if i < 3:  # images only for the first calls (mode-initiation analysis)
                for name, img_chw in images.items():
                    bgr = cv2.cvtColor(img_chw.transpose(1, 2, 0), cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(self._dump_dir / f"call_{i:04d}_{name}.png"), bgr)
        except Exception as exc:
            self.get_logger().error(f"obs/chunk dump failed: {exc}")

    def _infer_async(self, state: np.ndarray, images: dict[str, np.ndarray]) -> None:
        with self._infer_lock:
            if self._infer_busy:
                return
            self._infer_busy = True

        # RTC (real-time chunking) snapshot: the unexecuted tail of the current
        # chunk and this call's chunk index. The server guides the new chunk's
        # prefix toward the leftover, so the swap is continuous by construction.
        old_chunk = self._chunk
        call_idx = self._chunk_idx
        leftover = old_chunk[call_idx:] if old_chunk is not None and call_idx < len(old_chunk) else None
        delay = 0
        if leftover is not None:
            delay = max(1, min(int(np.ceil(self._last_infer_s * self.args.action_hz)), len(leftover) - 1))

        def work() -> None:
            t0 = time.perf_counter()
            try:
                obs = {"state": state, "images": images, "prompt": self.args.prompt}
                if leftover is not None:
                    obs["rtc_leftover"] = np.asarray(leftover, dtype=np.float32)
                    obs["rtc_delay"] = delay
                result, subtask_text, subtask_source = infer_with_subtask(
                    self._policy, obs, self._subtask_cache
                )
                chunk = np.asarray(result["actions"], dtype=np.float32)
                if chunk.ndim != 2 or chunk.shape[1] != STATE_DIM:
                    raise RuntimeError(f"policy returned actions with shape {chunk.shape}")
                infer_s = time.perf_counter() - t0
                if self._dump_dir is not None:
                    self._dump(state, images, chunk, delay, infer_s, subtask_text, subtask_source)
                if leftover is not None and self._chunk is old_chunk:
                    # Steps of the old chunk executed while this call was in
                    # flight; the new chunk's first `consumed` steps replicate
                    # them (weight-1 guidance), so adopt the new chunk past them.
                    consumed = min(self._chunk_idx - call_idx, len(chunk) - 1)
                    jump = float(np.max(np.abs(chunk[consumed] - old_chunk[min(self._chunk_idx, len(old_chunk) - 1), :14])))
                    self._chunk = chunk[consumed:]
                    self._chunk_idx = 0
                    self.get_logger().info(
                        f"infer {1e3 * infer_s:.0f} ms, chunk {chunk.shape[0]} steps, "
                        f"rtc consumed {consumed}, boundary jump {jump:.3f} rad",
                        throttle_duration_sec=2.0,
                    )
                else:
                    self._chunk = chunk
                    self._chunk_idx = 0
                    self.get_logger().info(
                        f"infer {1e3 * infer_s:.0f} ms, chunk {chunk.shape[0]} steps",
                        throttle_duration_sec=2.0,
                    )
                self._last_infer_s = infer_s
                self._infer_error = None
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
                # Stop commanding: arm_controller's stream timeout takes the
                # arms home; the hand holds its last position.
                self.get_logger().error(
                    f"stale observation ({oldest_age:.2f}s) — halting command stream"
                )
                self._chunk = None
                time.sleep(period)
                continue
            if self._infer_error is not None:
                raise self._infer_error

            if self._chunk is None or self._chunk_idx >= len(self._chunk):
                # No actions left: kick off inference (no-op if one is already
                # in flight) and hold position until the next chunk lands.
                self._infer_async(state, images)
                time.sleep(period)
                continue

            # Refill trigger. A call that decodes a fresh subtask takes ~0.45 s
            # (median; p90 0.53 s) against ~0.28 s for a cached-subtask call, so
            # it needs the longer margin. `>=` instead of `==`: the margin can
            # change between two steps of the same chunk, and a strict equality
            # would then never match and the chunk would run dry.
            margin = (
                self.args.infer_margin_fresh
                if self._subtask_cache.will_decode(time.monotonic())
                else self.args.infer_margin
            )
            margin = min(margin, len(self._chunk) - 1)  # always execute >= 1 step
            if self._chunk_idx >= len(self._chunk) - margin:
                self._infer_async(state, images)  # refill in the background

            action = self._chunk[self._chunk_idx]
            self._chunk_idx += 1
            if not self.args.dry_run:
                self._push_arm_cmd(action[0:7], action[7:14])
                self._send_hand_cmd(action[14:20])

            steps += 1
            now = time.perf_counter()
            if now - last_rate_print >= 2.0:
                print(f"  {steps / (now - last_rate_print):.1f} Hz | chunk step {self._chunk_idx}")
                last_rate_print = now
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
    parser.add_argument("--prompt", help="task prompt sent with every inference request")
    parser.add_argument("--action-hz", type=float, default=60.0,
                        help="chunk execution rate; training data was recorded at 60 fps")
    parser.add_argument("--infer-margin", type=int, default=15,
                        help="refill the action chunk when this many steps remain (cached-subtask "
                             "route, ~0.28 s per call; deploy_all_rtc.sh passes 20 = 333 ms at 60 Hz)")
    parser.add_argument("--infer-margin-fresh", type=int, default=30,
                        help="refill margin used when the next call will decode a fresh subtask "
                             "(slow route, ~0.45-0.53 s; the leftover chunk should cover the "
                             "latency, so 30 steps = 500 ms at 60 Hz). Also applies to "
                             "servers without a subtask stage, whose cache never fills")
    parser.add_argument("--stale-timeout", type=float, default=0.5,
                        help="halt command streaming if any observation is older than this (s)")
    parser.add_argument("--dry-run", action="store_true",
                        help="no arm/hand commands — observation + inference timing only; "
                             "the WS server still runs so arm_controller can connect and "
                             "publish joint states (its stream timeout holds the arms at home)")
    parser.add_argument("--dump-dir", default=None,
                        help="if set, dump every inference's state+chunk (call_XXXX.npz) and "
                             "the first 3 calls' camera images (png) into <dir>/<timestamp>/")
    parser.add_argument("--subtask-refresh-interval", type=float, default=1.0,
                        help="reuse the last decoded subtask for this many seconds, then let the "
                             "server decode again (subtask-stage policy servers only); "
                             "0 = decode on every replan (old behavior)")
    args = parser.parse_args()
    if not args.prompt:
        parser.error("no task prompt given")

    rclpy.init()
    node = PolicyNode(args)
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    # Serve the arm WS in dry-run too: arm_controller only publishes
    # /arm/*/joint_state after connecting, so without this the node could
    # never see arm states. Dry-run still never pushes commands, so a
    # connected arm_controller's stream timeout holds the arms at home.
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
