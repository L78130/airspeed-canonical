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
dataset's canonical fps). A background inference thread refills the chunk when
--infer-margin steps remain so the ~0.1-0.3 s policy call does not stall the
command stream.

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
from http import HTTPStatus
import json
import pathlib
import subprocess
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

from subtask_cache import SOURCE_FRESH, SubtaskCache, infer_with_subtask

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

    def snapshot(self, *, copy_images=True) -> tuple[np.ndarray, dict[str, np.ndarray], float]:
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
            images = {k: v.copy() if copy_images else v for k, v in self._images.items()}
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


def git_revision(path: pathlib.Path) -> dict[str, str | bool | None]:
    """HEAD commit and dirty flag of the repo containing `path` (never raises)."""
    try:
        head = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip() or None
        rc = subprocess.run(
            ["git", "-C", str(path), "diff", "--quiet"],
            capture_output=True, timeout=5,
        ).returncode
        dirty: bool | None = None
        if rc in (0, 1):
            dirty = rc == 1
        return {"head": head, "dirty": dirty}
    except Exception:
        return {"head": None, "dirty": None}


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
        self._ws_server = None

        # Async inference: at most one call in flight.
        self._infer_lock = threading.Lock()
        self._chunk: np.ndarray | None = None
        self._chunk_idx = 0
        self._infer_busy = False
        self._infer_error: Exception | None = None
        self._last_infer_s = 0.2  # RTC delay estimate until the first call measures it

        # Chunk-swap / command-gap telemetry; only written when dumping.
        self._chunk_seq = 0
        self._last_cmd_t: float | None = None
        self._last_cmd_chunk_id = -1
        self._last_cmd_action_idx = -1
        self._in_gap = False
        self._gap_start_t: float | None = None

        # Subtask cache ("1 s refresh"): only inference threads touch it, and at
        # most one inference is in flight at a time (guarded by _infer_busy).
        self._subtask_cache = SubtaskCache(
            args.subtask_refresh_interval, log=self.get_logger().info
        )

        # Per-trial obs/chunk dump for post-hoc failure analysis (off by default).
        self._dump_dir = None
        self._dump_count = 0
        self._run_meta: dict | None = None
        if args.dump_dir:
            self._dump_dir = pathlib.Path(args.dump_dir) / time.strftime("%Y%m%d_%H%M%S")
            self._dump_dir.mkdir(parents=True, exist_ok=True)
            self._run_meta = self._build_run_meta(args)
            self._write_run_meta()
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

        def process_request(conn, request):
            path = getattr(request, "path", "")
            if path != "/ws/arm":
                return conn.respond(
                    HTTPStatus.NOT_FOUND,
                    f"Only /ws/arm is served here (got {path})\n",
                )
            return None

        def on_connect(ws) -> None:
            self._ws_clients.add(ws)
            self.get_logger().info(f"arm_controller connected ({ws.remote_address})")
            try:
                for _ in ws:
                    pass  # arm_controller never sends; just detect close
            finally:
                self._ws_clients.discard(ws)
                self.get_logger().info("arm_controller disconnected")

        with ws_serve(
            on_connect,
            self.args.ws_host,
            self.args.ws_port,
            process_request=process_request,
        ) as server:
            self._ws_server = server
            try:
                server.serve_forever()
            finally:
                self._ws_server = None

    def destroy_node(self) -> None:
        for ws in list(getattr(self, "_ws_clients", ())):
            try:
                ws.close()
            except Exception:
                pass
        ws_server = getattr(self, "_ws_server", None)
        if ws_server is not None:
            try:
                ws_server.shutdown()
            except Exception:
                pass
        zenoh_sess = getattr(self, "_zenoh", None)
        if zenoh_sess is not None:
            self._zenoh = None
            try:
                zenoh_sess.close()
            except Exception:
                pass
        try:
            super().destroy_node()
        except Exception:
            pass

    def _push_arm_cmd(self, left7: np.ndarray, right7: np.ndarray) -> bool:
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
        sent = False
        for ws in clients:
            try:
                ws.send(data)
                sent = True
            except Exception:
                self._ws_clients.discard(ws)
        return sent

    # ------------------------------------------------------------------ hand

    def _send_hand_cmd(self, hand6: np.ndarray) -> None:
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.position = [float(v) for v in hand6]
        self._hand_pub.publish(msg)

    # --------------------------------------------------------------- policy

    def _build_run_meta(self, args: argparse.Namespace) -> dict:
        meta: dict = {
            "infer_margin": args.infer_margin,
            "action_hz": args.action_hz,
            "args": vars(args),
            "policy_host": args.policy_host,
            "policy_port": args.policy_port,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "git": git_revision(pathlib.Path(__file__).resolve().parent),
        }
        get_metadata = getattr(self._policy, "get_server_metadata", None)
        if get_metadata is not None:
            try:
                meta["server_metadata"] = get_metadata()
            except Exception as exc:
                self.get_logger().error(f"get_server_metadata failed: {exc}")
        return meta

    def _write_run_meta(self) -> None:
        try:
            (self._dump_dir / "run_meta.json").write_text(
                json.dumps(self._run_meta, indent=2, default=str)
            )
        except Exception as exc:
            self.get_logger().error(f"run_meta.json write failed: {exc}")

    def _note_first_infer(self, infer_s: float) -> None:
        """After the first successful call, flag a skipped JIT warmup (> 1 s)."""
        if self._run_meta is None or "first_infer_s" in self._run_meta:
            return
        self._run_meta["first_infer_s"] = infer_s
        self._run_meta["warmup_suspected_skip"] = infer_s > 1.0
        self._write_run_meta()

    def _log_gap(self, record: dict) -> None:
        try:
            with open(self._dump_dir / "gaps.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")
        except Exception as exc:
            self.get_logger().error(f"gap log write failed: {exc}")

    def _note_gap(self, reason: str) -> None:
        """First command-less iteration after a run of commands opens a gap."""
        if self._dump_dir is None or self._in_gap or self._last_cmd_t is None:
            return
        self._in_gap = True
        self._gap_start_t = time.monotonic()
        self._log_gap({
            "event": "gap_start", "t": self._gap_start_t, "last_cmd_t": self._last_cmd_t,
            "last_chunk_id": self._last_cmd_chunk_id,
            "last_action_idx": self._last_cmd_action_idx, "reason": reason,
        })

    def _dump(self, state: np.ndarray, images: dict[str, np.ndarray], chunk: np.ndarray,
              delay: int, infer_s: float, subtask: str | None, subtask_source: str,
              sched: dict) -> None:
        try:
            i = self._dump_count
            self._dump_count += 1
            server_infer_ms = float(sched.get("server_infer_ms", np.nan))
            # A fresh-subtask call is one jitted server call = subtask decode +
            # action denoise, indistinguishable; a cached call is denoise-only.
            # So decode cost per run is inferable by comparing the two.
            if np.isnan(server_infer_ms):
                subtask_decode_s = np.nan
            elif subtask_source == SOURCE_FRESH:
                subtask_decode_s = server_infer_ms / 1000.0
            else:
                subtask_decode_s = 0.0
            np.savez(self._dump_dir / f"call_{i:04d}.npz", state=state, chunk=chunk,
                     delay=delay, infer_s=infer_s, prompt=self.args.prompt,
                     subtask="" if subtask is None else subtask, subtask_source=subtask_source,
                     server_infer_ms=np.float64(server_infer_ms),
                     subtask_decode_s=np.float64(subtask_decode_s),
                     reason=sched["reason"],
                     actions_remaining=np.int64(sched["actions_remaining"]),
                     old_chunk_id=np.int64(sched["old_chunk_id"]),
                     new_chunk_id=np.int64(sched["new_chunk_id"]),
                     rtc_consumed=np.int64(sched["rtc_consumed"]),
                     t_obs=sched["t_obs"], t_request_start=sched["t_request_start"],
                     t_response_ready=sched["t_response_ready"],
                     t_chunk_activated=sched["t_chunk_activated"])
            if i < 3 or subtask_source == SOURCE_FRESH:
                # images for the first calls (mode-initiation analysis) plus
                # the observation of every fresh subtask decode
                for name, img_chw in images.items():
                    bgr = cv2.cvtColor(img_chw.transpose(1, 2, 0), cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(self._dump_dir / f"call_{i:04d}_{name}.png"), bgr)
        except Exception as exc:
            self.get_logger().error(f"obs/chunk dump failed: {exc}")

    def _refill_due(self, remaining_actions: int) -> bool:
        margin = (
            self.args.infer_margin_fresh
            if self._subtask_cache.will_decode(time.monotonic())
            else self.args.infer_margin
        )
        if self._chunk is not None:
            margin = min(margin, len(self._chunk) - 1)
        return remaining_actions <= margin

    def _infer_policy(self, obs: dict, remaining_actions: int):
        return infer_with_subtask(self._policy, obs, self._subtask_cache)

    def _accept_policy_result(self):
        return True

    def _install_policy_chunk(self, chunk):
        with self._infer_lock:
            if not self._accept_policy_result():
                return False
            self._chunk = chunk
            self._chunk_idx = 0
            self._chunk_seq += 1
            return True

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
        remaining_actions = len(leftover) if leftover is not None else 0
        delay = 0
        if leftover is not None:
            delay = max(1, min(int(np.ceil(self._last_infer_s * self.args.action_hz)), len(leftover) - 1))

        # Scheduling record for the dump: why this request was made and what is
        # left of the chunk it replaces (only when dumping).
        sched: dict | None = None
        if self._dump_dir is not None:
            if self._chunk is None:
                reason = "startup"
            elif self._chunk_idx >= len(self._chunk):
                reason = "empty"
            else:
                reason = "refill"
            sched = {
                "t_obs": time.monotonic(),
                "reason": reason,
                "actions_remaining": 0 if self._chunk is None else len(self._chunk) - self._chunk_idx,
                "old_chunk_id": self._chunk_seq if self._chunk is not None else -1,
            }

        def work() -> None:
            t0 = time.perf_counter()
            t_request_start = time.monotonic() if sched is not None else 0.0
            try:
                obs = {"state": state, "images": images, "prompt": self.args.prompt}
                if leftover is not None:
                    obs["rtc_leftover"] = np.asarray(leftover, dtype=np.float32)
                    obs["rtc_delay"] = delay
                result, subtask_text, subtask_source = self._infer_policy(obs, remaining_actions)
                if not self._accept_policy_result():
                    return
                try:
                    server_infer_ms = float(result.get("policy_timing")["infer_ms"])
                except (TypeError, KeyError, IndexError, ValueError):
                    server_infer_ms = float("nan")  # older server: no timing field
                chunk = np.asarray(result["actions"], dtype=np.float32)
                if chunk.ndim != 2 or chunk.shape[1] != STATE_DIM:
                    raise RuntimeError(f"policy returned actions with shape {chunk.shape}")
                infer_s = time.perf_counter() - t0
                t_response_ready = time.monotonic() if sched is not None else 0.0
                rtc_consumed = 0
                if leftover is not None and self._chunk is old_chunk:
                    # Steps of the old chunk executed while this call was in
                    # flight; the new chunk's first `consumed` steps replicate
                    # them (weight-1 guidance), so adopt the new chunk past them.
                    rtc_consumed = min(self._chunk_idx - call_idx, len(chunk) - 1)
                    jump = float(np.max(np.abs(chunk[rtc_consumed, :14] - old_chunk[min(self._chunk_idx, len(old_chunk) - 1), :14])))
                    if not self._install_policy_chunk(chunk[rtc_consumed:]):
                        return
                    t_chunk_activated = time.monotonic() if sched is not None else 0.0
                    self.get_logger().info(
                        f"infer {1e3 * infer_s:.0f} ms, chunk {chunk.shape[0]} steps, "
                        f"rtc consumed {rtc_consumed}, boundary jump {jump:.3f} rad",
                        throttle_duration_sec=2.0,
                    )
                else:
                    if not self._install_policy_chunk(chunk):
                        return
                    t_chunk_activated = time.monotonic() if sched is not None else 0.0
                    self.get_logger().info(
                        f"infer {1e3 * infer_s:.0f} ms, chunk {chunk.shape[0]} steps",
                        throttle_duration_sec=2.0,
                    )
                self._last_infer_s = infer_s
                self._infer_error = None
                if sched is not None:
                    sched.update(
                        t_request_start=t_request_start,
                        t_response_ready=t_response_ready,
                        t_chunk_activated=t_chunk_activated,
                        rtc_consumed=rtc_consumed,
                        new_chunk_id=self._chunk_seq,
                        server_infer_ms=server_infer_ms,
                    )
                    self._dump(state, images, chunk, delay, infer_s, subtask_text,
                               subtask_source, sched)
                    self._note_first_infer(infer_s)
            except Exception as exc:
                self._infer_error = exc
                self.get_logger().error(f"policy inference failed: {exc}")
            finally:
                with self._infer_lock:
                    self._infer_busy = False

        threading.Thread(target=work, daemon=True, name="policy-infer").start()

    # ----------------------------------------------------------------- loop

    def _observation(self):
        return self.obs.snapshot()

    def _should_stop(self):
        return False

    def _override_step(self, state, images, oldest_age):
        return False

    def _send_step(self, action, state, images, oldest_age):
        if self.args.dry_run:
            return False
        self._push_arm_cmd(action[:7], action[7:14])
        self._send_hand_cmd(action[14:20])
        return True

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
        while rclpy.ok() and not self._should_stop():
            loop_start = time.perf_counter()

            state, images, oldest_age = self._observation()
            if self._override_step(state, images, oldest_age):
                if (sleep := period - (time.perf_counter() - loop_start)) > 0:
                    time.sleep(sleep)
                continue
            if oldest_age > self.args.stale_timeout:
                # Stop commanding: arm_controller's stream timeout takes the
                # arms home; the hand holds its last position.
                self.get_logger().error(
                    f"stale observation ({oldest_age:.2f}s) — halting command stream"
                )
                self._chunk = None
                self._note_gap("stale_obs")
                time.sleep(period)
                continue
            if self._infer_error is not None:
                raise self._infer_error

            if self._chunk is None or self._chunk_idx >= len(self._chunk):
                # No actions left: kick off inference (no-op if one is already
                # in flight) and hold position until the next chunk lands.
                self._note_gap("empty")
                self._infer_async(state, images)
                time.sleep(period)
                continue
            elif self._refill_due(len(self._chunk) - self._chunk_idx):
                self._infer_async(state, images)  # refill in the background

            action = self._chunk[self._chunk_idx]
            self._chunk_idx += 1
            if self._send_step(action, state, images, oldest_age):
                if self._dump_dir is not None:
                    t_cmd = time.monotonic()
                    if self._in_gap:
                        self._log_gap({"event": "gap_end", "t": t_cmd,
                                       "duration_s": t_cmd - self._gap_start_t})
                        self._in_gap = False
                        self._gap_start_t = None
                    self._last_cmd_t = t_cmd
                    self._last_cmd_chunk_id = self._chunk_seq
                    self._last_cmd_action_idx = self._chunk_idx - 1

            steps += 1
            now = time.perf_counter()
            if now - last_rate_print >= 2.0:
                print(f"  {steps / (now - last_rate_print):.1f} Hz | chunk step {self._chunk_idx}")
                last_rate_print = now
                steps = 0

            elapsed = time.perf_counter() - loop_start
            if (sleep := period - elapsed) > 0:
                time.sleep(sleep)


def main(node_class=PolicyNode, *, configure_parser=None) -> None:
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
    parser.add_argument("--infer-margin", type=int, default=25,
                        help="refill the action chunk when this many steps remain")
    parser.add_argument("--infer-margin-fresh", type=int, default=30,
                        help="refill earlier when the next call must decode a fresh subtask")
    parser.add_argument("--stale-timeout", type=float, default=0.5,
                        help="halt command streaming if any observation is older than this (s)")
    parser.add_argument("--dry-run", action="store_true",
                        help="no arm/hand commands — observation + inference timing only; "
                             "the WS server still runs so arm_controller can connect and "
                             "publish joint states (its stream timeout holds the arms at home)")
    parser.add_argument("--dump-dir", default=None,
                        help="if set, dump every inference's state+chunk (call_XXXX.npz, with "
                             "chunk-refill timing) and camera images (png) of the first 3 calls "
                             "and of every fresh subtask decode into <dir>/<timestamp>/; also "
                             "writes run_meta.json (launch args, git revision, server metadata, "
                             "first-infer/warmup flag) and gaps.jsonl (command-stream gaps)")
    parser.add_argument("--subtask-refresh-interval", type=float, default=1.0,
                        help="reuse the last decoded subtask for this many seconds, then let the "
                             "server decode again (subtask-stage policy servers only); "
                             "0 = decode on every replan (old behavior)")
    if configure_parser is not None:
        configure_parser(parser)
    args = parser.parse_args()
    if not args.prompt:
        parser.error("no task prompt given")

    rclpy.init()
    node = node_class(args)

    def _spin() -> None:
        try:
            rclpy.spin(node)
        except Exception:
            pass  # expected when rclpy.shutdown() interrupts spin on exit

    spin_thread = threading.Thread(target=_spin, daemon=True)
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
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass
        spin_thread.join(timeout=1.5)
        node.destroy_node()


if __name__ == "__main__":
    main()
