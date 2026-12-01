"""Warm up the policy server's RTC inference path before a deployment.

The first RTC-guided inference compiles a second jit variant server-side
(backward pass through the denoiser, ~minutes), which blocks the server's
websocket event loop long enough to trip the default keepalive and kill
policy_node's connection. This script fires one dummy RTC request with
pings disabled and retries across reconnects until it returns, so the
compile happens before the robot starts moving.

Usage: python warmup_rtc.py [--prompt "task prompt"] [--port 8000]
"""
import argparse
import time

import numpy as np
import websockets.sync.client

from openpi_client import websocket_client_policy

_real_connect = websockets.sync.client.connect
websockets.sync.client.connect = lambda uri, **kw: _real_connect(uri, ping_interval=None, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="warmup")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    obs = {
        "state": np.zeros((20,), dtype=np.float32),
        "images": {
            cam: np.zeros((3, 224, 224), dtype=np.uint8)
            for cam in ("camera_head", "camera_left_wrist", "camera_right_wrist")
        },
        "prompt": args.prompt,
        "rtc_leftover": np.zeros((15, 20), dtype=np.float32),
        "rtc_delay": 1,
    }

    client = None
    for attempt in range(40):
        try:
            if client is None:
                client = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
            t0 = time.perf_counter()
            client.infer(obs)
            print(f"RTC path warm ({time.perf_counter() - t0:.1f}s, attempt {attempt + 1})")
            return
        except Exception as exc:
            print(f"warmup attempt {attempt + 1}: {type(exc).__name__} — retrying", flush=True)
            client = None
            time.sleep(20)
    raise SystemExit("warmup failed after 40 attempts")


if __name__ == "__main__":
    main()
