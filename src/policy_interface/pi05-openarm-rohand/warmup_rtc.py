"""Warm up all policy server JIT inference paths before a deployment.

The JAX policy server compiles separate JIT variants for:
  1. startup / empty-buffer without RTC, fresh subtask decode
  2. empty-buffer without RTC, cached (forced) subtask
  3. RTC-guided refill, fresh subtask decode (periodic refresh)
  4. RTC-guided refill, cached (forced) subtask

Each first compile can block the server's websocket event loop for 25-50 s,
tripping keepalive pings or arm_controller's 0.5 s stream timeout if it happens
during a live rollout. This script warms all four variants upfront, retrying
across reconnects while skipping variants that already succeeded.

Usage: python warmup_rtc.py [--prompt "task prompt"] [--port 8000]
"""
import argparse
import time

import numpy as np

from openpi_client import websocket_client_policy


def build_warmup_cases(prompt: str) -> list[tuple[str, dict]]:
    base = {
        "state": np.zeros((20,), dtype=np.float32),
        "images": {
            cam: np.zeros((3, 224, 224), dtype=np.uint8)
            for cam in ("camera_head", "camera_left_wrist", "camera_right_wrist")
        },
        "prompt": prompt,
    }
    rtc = {
        "rtc_leftover": np.zeros((15, 20), dtype=np.float32),
        "rtc_delay": 1,
    }
    return [
        ("startup (no RTC, fresh subtask)", dict(base)),
        ("empty-refill (no RTC, cached subtask)", {**base, "subtask": "warmup"}),
        ("RTC refill (fresh subtask)", {**base, **rtc}),
        ("RTC refill (cached subtask)", {**base, **rtc, "subtask": "warmup"}),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="warmup")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    cases = build_warmup_cases(args.prompt)
    done: set[str] = set()
    client = None
    t_all = time.perf_counter()

    for attempt in range(40):
        try:
            if client is None:
                client = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
            for label, obs in cases:
                if label in done:
                    continue
                t0 = time.perf_counter()
                client.infer(obs)
                dt = time.perf_counter() - t0
                done.add(label)
                print(f"  warmed [{len(done)}/{len(cases)}] {label}: {dt:.1f}s", flush=True)
            print(f"All {len(cases)} policy paths warm ({time.perf_counter() - t_all:.1f}s total, attempt {attempt + 1})")
            return
        except Exception as exc:
            print(f"warmup attempt {attempt + 1}: {type(exc).__name__} ({len(done)}/{len(cases)} done) — retrying", flush=True)
            client = None
            time.sleep(10)
    raise SystemExit("warmup failed after 40 attempts")


if __name__ == "__main__":
    main()
