#!/usr/bin/env python3
"""Rotate wrist-camera frames in recorded H5 episodes by 270 deg clockwise.

One-off repair for episodes recorded before the camera publisher gained
per-stream rotation (2026-10-30): wrist frames were stored unrotated while
config/camera.yaml now applies rotation: 270 to both wrist cameras. This
rotates the stored JPEG frames so old episodes match new recordings.

Safety:
- Each episode is copied to a backup directory before being modified.
- Idempotent: a stream is only processed while its attrs still say
  width=848, height=480, encoding=jpeg; after rotation they read 480x848,
  so reruns skip already-fixed files. .trash/ directories are skipped.

Note: JPEG is lossy — frames are decoded, rotated (pixel-exact), and
re-encoded at quality 95, so there is one extra mild compression generation.

Usage:
  .venv/bin/python tools/rotate_wrist_frames.py [--dry-run]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np

SRC = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = SRC / "data" / "episodes"
DEFAULT_BACKUP = SRC / "data" / "episodes_backup_prerotate"

WRIST_STREAMS = ("camera_left_wrist", "camera_right_wrist")
EXPECTED_WIDTH, EXPECTED_HEIGHT = 848, 480
JPEG_QUALITY = 95


def fix_episode(path: Path, backup_root: Path, episodes_root: Path, dry_run: bool) -> str:
    with h5py.File(path, "r") as f:
        targets = [
            name for name in WRIST_STREAMS
            if name in f
            and f[name].attrs.get("encoding") == "jpeg"
            and f[name].attrs.get("width") == EXPECTED_WIDTH
            and f[name].attrs.get("height") == EXPECTED_HEIGHT
        ]
    if not targets:
        return "skip (already rotated or no wrist streams)"

    if dry_run:
        return f"would rotate {targets}"

    backup = backup_root / path.relative_to(episodes_root)
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, backup)

    with h5py.File(path, "r+") as f:
        for name in targets:
            dset = f[name]["data"]
            for i in range(len(dset)):
                img = cv2.imdecode(np.asarray(dset[i]), cv2.IMREAD_COLOR)
                if img is None:
                    raise RuntimeError(f"{path}:{name}[{i}] undecodable JPEG")
                rot = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
                ok, buf = cv2.imencode(".jpg", rot, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                if not ok:
                    raise RuntimeError(f"{path}:{name}[{i}] JPEG re-encode failed")
                dset[i] = np.frombuffer(buf, dtype=np.uint8)
            f[name].attrs["width"] = EXPECTED_HEIGHT
            f[name].attrs["height"] = EXPECTED_WIDTH
    return f"rotated {targets} (backup: {backup})"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--backup", type=Path, default=DEFAULT_BACKUP)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    episodes = sorted(
        p for p in args.root.rglob("*.h5") if ".trash" not in p.parts
    )
    print(f"{len(episodes)} episode(s) under {args.root}")
    n_fixed = 0
    for path in episodes:
        result = fix_episode(path, args.backup, args.root, args.dry_run)
        print(f"{path.name}: {result}")
        if result.startswith(("rotated", "would")):
            n_fixed += 1
    print(f"done: {n_fixed} fixed, {len(episodes) - n_fixed} skipped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
