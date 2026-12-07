# π0.5 Deployment Runbook — OpenArm + ROHand Lite

Quick command sheet for deploying the fine-tuned `pi05_openarm_rohand*` policies
on the real robot. Full design notes are in [README.md](README.md).

Paths are relative to `/home/intern`. The policy server runs on the **same
machine** as everything else, so `--policy-host localhost` (the default) is
correct everywhere; if you ever move the server to a remote GPU box, substitute
its IP instead.

Do **not** run `robot_interface/run_global_config.sh` during deployment — it
starts the teleop IK adaptor, which collides with the policy node on WS port
5200.

## Subtask model (pi05_openarm_rohand_subtask_mix300)

`serve.sh` menu entry 1 serves the subtask-stage checkpoint
(`~/models/pi0.5_dex_hand/lora_subtask_mix300/9999`). Deployment is the same as
below — the node sends only `state`/`images`/`prompt`, the server generates the
subtask autonomously before the action chunk. Watch the policy node's
`subtask -> '...'` log lines: they print whenever the generated subtask changes
and are the ground truth for which stage the policy thinks it is in. If the
subtasks look wrong, stop there — do not proceed to a live run.

## Standard flow

### 0. Prep (once per session)

```bash
sudo airspeed-canonical/src/robot_interface/openarm/roh-hand-ros2-adaptor/launch/setup_can.sh
source /opt/ros/humble/setup.bash
```

### 1. Policy server

```bash
cd airspeed-canonical/src/policy_interface/pi05-openarm-rohand
bash serve.sh        # menu of model + checkpoint; 'bash serve.sh N' skips the menu
```

To add a checkpoint, append a `name|config|dir` line to `MODELS` in
`serve.sh`. The config's `repo_id` must match the dataset the checkpoint's
norm stats were computed for — see `pi05_openarm_rohand*` configs in
`openpi/src/openpi/training/config.py`.

### 2. Everything else

```bash
bash deploy_all_rtc.sh             # live — asks for the task prompt first (required)
bash deploy_all_rtc.sh --dry-run   # observation + inference timing only
```

This is the single-terminal variant: it warms up the server's RTC jit variant
first (`warmup_rtc.py` — the first RTC call compiles for minutes and would
otherwise drop the policy node's connection), starts cameras + roh driver,
brings up `policy_node.py` with `--infer-margin 30` (RTC inference is ~300 ms;
the default margin 25 is ~400 ms at 60 Hz), waits for its arm WS (port
5200), and finally starts `arm_controller.py` — **the arms move to home at
that point, keep clear**. Every inference's state+chunk and the first calls'
camera images are dumped to `dumps/<timestamp>/`.

The policy node sends `rtc_*` keys whenever a leftover chunk exists; an old
server ignores them (plain hard-swap behavior). Watch the per-refill
`boundary jump ... rad` log line — it should be clearly lower than with a
hard swap.

Ctrl+C (or q+Enter) opens the hand (all-zeros to `/roh/right/joint_command`
while the driver is still up), then stops everything it started; the arms
return home via arm_controller's stream timeout. Full output of the quiet
services lands in `logs/`.

### Split-terminal variant: deploy.sh + arm_controller

```bash
bash deploy.sh [--dry-run]   # RTC warmup + cameras + roh driver + policy node (foreground)
```

Identical pipeline to `deploy_all_rtc.sh` (same `warmup_rtc.py` step,
`--infer-margin 30`, dumps) — the only difference is terminal layout: the arm
controller is **not** started here, run it in its own terminal when ready
(manual steps section, last block). Ctrl+C stops cameras, hand driver and the
policy node; the hand holds its last pose (open it manually before the driver
exits if needed). Use this when you want the arm controller's startup (arms
move to home) decoupled from the rest of the stack.

## Manual per-terminal steps (debugging reference)

The all-in-one script above is the normal flow; run these by hand only to
isolate a failure.

```bash
# Cameras — needs the project venv: plain python3 fails with
# "RealSenseCamera not available" (draccus et al. missing outside the venv).
cd airspeed-canonical/src/sensor_interface/camera-stream-adaptor
source /opt/ros/humble/setup.bash
source /home/intern/airspeed-canonical/.venv/bin/activate
python3 camera_publisher.py

# ROHand driver — use start.sh, NOT start_roh_stack.sh (the stack script also
# starts the VR→hand controller, which would fight the policy for
# /roh/right/joint_command).
cd airspeed-canonical
source /opt/ros/humble/setup.bash
src/robot_interface/openarm/roh-hand-ros2-adaptor/launch/start.sh

# Policy node — dry run first. Runs in the project venv (ROS humble needs
# Python 3.10 and openpi-client is installed there; do NOT use the openpi
# venv, it's a newer Python and has no rclpy). --prompt is required and must
# match the checkpoint's task.
cd airspeed-canonical/src/policy_interface/pi05-openarm-rohand
source /opt/ros/humble/setup.bash
source /home/intern/airspeed-canonical/.venv/bin/activate
python policy_node.py --dry-run --policy-host localhost --prompt "put can into bowl"

# when observations + inference timing look good:
python policy_node.py --policy-host localhost --prompt "put can into bowl" --infer-margin 30

# Arm controller — only after the live policy node is up. Also starts
# publishing /arm/*/joint_state (the policy node's arm obs source), so even a
# dry run needs it connected; in dry-run the node pushes no commands and
# arm_controller's stream timeout holds the arms at home.
cd airspeed-canonical/src/robot_interface/openarm/openarm-control-ros2-adaptor
source /opt/ros/humble/setup.bash
source /home/intern/airspeed-canonical/.venv/bin/activate
python arm_controller.py --ws-uri ws://localhost:5200/ws/arm
```

First live run: keep a hand near the estop.

## Stopping

- **Ctrl+C the policy node** — the arms stop receiving commands and
  `arm_controller.py` returns them to home automatically (stream timeout,
  `return_home_seconds` ≈ 3 s). The hand holds its last pose.
- If the hand should release, send an open command or restart the roh driver;
  stopping the driver leaves the hand where it was.
- **Ctrl+C `arm_controller.py`** (last resort) — cleanup moves home, disables
  torque, and disconnects, even on a second Ctrl+C mid-cleanup.