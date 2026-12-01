# π0.5 Deployment Runbook — OpenArm + ROHand Lite

Quick command sheet for deploying the fine-tuned `pi05_openarm_rohand` policy
on the real robot. Full design notes are in [README.md](README.md).
Checkpoint is picked interactively by `serve.sh` (step 1).

**RTC variant:** `bash deploy_all_rtc.sh [--dry-run]` — same all-in-one flow
for an RTC-capable policy server (OpenPI with the 2026-11-10 `sample_actions`
`rtc_*` kwargs). Differences: it runs `warmup_rtc.py` first (the server's
first RTC call compiles a jit variant for minutes and would otherwise drop
the policy node's connection), and starts `policy_node.py` with
`--infer-margin 20` (RTC inference is ~300 ms; the code default margin 15 is
only 250 ms at 60 Hz). That pairs with the default `--infer-margin-fresh 30`
(no flag needed): the node picks the refill margin per call — 20 steps on the
cached-subtask route (280 ms median, 17 steps) and 30 steps (500 ms) when the
next call has to decode a fresh subtask (455 ms median, 27 steps, p90 531 ms).
The static margin 20 (333 ms) is shorter than that decode, so the fresh route
used to let the chunk run dry and froze the stream ~120 ms once per refresh;
30 steps of buffer covers it. The policy node sends `rtc_*` keys whenever a
leftover chunk exists; an old server ignores them (plain hard-swap behavior).
Watch the per-refill `boundary jump ... rad` log line — it should be clearly
lower than with the plain script.

**All-in-one:** `bash deploy_all.sh [--dry-run]` is the single-terminal
variant: it asks for the task prompt first (required — empty input aborts),
then starts cameras + roh driver, brings up the policy node, waits for its
arm WS (port 5200), and finally starts `arm_controller.py` — **the arms move
to home at that point, keep clear**. Ctrl+C opens the hand (all-zeros to
`/roh/right/joint_command` while the driver is still up), then stops
everything it started; the arms return home via arm_controller's stream
timeout. Only the policy
server (step 1) is deliberately NOT included — run it first in its own
terminal via `serve.sh`. Full output of the quiet services lands in `logs/`.

**Cameras + hand + policy only:** `bash deploy.sh [--dry-run]` asks for the
task prompt the same way, starts cameras + roh driver
(with a startup grace window, then warning/error lines only, prefixed
`[camera]`/`[rohand]`) and runs the policy node in the foreground; Ctrl+C
stops everything it started. Full output of the quiet services lands in
`deploy.sh`'s `logs/` directory. The policy server (step 1) and the arm
controller (step 5) are deliberately NOT included — run each in its own
terminal. The manual steps below remain the reference for debugging.

Paths are relative to `/home/intern`. On the current setup the policy server
runs on the **same machine** as everything else, so `--policy-host localhost`
(the default) is correct everywhere below; if you ever move the server to a
remote GPU box, substitute its IP instead.

Do **not** run `robot_interface/run_global_config.sh` during deployment — it
starts the teleop IK adaptor, which collides with the policy node on WS port
5200.

## 0. Prep (per session, robot machine)

```bash
sudo airspeed/src/robot_interface/openarm/roh-hand-ros2-adaptor/launch/setup_can.sh
source /opt/ros/humble/setup.bash
```

## 1. Policy server (GPU box)

```bash
cd airspeed/src/policy_interface/pi05-openarm-rohand
bash serve.sh        # menu of model + checkpoint; 'bash serve.sh N' skips the menu
```

To add a checkpoint, append a `name|config|dir` line to `MODELS` in
`serve.sh`. The config's `repo_id` must match the dataset the checkpoint's
norm stats were computed for — see `pi05_openarm_rohand*` configs in
`openpi/src/openpi/training/config.py`.

## 2. Cameras (robot machine)

```bash
cd airspeed/src/sensor_interface/camera-stream-adaptor
source /opt/ros/humble/setup.bash
source /home/intern/airspeed/.venv/bin/activate
python3 camera_publisher.py
```

(The project venv has lerobot installed with all camera deps — plain
`python3` fails with "RealSenseCamera not available" because `draccus`
et al. are missing outside the venv. `LEROBOT_SRC` is only needed if
running against a lerobot checkout instead of the installed package.)

## 3. ROHand driver (robot machine) — driver only

```bash
cd airspeed
source /opt/ros/humble/setup.bash
src/robot_interface/openarm/roh-hand-ros2-adaptor/launch/start.sh
```

Use `start.sh`, **not** `start_roh_stack.sh` — the stack script also starts
the VR→hand controller, which would fight the policy for
`/roh/right/joint_command`.

## 4. Policy node (robot machine) — dry run first

```bash
cd airspeed/src/policy_interface/pi05-openarm-rohand
source /opt/ros/humble/setup.bash
source /home/intern/airspeed/.venv/bin/activate
python policy_node.py --dry-run --policy-host localhost --prompt "put can into bowl"

# when observations + inference timing look good:
python policy_node.py --policy-host localhost --prompt "put can into bowl"
```

(Runs in the project venv — ROS humble needs Python 3.10 and
`openpi-client` is installed there. Do not use the openpi venv; it's a
newer Python and has no rclpy.)

Dry-run also needs the arm joint states, which only `arm_controller.py`
publishes — so start step 5's arm_controller alongside the dry run and let
it connect. It moves the arms to home at startup (be ready for that); in
dry-run the policy node pushes no commands, so arm_controller's stream
timeout then holds the arms at home while you watch obs + inference timing.
Ctrl+C both when done.

`--prompt` is required (the node exits with "no task prompt given" otherwise).
Match it to the checkpoint's task — the two-prompt pen_can ckpt needs
`--prompt "put pen into the bowl"` for the pen task. First live run: keep a
hand near the estop.

## 5. Arm controller (robot machine) — only after the live policy node is up

```bash
cd airspeed/src/robot_interface/openarm/openarm-control-ros2-adaptor
source /opt/ros/humble/setup.bash
source /home/intern/airspeed/.venv/bin/activate
python arm_controller.py --ws-uri ws://localhost:5200/ws/arm
```

This also starts publishing `/arm/*/joint_state` (the policy node's arm obs
source) — nothing moves until it connects.

## Stopping

- **Ctrl+C the policy node** — the arms stop receiving commands and
  `arm_controller.py` returns them to home automatically (stream timeout,
  `return_home_seconds` ≈ 3 s). The hand holds its last pose.
- If the hand should release, send an open command or restart the roh driver;
  stopping the driver leaves the hand where it was.
- **Ctrl+C `arm_controller.py`** (last resort) — cleanup moves home, disables
  torque, and disconnects, even on a second Ctrl+C mid-cleanup.
