# DAgger and robot-RL pilot

This checkout adds an opt-in, single-trial collector for OpenArm and the right
ROHand. It uses the current pi0.5 checkpoint, RTC, and robot controller. It
records human corrections and outcome labels for later imitation learning or
RL. No learner or robot reset runs in this pilot.

## Launch on the robot server

Run these blocks on `10.60.2.115` as `intern`. Keep the services in separate
terminals. Use one camera publisher, one ROHand driver, one policy node, and
one arm controller. Stop the standard deployment and any standalone teleop
actuator publishers (including `roh_vr_controller_node.py`) before switching to
the pilot — `dagger_policy_node.py` reads the right VR buttons directly via
`HandClutch`, and the standalone ROHand driver in step 3 applies its selected
hand commands.

### 0. Configure CAN interfaces (once per reboot)

Skip if `can0`–`can3` are already `UP` (`ip -br link show | grep can`).

```bash
cd ~/airspeed-canonical
sudo bash src/robot_interface/openarm/roh-hand-ros2-adaptor/launch/setup_can.sh
```

### 1. Policy server

Skip if `serve_policy.py` is already running on port `8000` with the desired
checkpoint.

```bash
cd ~/airspeed-canonical/src/policy_interface/pi05-openarm-rohand
bash serve.sh
```

Select the checkpoint from the menu. The prompt below is for a paired-can
checkpoint and should match the task you choose.

### 2. Camera publisher

```bash
cd ~/airspeed-canonical/src/sensor_interface/camera-stream-adaptor
source /opt/ros/humble/setup.bash
source ~/airspeed-canonical/.venv/bin/activate
python3 camera_publisher.py
```

### 3. ROHand driver

```bash
cd ~/airspeed-canonical/src/robot_interface/openarm/roh-hand-ros2-adaptor
source /opt/ros/humble/setup.bash
source ~/airspeed-canonical/.venv/bin/activate
bash launch/start.sh
```

### 4. VR bridge

```bash
cd ~/airspeed-canonical/src/teleoperation_interface/vr-standard-ros2-bridge-adaptor
source /opt/ros/humble/setup.bash
source ~/airspeed-canonical/.venv/bin/activate
bash launch/start.sh
```

Connect the headset to your usual VR bridge URL. Save the B and A presses
for after the side-grip takeover request.

### 5. VR arm candidates (IK server)

```bash
cd ~/airspeed-canonical/src/robot_interface/openarm/openarm-ik-ros2-adaptor
bash launch/start.sh --port 5201 --dagger-candidate
```

Wait for `IK solver ready`. In `--dagger-candidate` mode, the IK server
subscribes to `/arm/{left,right}/joint_state` (so pressing right B anchors IK
to the robot's current measured arm pose instead of home), publishes VR arm
candidates to `/dagger/vr/{left,right}_arm_candidate`, and reports B/A
calibration events on `/dagger/vr/calibration`.

### 6. Warm up all policy JIT paths and start the DAgger policy node

Run `warmup_rtc.py` once after each `serve.sh` restart (it warms all 4 JAX
variants: non-RTC fresh/cached + RTC fresh/cached so rollouts do not stall).
Start with a `--dry-run` check first:

```bash
cd ~/airspeed-canonical/src/policy_interface/pi05-openarm-rohand
source /opt/ros/humble/setup.bash
source ~/airspeed-canonical/.venv/bin/activate
PROMPT='grasp can into bowl'
python -B warmup_rtc.py --prompt "$PROMPT" &&
  python -B dagger_policy_node.py --dry-run --policy-host localhost \
    --prompt "$PROMPT" --infer-margin 30 --record-dir "$PWD/pilot_runs"
```

Wait until the terminal prints `Arm WS server on ws://0.0.0.0:5200/ws/arm`
before starting step 7 (only `/ws/arm` is accepted on port 5200; other paths
such as `/ws` are rejected with HTTP 404). Dry-run records targets with
`dispatched: false`.

**Live trial.** Stop the dry-run arm controller and policy node (`Ctrl+C`).
If the same `serve_policy.py` process is still running after warmup, run:

```bash
cd ~/airspeed-canonical/src/policy_interface/pi05-openarm-rohand
source /opt/ros/humble/setup.bash
source ~/airspeed-canonical/.venv/bin/activate
python -B dagger_policy_node.py --policy-host localhost \
  --prompt 'grasp can into bowl' --infer-margin 30 --record-dir "$PWD/pilot_runs"
```

### 7. Arm controller

Start after the policy node prints `Arm WS server on ws://0.0.0.0:5200/ws/arm`.
This controller provides the `/arm/{left,right}/joint_state` feedback required
by both the policy node and the IK anchor. **Starting the arm controller moves
the arms to home, including during a policy dry run.**

```bash
cd ~/airspeed-canonical/src/robot_interface/openarm/openarm-control-ros2-adaptor
source /opt/ros/humble/setup.bash
source ~/airspeed-canonical/.venv/bin/activate
python arm_controller.py --ws-uri ws://localhost:5200/ws/arm
```

Press `ENTER` when prompted to connect to `ws://localhost:5200/ws/arm` and
start the rollout.

## Operating one trial

1. Start the policy rollout. The policy owns both arms and the right hand
   (inference latency should stay ~300–800 ms once warmed).
2. If the policy goes wrong, squeeze the **right side grip** with your middle
   finger, then release it. The policy node discards the queued policy chunk
   and commands a hold at the measured joint pose on the next control tick
   with fresh feedback.
3. Keep both VR controllers in headset tracking view and press **right B** to
   calibrate VR and anchor the IK solver to the robot's current measured arm
   pose (requires fresh `/arm/{left,right}/joint_state`; the IK terminal
   prints `Origin pinned & anchored to measured arm pose — press A to start IK
   solving`, or a warning if tracking or arm feedback is missing). Wait for
   the policy terminal to say `VR calibrated. Press right A.`, keep your hands
   steady, and press **right A** separately.
4. Because B anchors IK to the held arm pose, keeping your hands steady from
   B to A normally matches within `<= 0.15 rad` (8.6 deg) immediately and
   prints `Both arms matched. HUMAN CONTROL selected. Hand pose held.` with
   the first command matching the measured joints. If your hands moved between
   B and A, either follow the 1 Hz direction prompts (for example
   `Move your right hand up 4 cm.`) or press **right B** again to re-anchor
   and then **right A**.
5. Release the right index trigger once after the handoff, then squeeze to
   close from the captured hand pose. Easing off the trigger returns to that
   pose. Click the right thumbstick to open the hand from any held pose. The
   hand moves progressively toward either target.
6. When you finish the human-intervened demo, press **left Y** (the top face
   button on the left controller, symmetric to right B; `axes[5]` on
   `/vr/left_buttons`). This records the terminal outcome (`placed` by
   default, configurable via `--finish-outcome`), stops recording, closes the
   trial cleanly, and disconnects the arm stream so `arm_controller` smoothly
   returns both arms home. No separate terminal command is needed.

Takeover is one-way for the trial. If VR targets expire, squeeze the grip
again, then press B and A to re-engage. The grip is a software hold through
the normal command path. When observations go stale, the existing
arm-controller stream-timeout behavior applies.

If a trial fails or you want to discard/stop early without saving a success
label, press `Ctrl+C` in the policy terminal — it records `aborted`, flushes
the log, and exits cleanly so `arm_controller` returns home.

## Data

Each run has `run.json`, `timeline.jsonl`, and referenced JPEGs. Command
rows contain the source, dispatched flag, 20-value selected target and
robot state, latest camera paths, observation age, available right-hand
motor currents in mA, and the policy chunk/action index when relevant.
A dispatched row indicates the node sent targets to the command interfaces;
it does not establish downstream motor receipt or movement. The writer
runs off the control loop. A recording error or overflow aborts the trial.

```bash
python -B export_dagger.py pilot_runs/TRIAL pilot_runs/TRIAL/expert_segments.jsonl
```

This stages only uninterrupted intervals of dispatched human targets, split
at non-human actions, events, or long sample gaps. Use the outcome to review
corrections and label the subtask phases before converting to the existing
LeRobot training schema. Training windows must remain inside each exported
segment. Preserve the raw policy and human stream for RL; completion labels
are manual and no automated reward, replay learner, or online training is
included.

## Rollback (115 pre-fix snapshot)

To restore the 12 files captured before the 2026-12-07 alignment/warmup/WS
fixes (stop IK, policy node, and arm controller first):

```bash
tar -xzf ~/dagger_align_backup_20261207.tar.gz -C ~/airspeed-canonical
```
