# π0.5 Policy Deployment — OpenArm + ROHand Lite

Runs the fine-tuned π0.5 policy (`pi05_openarm_rohand`) on the real robot,
replacing the VR teleop + IK server path.

## Process layout at deployment time

```
policy_node.py (this)                serve_policy.py (openpi)        arm_controller.py   roh_hand_node.py   camera-stream-adaptor
  subs /arm/*/joint_state  ───────┐
  subs /roh/right/joint_state     │  obs (state 20 + 3 imgs CHW uint8 + prompt)
  subs zenoh camera/*  ───────────┼──────────────────────────────►   (GPU inference, 224x224 resize
                                  │                                   + norm stats server-side)
  WS server :5200/ws/arm ◄── arm commands {left:[7 rad], right:[7 rad]} ── arm_controller (clamps, MIT)
  pub /roh/right/joint_command ────────────────────────────────────────► roh_hand_node (safety gates)
```

The arm WebSocket speaks the exact JSON contract of the IK server
(`{type: "arm_commands", left, right, ...}`, radians), so `arm_controller.py`
is used unmodified — including its per-cycle joint-delta clamp and its
stream-timeout return-to-home, which is the safety net if this node stops
sending (stale observations, policy failure, Ctrl+C).

## Setup (robot machine)

```bash
pip install eclipse-zenoh opencv-python websockets numpy
pip install -e <openpi>/packages/openpi-client
source /opt/ros/<distro>/setup.bash   # rclpy + sensor_msgs
```

## Run

```bash
# 1. Policy server (this machine or a remote GPU box):
python scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_openarm_rohand --policy.dir=<ckpt>/9999

# 2. Robot stack as usual: camera-stream-adaptor, roh_hand_node.

# 3. Dry run first — observations + inference timing only. Arm states only
#    appear once arm_controller connects (step 4), so run both: in dry-run
#    this node pushes no commands and arm_controller's stream timeout holds
#    the arms at home. --prompt is required.
python policy_node.py --dry-run --prompt "put can into bowl"

# 4. Live: start this node, THEN connect the arms:
python policy_node.py --policy-host localhost --prompt "put can into bowl"
python ../robot_interface/openarm/openarm-control-ros2-adaptor/arm_controller.py \
  --ws-uri ws://localhost:5200/ws/arm
```

Action chunks execute open-loop at 60 Hz (the dataset's canonical fps);
inference refills in the background, and the refill margin depends on the
route the next call takes:

- `--infer-margin` (code default 15; `deploy_all_rtc.sh` passes 20 = 333 ms):
  the call reuses a cached subtask — ~280 ms median.
- `--infer-margin-fresh` (default 30 = 500 ms): the call will decode a fresh
  subtask — ~455 ms median, 531 ms p90. Also used on servers without a subtask
  stage, whose cache never fills.

The margin is clamped to at most one step less than the chunk, and the
trigger is `>=`, so a margin switch mid-chunk cannot skip it. If any
observation stream is older than `--stale-timeout` (0.5 s) the node
stops streaming and the arms return home via arm_controller's own timeout.

## Subtask-stage servers (`pi05_openarm_rohand_subtask_*`)

A subtask-stage server decodes the subtask text before denoising (~0.5 s per
call). This node caches the last decoded subtask and re-sends it as
`obs["subtask"]` for `--subtask-refresh-interval` seconds (default 1.0; the
lifetime counts from the last decode, so reusing does not extend it). The server
then skips decoding and conditions the chunk on exactly that text, which also
keeps the low-level condition stable across chunk boundaries.

`--subtask-refresh-interval 0` restores the old behavior (decode on every
replan). A server without a subtask stage never returns a `subtask`, so the
cache stays empty and every call takes the fresh-decode refill margin
(30 steps) — its 0.3-0.5 s latency needs that runway too. The cache lives in
`subtask_cache.py` (no ROS imports); `test_subtask_cache.py` exercises it with a
fake policy.
