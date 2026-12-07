# Hand Retarget Interface — Data Convention

This document defines the data conventions that **any hand pose retargeting system**
must follow for the data collection service to correctly record its output.

A retargeting adaptor takes a hand-tracking input (VR headset, camera, gloves, or
recorded data), maps it onto a dexterous hand's kinematics, and publishes the
resulting joint targets as ROS2 messages matching the conventions below. The data
collection service subscribes to whatever topics the session YAML declares — it has
no baked-in knowledge of specific hands or trackers.

The reference implementation is [AnyDexRetarget](https://github.com/qqsq12321/AnyDexRetarget),
vendored at `third_party/anydexretarget/` with its own isolated venv (see Setup).

## Setup

```bash
# Venv is already created; to recreate from scratch:
python3 -m venv third_party/anydexretarget/.venv
third_party/anydexretarget/.venv/bin/pip install -r third_party/anydexretarget/requirements.txt \
                                                -e third_party/anydexretarget
```

The retargeting stack (Pinocchio, MuJoCo, MediaPipe) is intentionally isolated from
the project's root `.venv` — always run retargeting code with
`third_party/anydexretarget/.venv/bin/python3`.

## Launch

```bash
cd hand_retarget
bash run_global_config.sh                    # starts the configured adaptor(s)
```

`global_config.yaml` lists the active adaptors. `run_global_config.sh` reads it and
launches each adaptor's `launch/start.sh`. Uses `python3` from PATH — adaptor launch
scripts should activate the anydexretarget venv explicitly.

To add a new retargeting adaptor:

1. Create `<your-adaptor>/` with a `launch/start.sh` script
2. Add it to `global_config.yaml` → `adaptors`
3. Run `bash run_global_config.sh`

## What the Data Collection Service Expects

A retargeting adaptor publishes one stream per hand:

| Data Category | Purpose | Required Message Type |
|--------------|---------|----------------------|
| Hand joint targets | Retargeted position for each finger joint | `sensor_msgs/JointState` |

## JointState Convention

Same convention as `robot_interface` — one `sensor_msgs/JointState` per hand,
stamped at creation time (when the retargeting solution is produced, not when the
publish loop sends it).

```python
from sensor_msgs.msg import JointState

msg = JointState()
msg.header.stamp = solution_timestamp            # when the retarget solution was produced
msg.header.frame_id = "hand_base"                # or the hand's root frame
msg.name = ["index_1", "index_2", ..., "thumb_4"]  # joint names from the hand's URDF
msg.position = [0.1, -0.5, ...]                  # radians, in the hand URDF's joint order
```

- `name[]` must come from the target hand's URDF so recordings are self-describing —
  joint count and naming differ per hand (Inspire, LinkerHand, ROHand, etc.).
- `position` in radians, matching the URDF joint limits. Velocity/effort are usually
  unavailable from retargeting — declare them `required: false` or omit them in the
  session YAML.

## Topic Naming Convention

```
/hand/right/joint_states     # right hand retargeted targets
/hand/left/joint_states      # left hand retargeted targets
```

Keep the pattern: `/hand/<side>/joint_states`. The session YAML declares what to
subscribe to.

## QoS Convention

| Data Type | Reliability | Durability | History | Depth |
|-----------|------------|------------|---------|-------|
| Hand joint targets (high-freq) | BEST_EFFORT | VOLATILE | KEEP_LAST | 1 |
