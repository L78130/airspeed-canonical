#!/usr/bin/env bash
# Deploy the fine-tuned pi05 policy on OpenArm + ROHand Lite — HALF-SECOND variant.
#
# Same pipeline as deploy.sh (RTC warmup, --infer-margin 30, dumps/), same
# cameras / ROHand driver / foreground policy node layout, but the policy node
# is policy_node_half_second.py: it opens an early, buffer-aware
# subtask-refresh window — a fresh subtask is decoded once the cached subtask
# is --subtask-prefetch-age (0.5 s) old, and only if at least
# --fresh-infer-budget-s (0.55 s) of action buffer remains. Both flags are
# passed explicitly so they show up in the process list and are easy to tweak.
#
# NOT started here — run each in its own terminal:
#   Policy server:  bash serve.sh   (pick model + checkpoint from the menu)
#   Arm controller: cd ~/airspeed-canonical/src/robot_interface/openarm/openarm-control-ros2-adaptor \
#                     && python arm_controller.py --ws-uri ws://localhost:5200/ws/arm
#
# Usage:
#   bash deploy_half_second.sh            # live
#   bash deploy_half_second.sh --dry-run  # observation + inference timing only, no commands
#
# Full unfiltered output of the quiet services lands in ./logs/<tag>.log.
#
# The hand holds its last pose on shutdown by design. To open it, run this
# BEFORE the script exits (driver must still be up):
#   ros2 topic pub --once /roh/right/joint_command sensor_msgs/msg/JointState \
#     '{position: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}'

set -eo pipefail

DRY_RUN=""
[ "${1:-}" = "--dry-run" ] && DRY_RUN="--dry-run"

read -r -p "input prompt: " PROMPT
[ -n "$PROMPT" ] || { echo "no task prompt given" >&2; exit 1; }

HOME_DIR="/home/intern"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs"
mkdir -p "$LOG_DIR"

source /opt/ros/humble/setup.bash
source "$HOME_DIR/airspeed-canonical/.venv/bin/activate"
export PYTHONUNBUFFERED=1  # keep child python output line-buffered through pipes

PIDS=""
cleanup() {
    echo ""
    echo "Stopping deployment..."
    for pid in $PIDS; do kill "$pid" 2>/dev/null || true; done
    # start.sh spawns children — kill the actual processes too.
    # (The separately-run serve_policy.py / arm_controller.py are left alone.)
    pkill -f "camera_publisher.py" 2>/dev/null || true
    pkill -f "roh_hand_node.py" 2>/dev/null || true
    wait 2>/dev/null || true
    echo "Done. Full logs in $LOG_DIR. If the hand should open, start the roh driver and publish all-zeros to /roh/right/joint_command."
    exit 0
}
trap cleanup INT TERM

# run_quiet <tag> <grace_seconds> <cmd...>
# All output for the first <grace_seconds>, afterwards only warning/error
# lines, console-prefixed with [tag]. Everything is appended to logs/<tag>.log.
run_quiet() {
    local tag="$1" grace="$2"; shift 2
    "$@" 2>&1 | awk -v tag="[$tag]" -v grace="$grace" -v logf="$LOG_DIR/$tag.log" '
        BEGIN { start = systime() }
        {
            print $0 >> logf; fflush(logf)
            if (systime() - start < grace) { print tag, $0; fflush(); next }
            if ($0 ~ /WARN|ERROR|Traceback|Failed|FAILED|[Ee]rror/) { print tag, $0; fflush() }
        }' &
    PIDS="$PIDS $!"
}

if ! curl -sf http://localhost:8000/healthz >/dev/null 2>&1; then
    echo "WARNING: no policy server on localhost:8000 — start it first: bash serve.sh" >&2
else
    echo "=== [0/3] RTC warmup (first RTC call compiles; may take minutes) ==="
    python "$SCRIPT_DIR/warmup_rtc.py" --prompt "$PROMPT" || \
        echo "WARNING: RTC warmup failed — first policy_node call may stall; continuing" >&2
fi

echo "=== [1/3] Cameras (quiet after startup) ==="
run_quiet camera 15 bash -c \
    "cd '$HOME_DIR/airspeed-canonical/src/sensor_interface/camera-stream-adaptor' && exec python3 camera_publisher.py"

echo "=== [2/3] ROHand driver (quiet after startup) ==="
run_quiet rohand 15 bash \
    "$HOME_DIR/airspeed-canonical/src/robot_interface/openarm/roh-hand-ros2-adaptor/launch/start.sh"

sleep 3  # let cameras + hand come up before the policy node starts waiting

echo "=== [3/3] Policy node ${DRY_RUN:-(live)} (RTC, infer-margin 30; foreground, Ctrl+C stops all) ==="
cd "$SCRIPT_DIR"
python policy_node_half_second.py $DRY_RUN --policy-host localhost --prompt "$PROMPT" --infer-margin 30 \
    --subtask-prefetch-age 0.5 --fresh-infer-budget-s 0.55 \
    --dump-dir "$SCRIPT_DIR/dumps" || true

cleanup
