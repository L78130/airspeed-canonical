#!/usr/bin/env bash
# Full RTC deployment: cameras + ROHand driver + policy node + arm controller.
# deploy.sh / deploy_all.sh / deploy_all_rtc.sh run the SAME pipeline
# (RTC warmup via warmup_rtc.py, policy_node --infer-margin 30, dumps/) —
# they differ only in how many terminals you need:
#   deploy_all_rtc.sh / deploy_all.sh : everything in one terminal
#   deploy.sh                         : arm controller in its own terminal
#
# Why the warmup + margin: the server's first RTC call compiles a jit variant
# for minutes and would otherwise drop the policy node's connection; RTC
# inference is ~300 ms, so the default margin 25 (~400 ms at 60 Hz) would let
# the old chunk run dry.
# policy_node always sends rtc_* keys when a leftover chunk exists; with an
# old server the keys are silently ignored and behavior falls back to the
# plain hard swap. Every inference's state+chunk and the first calls' camera
# images are dumped to dumps/<timestamp>/ for post-hoc failure analysis.
#
# NOT started here — the policy server must already be running:
#   bash serve.sh   (pick model + checkpoint from the menu)
#
# Usage:
#   bash deploy_all_rtc.sh            # live
#   bash deploy_all_rtc.sh --dry-run  # observation + inference timing only

set -eo pipefail

DRY_RUN=""
[ "${1:-}" = "--dry-run" ] && DRY_RUN="--dry-run"

read -r -p "input prompt: " PROMPT
[ -n "$PROMPT" ] || { echo "no task prompt given" >&2; exit 1; }

HOME_DIR="/home/intern"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs"
WS_PORT=5200
mkdir -p "$LOG_DIR"

source /opt/ros/humble/setup.bash
source "$HOME_DIR/airspeed-canonical/.venv/bin/activate"
export PYTHONUNBUFFERED=1  # keep child python output line-buffered through pipes

PIDS=""
cleanup() {
    echo ""
    echo "Stopping deployment..."
    # SIGINT arm_controller first: its graceful shutdown (return home ~3s,
    # then torque off) only runs on INT — a bare TERM kills it mid-cleanup
    # (Python's default TERM disposition skips the finally block) and the
    # motors keep holding home. The TERM pkill below is only a fallback.
    pkill -INT -f "arm_controller.py" 2>/dev/null || true
    # Open the hand BEFORE the driver goes down (0 rad = open). The driver
    # subscribes with BEST_EFFORT QoS, so a default reliable `ros2 topic pub`
    # would never match.
    # shortcut: single copy can be dropped (best-effort QoS), leaving the hand
    # closed on the object — if that bites, go back to a small retry loop.
    echo "Opening hand..."
    timeout 5 ros2 topic pub --once --qos-reliability best_effort \
        /roh/right/joint_command sensor_msgs/msg/JointState \
        '{position: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}' >/dev/null 2>&1 || true
    sleep 2  # give the hand time to physically open before the driver exits
    # Wait for arm_controller's graceful shutdown to actually finish (return
    # home ~3s + torque off) instead of guessing a fixed delay; the TERM
    # pkill below is only a fallback for a stuck process.
    for _ in $(seq 1 16); do
        pgrep -f "arm_controller.py" >/dev/null || break
        sleep 0.5
    done
    for pid in $PIDS; do kill "$pid" 2>/dev/null || true; done
    # start.sh spawns children — kill the actual processes too.
    # (The separately-run serve_policy.py is left alone.)
    pkill -f "camera_publisher.py" 2>/dev/null || true
    pkill -f "roh_hand_node.py" 2>/dev/null || true
    pkill -f "arm_controller.py" 2>/dev/null || true
    wait 2>/dev/null || true
    echo "Done. Full logs in $LOG_DIR."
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
    echo "=== [0/4] RTC warmup (first RTC call compiles; may take minutes) ==="
    python "$SCRIPT_DIR/warmup_rtc.py" --prompt "$PROMPT" || \
        echo "WARNING: RTC warmup failed — first policy_node call may stall; continuing" >&2
fi

echo "=== [1/4] Cameras (quiet after startup) ==="
run_quiet camera 15 bash -c \
    "cd '$HOME_DIR/airspeed-canonical/src/sensor_interface/camera-stream-adaptor' && exec python3 camera_publisher.py"

echo "=== [2/4] ROHand driver (quiet after startup) ==="
run_quiet rohand 15 bash \
    "$HOME_DIR/airspeed-canonical/src/robot_interface/openarm/roh-hand-ros2-adaptor/launch/start.sh"

sleep 3  # let cameras + hand come up before the policy node starts waiting

echo "=== [3/4] Policy node ${DRY_RUN:-(live)} (RTC, infer-margin 30; background, full output below) ==="
cd "$SCRIPT_DIR"
python policy_node.py $DRY_RUN --policy-host localhost --prompt "$PROMPT" --infer-margin 30 \
    --dump-dir "$SCRIPT_DIR/dumps" &
POLICY_PID=$!
PIDS="$PIDS $POLICY_PID"

# arm_controller must find the policy node's WS server up.
echo "Waiting for arm WS on port $WS_PORT..."
for _ in $(seq 1 75); do
    kill -0 "$POLICY_PID" 2>/dev/null || { echo "policy node died before WS came up — see output above" >&2; cleanup; }
    (echo > /dev/tcp/127.0.0.1/$WS_PORT) 2>/dev/null && break
    sleep 0.2
done
(echo > /dev/tcp/127.0.0.1/$WS_PORT) 2>/dev/null || { echo "arm WS never came up on port $WS_PORT" >&2; cleanup; }

echo "=== [4/4] Arm controller (quiet after startup) — ARMS MOVE TO HOME NOW ==="
run_quiet arm 15 bash -c \
    "cd '$HOME_DIR/airspeed-canonical/src/robot_interface/openarm/openarm-control-ros2-adaptor' && exec python arm_controller.py --ws-uri ws://localhost:$WS_PORT/ws/arm"

echo "=== Rollout running (Ctrl+C or q+Enter stops everything; arms return home on stream timeout) ==="
while kill -0 "$POLICY_PID" 2>/dev/null; do
    if read -r -t 1 -n1 KEY && [ "$KEY" = "q" ]; then break; fi
done
cleanup
