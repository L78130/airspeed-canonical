#!/usr/bin/env bash
# Start the full VR teleop + data-collection stack from ONE terminal.
#
# Order (each waits for the previous to settle):
#   0. CAN setup (sudo)   roh-hand launch/setup_can.sh — pins can0/1 arms, can2/3 hands
#   1. Teleoperation      teleoperation_interface/run_global_config.sh  (VR bridge, Joy topics)
#   2. Sensor             sensor_interface/run_global_config.sh         (cameras)
#   3. IK solver          openarm-ik-ros2-adaptor/launch/start.sh
#   4. ROH hand stack     roh-hand-ros2-adaptor/launch/start_roh_stack.sh
#                         (driver + VR->hand controller; driver-only would be
#                          launch/start.sh but then VR cannot move the hands)
#   5. Data collection    data_collection_service/run_global_config.sh
#
# All services run in the background of this one terminal: full output goes to
# logs/teleop_stack/<tag>.log, the console shows each service's startup grace
# window, then warnings/errors only (same pattern as policy deploy.sh).
# Ctrl+C here stops everything.
#
# NOT started: the arm controller (openarm-control-ros2-adaptor) — start it in
# its own terminal if the session needs arm state/commands:
#   cd src/robot_interface/openarm/openarm-control-ros2-adaptor \
#     && python arm_controller.py --ws-uri ws://localhost:5200/ws/arm

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs/teleop_stack"
mkdir -p "$LOG_DIR"

source /opt/ros/humble/setup.bash
source "$SCRIPT_DIR/.venv/bin/activate"
export PYTHONUNBUFFERED=1  # keep child python output line-buffered through pipes

PIDS=""
cleanup() {
    trap - INT TERM EXIT
    echo ""
    echo "Stopping teleop stack..."
    for pid in $PIDS; do kill "$pid" 2>/dev/null || true; done
    # start.sh scripts exec/spawn children — kill the actual processes too.
    pkill -f "vr_bridge_server.py" 2>/dev/null || true
    pkill -f "camera_publisher.py" 2>/dev/null || true
    pkill -f "server.main" 2>/dev/null || true
    pkill -f "roh_hand_node.py" 2>/dev/null || true
    pkill -f "roh_vr_controller_node.py" 2>/dev/null || true
    pkill -f "ros2_collection_node" 2>/dev/null || true
    wait 2>/dev/null || true
    echo "Done. Full logs in $LOG_DIR"
    exit 0
}
trap cleanup INT TERM EXIT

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

echo "=== [0/5] CAN setup (sudo, arms can0/can1 + hands can2/can3) ==="
sudo bash "$SCRIPT_DIR/src/robot_interface/openarm/roh-hand-ros2-adaptor/launch/setup_can.sh"

echo "=== [1/5] Teleoperation (VR bridge) ==="
run_quiet teleop 10 bash "$SCRIPT_DIR/src/teleoperation_interface/run_global_config.sh"
sleep 2

echo "=== [2/5] Sensor (cameras) ==="
run_quiet sensor 10 bash "$SCRIPT_DIR/src/sensor_interface/run_global_config.sh"
sleep 2

echo "=== [3/5] IK solver (JAX JIT, first compile is slow) ==="
run_quiet ik 30 bash "$SCRIPT_DIR/src/robot_interface/openarm/openarm-ik-ros2-adaptor/launch/start.sh"
sleep 3

echo "=== [4/5] ROH hand stack (driver + VR->hand controller) ==="
run_quiet rohand 15 bash "$SCRIPT_DIR/src/robot_interface/openarm/roh-hand-ros2-adaptor/launch/start_roh_stack.sh"
sleep 3

echo "=== [5/5] Data collection ==="
run_quiet collect 15 bash "$SCRIPT_DIR/src/data_collection_service/run_global_config.sh"

echo ""
echo "All services up. Ctrl+C stops everything. Logs: $LOG_DIR"
wait
