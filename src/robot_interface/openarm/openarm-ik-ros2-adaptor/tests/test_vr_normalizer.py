"""Tests for VRNormalizer auto-repin behavior."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

# The adaptor bundles its own JAX/jaxlie in .pydeps.
_PYDEPS = Path(__file__).resolve().parent.parent / ".pydeps"
if str(_PYDEPS) not in sys.path:
    sys.path.insert(0, str(_PYDEPS))

import jaxlie
import pytest

from server.config_loader import load_config
from server.vr_normalizer import VRNormalizer, CalibrationState
from server.vr_subscriber import VRDataStore, VRPose, VRButtonState


@pytest.fixture
def config():
    return load_config(Path(__file__).resolve().parent.parent / "config")


def _make_data_store(
    *,
    connected: bool = True,
    head_pos: list[float] | None = None,
    left_pos: list[float] | None = None,
    right_pos: list[float] | None = None,
    left_buttons: list[float] | None = None,
    right_buttons: list[float] | None = None,
) -> VRDataStore:
    """Build a VRDataStore with deterministic fresh/stale data."""
    store = VRDataStore(stale_timeout_s=1.0)
    now = time.monotonic()
    with store._lock:
        store._connected = connected
        store._last_message_s = now if connected else now - 10.0
        if head_pos is not None:
            store.head_pose = VRPose(
                position=head_pos, orientation_wxyz=[1.0, 0.0, 0.0, 0.0], timestamp_s=now
            )
        if left_pos is not None:
            store.left_pose = VRPose(
                position=left_pos, orientation_wxyz=[1.0, 0.0, 0.0, 0.0], timestamp_s=now
            )
        if right_pos is not None:
            store.right_pose = VRPose(
                position=right_pos, orientation_wxyz=[1.0, 0.0, 0.0, 0.0], timestamp_s=now
            )
        if left_buttons is not None:
            store.left_buttons = VRButtonState(buttons=left_buttons, timestamp_s=now)
        if right_buttons is not None:
            store.right_buttons = VRButtonState(buttons=right_buttons, timestamp_s=now)
    return store


def _set_buttons(store: VRDataStore, right: list[float] | None = None) -> None:
    """Set right controller button values."""
    with store._lock:
        now = time.monotonic()
        if right is not None:
            store.right_buttons = VRButtonState(buttons=right, timestamp_s=now)


def _set_connection(store: VRDataStore, connected: bool) -> None:
    """Toggle connection state by aging or freshening the last message time."""
    with store._lock:
        now = time.monotonic()
        store._connected = connected
        store._last_message_s = now if connected else now - 10.0
        # Also age/freshen pose timestamps so is_connected() and getters agree.
        for attr in ("head_pose", "left_pose", "right_pose"):
            pose = getattr(store, attr)
            if pose is not None:
                pose.timestamp_s = now if connected else now - 10.0
        for attr in ("left_buttons", "right_buttons"):
            state = getattr(store, attr)
            if state is not None:
                state.timestamp_s = now if connected else now - 10.0


def test_auto_repin_after_disconnect(config):
    """After ACTIVE -> stale -> reconnect, normalizer auto-repins to READY."""
    norm = VRNormalizer(config.vr)
    norm.set_home_ee({"left": None, "right": None})  # tests do not need real FK

    # 1. Connect and calibrate with B (index 5).
    store = _make_data_store(
        head_pos=[0.0, 1.7, 0.0],
        left_pos=[-0.2, 1.4, 0.3],
        right_pos=[0.2, 1.4, 0.3],
        right_buttons=[0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    )
    result = norm.normalize(store)
    assert result.state == CalibrationState.READY
    assert norm._was_calibrated

    # 2. Release B so the next press is a rising edge.
    _set_buttons(store, right=[0.0] * 6)
    norm.normalize(store)

    # 3. Activate with A (index 4).
    _set_buttons(store, right=[0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    result = norm.normalize(store)
    assert result.state == CalibrationState.ACTIVE

    # 4. Release A before disconnect.
    _set_buttons(store, right=[0.0] * 6)
    norm.normalize(store)

    # 5. Disconnect (stale data) and wait for the normalizer's activity timeout.
    _set_connection(store, connected=False)
    time.sleep(config.vr.calibration.stale_timeout_s + 0.1)
    result = norm.normalize(store)
    assert result.state == CalibrationState.WAITING
    assert norm._was_calibrated  # B-state preserved for auto-repin

    # 6. Reconnect with fresh data -> auto-repin to READY.
    _set_connection(store, connected=True)
    result = norm.normalize(store)
    assert result.state == CalibrationState.READY, f"expected READY, got {result.state}"

    # 7. Press A again to resume ACTIVE.
    _set_buttons(store, right=[0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    result = norm.normalize(store)
    assert result.state == CalibrationState.ACTIVE


def test_manual_b_required_when_auto_repin_disabled(config):
    """With auto_repin disabled, reconnect stays in WAITING until B is pressed."""
    config.vr.calibration.auto_repin_on_reconnect = False
    norm = VRNormalizer(config.vr)
    norm.set_home_ee({"left": None, "right": None})

    store = _make_data_store(
        head_pos=[0.0, 1.7, 0.0],
        left_pos=[-0.2, 1.4, 0.3],
        right_pos=[0.2, 1.4, 0.3],
        right_buttons=[0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    )
    norm.normalize(store)  # B pins
    _set_buttons(store, right=[0.0] * 6)

    # Disconnect and wait for the activity timeout.
    _set_connection(store, connected=False)
    time.sleep(config.vr.calibration.stale_timeout_s + 0.1)
    result = norm.normalize(store)
    assert result.state == CalibrationState.WAITING

    # Reconnect -> still WAITING because auto-repin is disabled.
    _set_connection(store, connected=True)
    result = norm.normalize(store)
    assert result.state == CalibrationState.WAITING

    # Press B again -> READY.
    _set_buttons(store, right=[0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    result = norm.normalize(store)
    assert result.state == CalibrationState.READY


def test_auto_repin_does_not_go_active_without_a(config):
    """Auto-repin reaches READY, not ACTIVE."""
    norm = VRNormalizer(config.vr)
    norm.set_home_ee({"left": None, "right": None})

    store = _make_data_store(
        head_pos=[0.0, 1.7, 0.0],
        left_pos=[-0.2, 1.4, 0.3],
        right_pos=[0.2, 1.4, 0.3],
        right_buttons=[0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    )
    norm.normalize(store)  # B
    _set_buttons(store, right=[0.0] * 6)

    # Disconnect and reconnect without pressing A.
    _set_connection(store, connected=False)
    norm.normalize(store)
    _set_connection(store, connected=True)
    result = norm.normalize(store)
    assert result.state == CalibrationState.READY


def test_hard_reset_clears_calibration_state(config):
    """Explicit hard reset forgets calibration state."""
    norm = VRNormalizer(config.vr)
    norm.set_home_ee({"left": None, "right": None})

    store = _make_data_store(
        head_pos=[0.0, 1.7, 0.0],
        right_buttons=[0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    )
    norm.normalize(store)
    assert norm._was_calibrated

    norm._reset(hard=True)
    assert not norm._was_calibrated
    assert norm._needs_pin
    assert norm.state == CalibrationState.WAITING


def _quat_mul(a: list[float], b: list[float]) -> list[float]:
    """Hamilton product of wxyz quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]


def test_rotation_delta_uses_origin_frame_not_anchor_frame(config):
    """Anchor tilted 90° yaw at pin: a controller-local pitch must come out as
    a base-frame rotation about the axis the controller's X actually points to
    (ROS +X here), not about the anchor-frame axis."""
    import math

    norm = VRNormalizer(config.vr)
    norm.set_home_ee({
        "left": jaxlie.SE3.identity(),
        "right": jaxlie.SE3.identity(),
    })

    # Anchor: controller yawed 90° about VR-up (Y) at pin time.
    anchor_quat = [math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0]
    # Current: extra 0.3 rad pitch about the controller's local X.
    theta = 0.3
    local_pitch = [math.cos(theta / 2), math.sin(theta / 2), 0.0, 0.0]
    current_quat = _quat_mul(anchor_quat, local_pitch)

    store = _make_data_store(
        head_pos=[0.0, 1.7, 0.0],
        right_buttons=[0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    )
    # B-press pins the tilted anchor (identity head yaw -> origin = VR frame).
    with store._lock:
        store.right_pose = VRPose(
            position=[0.2, 1.4, 0.3], orientation_wxyz=anchor_quat,
            timestamp_s=time.monotonic(),
        )
    norm.normalize(store)
    _set_buttons(store, right=[0.0] * 6)
    norm.normalize(store)

    _set_buttons(store, right=[0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    result = norm.normalize(store)
    assert result.state == CalibrationState.ACTIVE

    with store._lock:
        store.right_pose = VRPose(
            position=[0.2, 1.4, 0.3], orientation_wxyz=current_quat,
            timestamp_s=time.monotonic(),
        )
    result = norm.normalize(store)

    # Expected: anchor's local X in VR world is (0,0,-1); the axis map sends
    # that to ROS +X, so the target is a theta rotation about ROS +X.
    import jax.numpy as jnp
    expected = jaxlie.SO3(jnp.array([math.cos(theta / 2), math.sin(theta / 2), 0.0, 0.0]))
    q_err = result.right.rotation().inverse() @ expected
    angle = 2 * math.acos(min(abs(float(q_err.wxyz[0])), 1.0))
    assert angle < 1e-3, f"target rotation off by {math.degrees(angle):.2f} deg"


def test_home_ee_source_not_mutated_on_reset(config):
    """Regression: _reset must not clear the dict supplied via set_home_ee."""
    norm = VRNormalizer(config.vr)
    home_ee = {
        "left": jaxlie.SE3.identity(),
        "right": jaxlie.SE3.identity(),
    }
    norm.set_home_ee(home_ee)

    store = _make_data_store(
        head_pos=[0.0, 1.7, 0.0],
        left_pos=[-0.2, 1.4, 0.3],
        right_pos=[0.2, 1.4, 0.3],
        right_buttons=[0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    )
    norm.normalize(store)  # B pins
    assert norm._home_ee
    assert "left" in home_ee and "right" in home_ee

    # Disconnect triggers the soft _reset.
    _set_connection(store, connected=False)
    time.sleep(config.vr.calibration.stale_timeout_s + 0.1)
    norm.normalize(store)
    assert norm._was_calibrated  # soft reset kept calibration intent

    # The original source dict must still be intact.
    assert "left" in home_ee and "right" in home_ee

    # Reconnect auto-repins and restores _home_ee from the still-valid source.
    _set_connection(store, connected=True)
    result = norm.normalize(store)
    assert result.state == CalibrationState.READY
    assert "left" in norm._home_ee and "right" in norm._home_ee


def test_pilot_calibration_requires_both_controllers_and_a_separate_a_press(config):
    norm = VRNormalizer(config.vr, dagger_candidate=True)
    pin = [0.0] * 5 + [1.0]
    start = [0.0] * 4 + [1.0, 0.0]
    store = _make_data_store(
        head_pos=[0.0, 1.7, 0.0], left_pos=[-0.2, 1.4, 0.3]
    )

    store.update_buttons("right", pin, source_ns=1)
    assert norm.normalize(store).calibration_event is None
    store.update_buttons("right", start, source_ns=2)
    assert norm.normalize(store).state == CalibrationState.WAITING
    store.update_pose("right", [0.2, 1.4, 0.3], [1.0, 0.0, 0.0, 0.0])

    store.update_buttons("right", [0.0] * 4 + [1.0, 1.0], source_ns=3)
    result = norm.normalize(store)
    assert result.state == CalibrationState.READY
    assert result.calibration_event == ("calibrated", 3)
    assert result.left is None and result.right is None
    store.update_buttons("right", [0.0] * 6, source_ns=4)
    norm.normalize(store)
    store.update_buttons("right", start, source_ns=5)
    result = norm.normalize(store)
    assert result.state == CalibrationState.ACTIVE
    assert result.calibration_event == ("align", 5)
    assert result.left is not None and result.right is not None


def test_pilot_calibration_anchors_to_measured_arms_and_rejects_missing_state(config):
    import jax.numpy as jnp
    norm = VRNormalizer(config.vr, dagger_candidate=True)
    home_ee = {
        "left": jaxlie.SE3.from_translation(jnp.array([0.1, 0.2, 0.3])),
        "right": jaxlie.SE3.from_translation(jnp.array([0.1, -0.2, 0.3])),
    }
    measured_ee = {
        "left": jaxlie.SE3.from_translation(jnp.array([0.4, 0.25, 0.15])),
        "right": jaxlie.SE3.from_translation(jnp.array([0.45, -0.15, 0.1])),
    }
    norm.set_home_ee(home_ee)

    anchored_calls = []

    def provider(ds):
        joints = ds.get_latest_arm_joints(max_age_s=0.5)
        if "left" not in joints or "right" not in joints:
            return None
        anchored_calls.append(joints)
        return measured_ee

    norm.set_anchor_ee_provider(provider)

    store = _make_data_store(
        head_pos=[0.0, 1.7, 0.0],
        left_pos=[-0.2, 1.4, -0.3],
        right_pos=[0.2, 1.4, -0.3],
    )
    pin = [0.0] * 5 + [1.0]
    start = [0.0] * 4 + [1.0, 0.0]
    release = [0.0] * 6

    # Without measured arm joint states, B must refuse to calibrate instead of falling back to home.
    store.update_buttons("right", pin, source_ns=10)
    res = norm.normalize(store)
    assert res.state == CalibrationState.WAITING
    assert res.calibration_event is None
    assert not anchored_calls

    # NaN or short arm joint states are ignored.
    store.update_arm_joints("left", [0.1] * 6)
    store.update_arm_joints("right", [float("nan")] * 7)
    assert store.get_latest_arm_joints(max_age_s=0.5) == {}

    # Provide valid 7-joint (and 8-joint with gripper) arm feedback.
    store.update_arm_joints("left", [0.5, -0.2, 0.1, 1.9, -0.1, 0.0, -0.2])
    store.update_arm_joints("right", [-0.1, 0.2, 0.0, 1.2, 0.1, 0.2, 0.05, 0.0])
    store.update_buttons("right", release, source_ns=11)
    norm.normalize(store)
    store.update_buttons("right", pin, source_ns=12)
    res = norm.normalize(store)
    assert res.state == CalibrationState.READY
    assert res.calibration_event == ("calibrated", 12)
    assert len(anchored_calls) == 1
    assert len(anchored_calls[0]["left"]) == 7 and len(anchored_calls[0]["right"]) == 7

    # Pressing A with controllers stationary produces targets equal to measured_ee, not home_ee.
    store.update_buttons("right", release, source_ns=13)
    norm.normalize(store)
    store.update_buttons("right", start, source_ns=14)
    res = norm.normalize(store)
    assert res.state == CalibrationState.ACTIVE
    assert res.calibration_event == ("align", 14)
    assert jnp.allclose(res.left.translation(), measured_ee["left"].translation(), atol=1e-5)
    assert jnp.allclose(res.right.translation(), measured_ee["right"].translation(), atol=1e-5)
