# ROH hand: contact latch deadlock — hand won't open on trigger release

Date: 2026-10-29
Status: fixed 2026-10-29 (driver latch semantics + fail-fast + log level)
Component: `src/robot_interface/openarm/roh-hand-ros2-adaptor/roh_hand_driver.py` (contact latch), `roh_gesture_fsm.py` (release path)

## Symptom

Grasp a can, squeeze too tight, let go of the trigger — the hand sometimes
stays closed. Only the right-B open button recovers it.

## Root cause (confirmed by logs)

The contact latch (`RohHandDriver._contact_stop`) records the tripped finger
indices. Release requires every tripped finger's next command to retreat
`2 * send_delta` (2620 counts) below the recorded stop target, or an all-zeros
command (`roh_hand_driver.py:183-204`).

In five-finger mode, thumb_root (index 5) is at **65000 in both ready and
grasp poses** (`third_party/wrappers/roh_gesture_controller.py:81-82`) — it
never moves with the trigger. If thumb_root trips (a hard squeeze presses the
can against the thumb side; static position + current ≥ 250 mA is exactly the
stall signature in `_evaluate_poll`), the retreat condition becomes
`65000 <= 65000 - 2620` — impossible. Trigger release bottoms out at the ready
pose, not all-zeros, so the escape hatch never fires either. The latch is
stuck until the B button sends an all-zeros "open".

The driver docstring claims constant-pose fingers "do not block the release" —
true only while they don't trip. The test suite covers thumb_root *not*
tripping (`tests/test_roh_hand_driver.py:69`); nothing covers it tripping.

## Evidence

`logs/roh_hand_node.log`, right hand:

- 2026-10-28 ~16:59 run, line 13: `contact stop — fingers [5] currents
  {5: 323} mA` followed by 4 s of `command rejected: contact latch active`.
  Thumb_root tripped alone at 323 mA; trigger releases rejected. Line 4 of the
  same run: `fingers [0, 5]` — even one constant-pose finger in the mask
  deadlocks the whole latch.
- 2026-10-29 ~11:56 run: 20 contact stops over ~4 min, each followed by ~3 s
  of rejected commands. Thumb_root never tripped this run — all stops are
  finger 0 / multi-finger, which clear once the trigger is fully released
  (thumb travel 45000 counts satisfies the 2620-count hysteresis for trips
  above trigger ≈ 0.06). This is the "sometimes" in the symptom: stuck only
  when thumb_root is in the tripped set.
- Thumb (finger 0) regularly exceeds 1000 mA against the 250 mA threshold;
  hard squeezes trip the latch every grasp. Expected.
- 2026-10-29 15:13–15:15 run (policy session "grasp can and put it into the
  bowl", captured in `~/.ros/log/python_1989731_1793258002354.log` — the
  adaptor-local `logs/roh_hand_node.log` was NOT written this run): `command
  rejected: contact latch active` continuously 15:14:39→15:14:48 (~9 s, ten
  1/s-throttled warnings), then at 15:15:35 telemetry reads failed >2 s and
  the node's fail-fast fired. Caveats:
  - no `contact stop` line was captured this run (the driver's Python-logging
    WARNINGs go to plain stdout; this launch only captured rclpy output), so
    the tripped finger set is unknown — but ~9 s of rejection is longer than
    any self-clearing episode in the 11:56 run (~3 s), consistent with a
    deadlocked latch.
  - the fail-fast `raise SystemExit(2)` did not stop the node: the
    "telemetry reads failing" ERROR repeats every 33 ms until 15:16 —
    SystemExit inside a MultiThreadedExecutor timer callback does not
    terminate the process. Separate bug (D10 fail-fast is ineffective under
    the multi-threaded executor).
- 2026-10-29 15:36 — **live reproduction with stdout captured**
  (`logs/roh_hand_node.log` via tee): at 15:36:12 the latch tripped on
  fingers `[0, 2, 3, 4]` (currents 825–1152 mA); the trigger release cleared
  that latch (release logged at INFO, not captured), and within the same
  second the monitor re-tripped on **`fingers [5]` alone at 408 mA** —
  thumb_root pressing the can while the other fingers retreated. Commands
  were then rejected for ~7 s (15:36:12→15:36:19) until the B button cleared
  it. This is the full deadlock mechanism in one trace: normal fingers can
  retreat and clear, thumb_root cannot.

Note: `contact latch released by retreat command` is logged at INFO and does
not appear in the captured log (WARNING-level capture), so clears are not
visible in these logs.

## Contributing causes (fix together)

1. **Early trip + small travel = unsatisfiable hysteresis (general case).**
   Release needs `t_trip * (grasp - ready) >= 2620` counts per tripped finger.
   In pinch mode thumb_root travels only 11000 counts (45000→56000), so a trip
   at trigger < 0.24 also deadlocks. Not yet observed in logs, latent.
2. **All-zeros escape hatch unreachable from the trigger.** Only the open
   button produces it. Trigger release can never clear a latch whose retreat
   math fails.
3. **Stop target is the commanded target, not the actual contact position**
   (`_stop_target_counts = _last_target_counts`). A fast squeeze inflates it,
   making the protection permissive in the re-close direction.
4. **Firmware stall retry fights the latch.** While latched, the driver
   rejects new commands, so firmware keeps re-driving the old closed target
   every `firmware_stall_retry_ms` (500 ms), pressing the can continuously.

## Fix applied (2026-10-29)

- `roh_hand_driver.py` — latch release condition changed from "every tripped
  finger must retreat 2*send_delta below its stop target" to "no tripped
  finger may be commanded past its stop target". A compliant command (e.g.
  trigger release to the ready pose) clears the latch even when a tripped
  finger cannot move. Re-closing past the stop re-trips via the monitor
  within ~2 poll intervals (~100 ms). Latch release now logged at WARNING so
  clears are visible in field logs.
- `roh_hand_node.py` — telemetry fail-fast now `os._exit(2)` instead of
  `raise SystemExit(2)`, which did not terminate the process under
  MultiThreadedExecutor.
- `tests/test_roh_hand_driver.py` — added regression test: thumb_root
  tripped alone, trigger release to ready pose clears the latch. 13/13 pass.
