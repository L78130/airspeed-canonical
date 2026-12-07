# ROH can2/can3 Sudden Dropout — USB Hub Bad Connection (2026-12-03)

Symptom: the PCAN-USB adapter on can2 (ROH hand bus) "turns itself off" —
RX/TX LEDs go dark, the hand stops responding, and mid-run logs show:

```
[rohand] CAN receive error: Error receiving: Network is down [Error Code 100]
[rohand] CAN receive error: Error receiving: No such device [Error Code 19]
[rohand] CAN send failed, error: Failed to transmit: No such device or address [Error Code 6]
RuntimeError: HAND_SetFingerPosAll failed: err=255
[ERROR] [pi05_policy_node]: stale observation (0.51s) — halting command stream
```

## Root cause

Both ROH hand dongles (0c72:000c) share USB port `usb1/1-3` (hub ports
1-3.1 / 1-3.2). A **bad USB hub connection** drops the link; the kernel
removes the netdev (ENODEV) and re-enumerates the adapter a moment later.
Every re-enumeration wipes all SocketCAN config — the interface comes back
DOWN, no bitrate, `restart-ms 0` — so the LEDs stay dark and every send/
recv fails until `ip link` is re-run. Software is innocent: python-can's
SocketCAN backend never toggles link state, and the policy node contains no
CAN code at all (ROS2 topics only).

Evidence from the live machine:

- `can2` re-created 2026-12-03 14:17:59, again at 14:45:44 (ifindex 26→32);
  USB device numbers climbed 105→110/111 = repeated re-enumerations.
- can0/can1 (PCAN-USB Pro FD arms, direct port) never re-enumerated and
  stayed UP/ERROR-ACTIVE.
- `ip -details link show can2` after dropout: `state STOPPED, restart-ms 0`,
  no bitrate — factory-fresh interface.
- Wire-level check with candump: request frames (ID 0x002, `55 AA…`) go out
  clean at 1 Mbps with zero error frames, no replies (ID 0x001) return.
- The policy-node "stale observation — halting command stream" is the
  watchdog (`policy_node.py:517-524`) firing correctly after the roh driver
  dies — symptom, not cause.

## Fix

1. **Change the hub / move the dongles to a direct motherboard USB port**
   (or a powered hub). Reseat the cable; verify with
   `sudo dmesg | grep -iE "usb|disconnect" | tail -30` that disconnect
   events stop.
2. After any dropout, config is wiped — bring the bus back:
   ```bash
   sudo ip link set can2 type can bitrate 1000000 restart-ms 100
   sudo ip link set can2 up   # same for can3
   ```
   or rerun `sudo bash src/robot_interface/openarm/roh-hand-ros2-adaptor/launch/setup_can.sh`
   (briefly downs can0/can1 during renaming — only when arms are idle).
3. **Verify left/right after every re-enumeration**: the two dongles are
   identical, can2/can3 assignment follows enumeration order and can swap
   (caveat in `setup_can.sh:12-13`).
4. If the hand ACKs frames (TEC stays 0) but still returns all-null
   telemetry after the link is back, power-cycle the hand (24V off, 5 s,
   on) — wedged firmware state, per `RUNNING_THE_DEX_HAND.md` §9.

## Hardening (optional)

Add a udev rule so a dropout self-heals instead of needing manual
recovery, e.g. run `ip link set $env{INTERFACE} type can bitrate 1000000
restart-ms 100` + `ip link set up` on `add` for `ID_MODEL_ID=000c`
interfaces. Even with this, a mid-run dropout still halts that deploy run
(the stale-observation watchdog stops on lost joint states) — the real fix
is making the USB link stop dropping.
