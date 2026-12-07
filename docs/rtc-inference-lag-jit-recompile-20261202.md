# RTC inference lag: server-side XLA recompiles on varying `rtc_leftover` shapes

Date: 2026-12-02
Status: fixed, verified live on the robot machine (RTX 3090)

## Symptom

During a live run of `policy_node.py` against `serve_policy.py`
(`pi05_openarm_rohand_subtask_paired_can_160`), inference latency swung
between ~360 ms and 10–25 s, starving the 60 Hz control loop down to 0.1–2 Hz
until `arm_controller` disconnected:

```
[INFO] [pi05_policy_node]: subtask changed: 'reach for the can' (fresh)
  0.1 Hz | chunk step 1
[INFO] [pi05_policy_node]: infer 11879 ms, chunk 50 steps
[INFO] [pi05_policy_node]: infer 24042 ms, chunk 50 steps, rtc consumed 30, boundary jump 0.175 rad
  2.0 Hz | chunk step 1
[INFO] [pi05_policy_node]: infer 362 ms, chunk 50 steps
  47.4 Hz | chunk step 19
[INFO] [pi05_policy_node]: infer 17870 ms, chunk 50 steps, rtc consumed 30, boundary jump 0.074 rad
  0.8 Hz | chunk step 1
[INFO] [pi05_policy_node]: arm_controller disconnected
```

## Root cause

Not the network, not model size — **XLA recompilation of the whole pi05
sampler on the server**, triggered by changing input shapes:

1. `policy_node.py` sends `rtc_leftover = old_chunk[call_idx:]`, whose length
   is however many chunk steps remained when the refill fired. After any stall
   the loop starves, the refill fires at a different chunk index, and the
   leftover arrives with a new length.
2. The server passed that array straight into `model.sample_actions`, wrapped
   in plain `jax.jit` (`openpi/src/openpi/shared/nnx_utils.py`). JIT caches on
   input *shapes*, so every new leftover length compiled a fresh sampler —
   extra expensive for the RTC variant because it traces a `jax.vjp` backward
   through the denoiser (`openpi/src/openpi/models/pi0.py`).
3. A second static axis: a client-supplied `subtask` flips the static
   `forced_subtask` field (`openpi/src/openpi/policies/policy.py`), so
   fresh-decode and cached-subtask calls are separate traces. `warmup_rtc.py`
   had only pre-compiled one combination (decode + 15-step leftover).

Mapping to the log:

| call | latency | what compiled |
|---|---|---|
| 1st | 11.9 s | no-RTC + fresh decode (first call ever) |
| 2nd | 24 s | RTC with leftover 49 steps (fired at chunk step 1) + cached subtask |
| 3rd | 362 ms | no-RTC fresh decode — trace already warm; proof the model is fast |
| 4th | 17.9 s | leftover 15 steps *with* subtask (warmup covered 15 only *without*) |

The failure self-reinforces: while a 20 s compile blocks the websocket, the
loop starves, the next refill fires at yet another chunk index → another
unseen leftover length → another compile.

## Fix

- `openpi/src/openpi/policies/policy.py` (`_extract_rtc_kwargs`): pad
  `rtc_leftover` to the model's action horizon (repeat the last step) or
  truncate to it before it reaches the jitted sampler, so the input shape is
  always `[action_horizon, action_dim]`. Padding with the last step is safe:
  `rtc_delay` is capped at `len(leftover) - 1`, so the weight-1 guidance
  region never reaches the padded tail.
- `policy_node.py` (and the gesture-trigger variant): `--infer-margin`
  default 15 → 25 steps (~400 ms at 60 Hz, covers a ~300 ms inference with
  headroom). Deploy scripts already pass `--infer-margin 30` explicitly.
- `warmup_rtc.py`: fires a second request carrying a `subtask` key so the
  cached-subtask trace is pre-compiled too.

## Verification (2026-12-02, robot machine)

Restarted the server, ran `warmup_rtc.py` (both RTC traces compiled in 80 s,
one attempt), then fired live inferences with varying leftovers:

```
leftover=49 subtask=no  -> 716 ms
leftover= 7 subtask=yes -> 267 ms
leftover=33 subtask=no  -> 698 ms
leftover=15 subtask=yes -> 258 ms
leftover= 1 subtask=no  -> 694 ms
```

All sub-second regardless of length or subtask mode. Before the fix, each new
length cost a 10–25 s compile.

Note: the first call after a server restart is still a one-time ~12 s compile;
`warmup_rtc.py` in the deploy scripts absorbs it before the robot moves.
