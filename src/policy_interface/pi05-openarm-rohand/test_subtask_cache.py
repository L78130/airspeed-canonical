"""Offline test for the policy node's subtask cache (no ROS, no robot, no server).

Drives the exact helper policy_node.py uses (`infer_with_subtask`) with a fake
policy that behaves like a subtask-stage server: it decodes a "subtask" when the
request has none, and echoes the request's subtask (skip-decode) when it has one.

Run:  ~/.venv/openpi/bin/python test_subtask_cache.py   (any python3 works)
"""

import numpy as np

from subtask_cache import SOURCE_CACHED, SOURCE_FRESH, SOURCE_NONE, SubtaskCache, infer_with_subtask


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class FakePolicy:
    """Subtask-stage server stand-in: decode when obs has no subtask, else echo it."""

    def __init__(self, timeline):
        # timeline: frame index -> subtask text the decoder would produce
        self.timeline = timeline
        self.calls = []  # (decoded? bool, subtask in request, subtask in response)

    def infer(self, obs):
        sent = obs.get("subtask")
        if sent is None:
            text = self.timeline.get(len(self.calls), "reach for the can")
        else:
            text = sent
        self.calls.append((sent is None, sent, text))
        return {"actions": np.zeros((2, 20), dtype=np.float32), "subtask": text}

    @property
    def n_decoded(self):
        return sum(1 for decoded, _, _ in self.calls if decoded)


def run(schedule, interval, timeline=None):
    """Replay (time, obs) pairs through the cache; return the fake policy."""
    clock = FakeClock()
    cache = SubtaskCache(interval)
    policy = FakePolicy(timeline or {})
    for t, obs in schedule:
        clock.t = t
        _, text, source = infer_with_subtask(policy, obs, cache, clock)
        obs["_result"] = (text, source)
    return policy


def test_reuse_within_interval():
    schedule = [(t, {"prompt": "grasp can into bowl"}) for t in (0.0, 0.3, 0.6, 0.9)]
    policy = run(schedule, interval=1.0)
    assert [c[0] for c in policy.calls] == [True, False, False, False], policy.calls
    assert [c[1] for c in policy.calls] == [None, "reach for the can", "reach for the can", "reach for the can"]
    assert [obs["_result"][1] for _, obs in schedule] == [SOURCE_FRESH, SOURCE_CACHED, SOURCE_CACHED, SOURCE_CACHED]
    assert policy.n_decoded == 1


def test_expiry_redecodes_and_reuse_does_not_extend_lifetime():
    # Reuse at 0.9 must not push the deadline: 1.05 still decodes.
    schedule = [(t, {"prompt": "p"}) for t in (0.0, 0.9, 1.05, 1.3, 2.2)]
    policy = run(schedule, interval=1.0)
    assert [c[0] for c in policy.calls] == [True, False, True, False, True], policy.calls
    assert policy.n_decoded == 3


def test_interval_zero_is_old_behavior():
    schedule = [(t, {"prompt": "p"}) for t in (0.0, 0.05, 0.1)]
    policy = run(schedule, interval=0.0)
    assert all(c[0] for c in policy.calls), policy.calls
    assert all("subtask" not in obs for _, obs in schedule)
    assert [obs["_result"][1] for _, obs in schedule] == [SOURCE_FRESH] * 3


def test_decode_changes_subtask_and_logs_once():
    logs = []
    clock = FakeClock()
    cache = SubtaskCache(1.0, log=logs.append)
    timeline = {0: "reach for the can", 1: "grasp the can", 2: "grasp the can"}
    policy = FakePolicy(timeline)
    obs = {"prompt": "p"}
    for t in (0.0, 1.1, 2.2):
        clock.t = t
        infer_with_subtask(policy, obs, cache, clock)
    assert logs == ["subtask changed: 'reach for the can' (fresh)",
                    "subtask changed: 'grasp the can' (fresh)"], logs


def test_log_reports_cached_source():
    logs = []
    clock = FakeClock()
    cache = SubtaskCache(1.0, log=logs.append)
    policy = FakePolicy({0: "reach for the can", 1: "grasp the can"})
    clock.t = 0.0
    infer_with_subtask(policy, {"prompt": "p"}, cache, clock)
    clock.t = 0.5  # cached subtask is now stale in the fake world: server would change it
    policy.timeline[1] = "grasp the can"
    infer_with_subtask(policy, {"prompt": "p"}, cache, clock)
    assert logs == ["subtask changed: 'reach for the can' (fresh)"], logs  # cached reuse, same text


def test_old_server_without_subtask_stays_inert():
    class NoSubtaskPolicy:
        def __init__(self):
            self.obs = []

        def infer(self, obs):
            self.obs.append(dict(obs))
            return {"actions": np.zeros((2, 20), dtype=np.float32)}

    clock = FakeClock()
    cache = SubtaskCache(1.0)
    policy = NoSubtaskPolicy()
    sources = []
    for t in (0.0, 0.2, 1.5):
        clock.t = t
        _, text, source = infer_with_subtask(policy, {"prompt": "p"}, cache, clock)
        sources.append((text, source))
    assert sources == [(None, SOURCE_NONE)] * 3
    assert all("subtask" not in obs for obs in policy.obs)


def test_will_decode_empty_cache():
    # Covers both "cache disabled" and "non-subtask server never fills it".
    clock = FakeClock()
    cache = SubtaskCache(1.0)
    assert cache.will_decode(clock()) is True
    assert cache.will_decode(1e6) is True


def test_will_decode_false_right_after_fresh_decode():
    clock = FakeClock()
    cache = SubtaskCache(1.0)
    infer_with_subtask(FakePolicy({}), {"prompt": "p"}, cache, clock)
    assert cache.will_decode(0.0) is False
    assert cache.will_decode(0.99) is False


def test_will_decode_true_after_interval_passed():
    clock = FakeClock()
    cache = SubtaskCache(1.0)
    policy = FakePolicy({})
    infer_with_subtask(policy, {"prompt": "p"}, cache, clock)
    infer_with_subtask(policy, {"prompt": "p"}, cache, clock)  # in-interval reuse must not extend
    assert cache.will_decode(1.0) is True  # deadline counts from the last decode


def test_will_decode_interval_zero_always_true():
    clock = FakeClock()
    cache = SubtaskCache(0.0)
    policy = FakePolicy({})
    assert cache.will_decode(0.0) is True
    infer_with_subtask(policy, {"prompt": "p"}, cache, clock)
    assert cache.will_decode(0.0) is True
    assert cache.will_decode(5.0) is True


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("all subtask-cache tests passed")
