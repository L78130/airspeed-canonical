"""Subtask cache for the pi0.5 subtask-stage policy node ("1 s refresh", minimal Ke Wang-style).

A subtask-stage server decodes the subtask text before denoising (~0.5 s per
call). Caching that text on the client and sending it back as obs["subtask"]
turns every replan inside `refresh_interval` seconds into a skip-decode call,
and keeps the low-level condition identical across consecutive action chunks
(no reach/grasp flip at the chunk boundary caused by re-decoding).

The lifetime counts from the last *decode*, not from the last reuse: reusing a
cached text does not extend it, so the server still re-decodes every
`refresh_interval` seconds of wall time.

`refresh_interval = 0` disables the cache — every replan decodes (old behavior).
A server whose policy has no subtask stage simply never returns a subtask, so
the cache stays empty; `will_decode` remains true so the control loop uses the
larger fresh-decode refill margin.

No ROS imports here: policy_node.py owns the ROS side, test_subtask_cache.py
drives this module with a fake policy.
"""

import time

SOURCE_FRESH = "fresh"    # this call's subtask came from a server decode
SOURCE_CACHED = "cached"  # this call sent a cached subtask (server skipped decoding)
SOURCE_NONE = "none"      # the response carried no subtask (non-subtask server)


class SubtaskCache:
    def __init__(self, refresh_interval: float = 1.0, log=None) -> None:
        self.refresh_interval = float(refresh_interval)
        self._log = log or (lambda _msg: None)
        self._text: str | None = None
        self._stamp = 0.0
        self._announced: str | None = None

    @property
    def enabled(self) -> bool:
        return self.refresh_interval > 0

    def note(self, msg: str) -> None:
        self._log(msg)

    def age(self, now: float) -> float | None:
        """Seconds since the last fresh response, if the cache has text."""
        if not self.enabled or self._text is None:
            return None
        return now - self._stamp

    def will_decode(self, now: float) -> bool:
        """Return whether a call starting now would need to decode a subtask."""
        return not self.enabled or self._text is None or (now - self._stamp) >= self.refresh_interval

    def attach(self, obs: dict, now: float) -> str | None:
        """Add obs["subtask"] if a cached subtask is younger than the interval.

        Returns the text attached, or None (no cache / disabled / expired) so the
        server decodes a new one.
        """
        if not self.enabled or self._text is None:
            return None
        if now - self._stamp >= self.refresh_interval:
            return None
        obs["subtask"] = self._text
        return self._text

    def update(self, text: str | None, now: float, source: str) -> str | None:
        """Record the subtask the response reported; log a line when it changes."""
        if text is None:
            return None
        text = str(text)
        self._text = text
        if source != SOURCE_CACHED:
            self._stamp = now  # a real decode: the cache is fresh again
        if text != self._announced:
            self._announced = text
            self._log(f"subtask changed: {text!r} ({source})")
        return text


def infer_with_subtask(policy, obs: dict, cache: SubtaskCache, clock=time.monotonic, *, force_fresh=False):
    """Attach a fresh cached subtask, run the policy, refresh the cache.

    Returns (result, subtask_text, source) with source in {"fresh", "cached", "none"}.
    """
    attached = None if force_fresh else cache.attach(obs, clock())
    result = policy.infer(obs)
    text = result.get("subtask")
    if text is None:
        source = SOURCE_NONE
    else:
        source = SOURCE_CACHED if attached is not None else SOURCE_FRESH
        if attached is not None and str(text) != attached:
            cache.note(f"subtask echo mismatch: sent {attached!r}, response {str(text)!r}")
    cache.update(text, clock(), source)
    return result, text, source
