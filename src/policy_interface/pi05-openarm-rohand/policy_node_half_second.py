#!/usr/bin/env python3
"""Run the existing RTC policy with an early, buffer-aware subtask refresh."""

import math
import time

from policy_node import PolicyNode, main
from subtask_cache import infer_with_subtask


class HalfSecondPolicyNode(PolicyNode):
    def __init__(self, args):
        if not 0 < args.subtask_prefetch_age < args.subtask_refresh_interval:
            raise ValueError("subtask prefetch age must be positive and below the cache expiry")
        if not math.isfinite(args.fresh_infer_budget_s) or args.fresh_infer_budget_s <= 0:
            raise ValueError("fresh inference budget must be finite and positive")
        if not math.isfinite(args.action_hz) or args.action_hz <= 0:
            raise ValueError("action rate must be finite and positive")
        self._fresh_margin = math.ceil(args.fresh_infer_budget_s * args.action_hz)
        super().__init__(args)
        self.get_logger().info(
            f"subtask eligible after {args.subtask_prefetch_age:.2f}s; "
            f"early decode needs at least {self._fresh_margin} buffered actions; "
            f"cache expires after {args.subtask_refresh_interval:.2f}s"
        )

    def _build_run_meta(self, args) -> dict:
        meta = super()._build_run_meta(args)
        meta["fresh_infer_margin"] = self._fresh_margin
        return meta

    def _early_refresh_eligible(self) -> bool:
        age = self._subtask_cache.age(time.monotonic())
        return age is not None and age >= self.args.subtask_prefetch_age

    def _refill_due(self, remaining_actions: int) -> bool:
        if super()._refill_due(remaining_actions):
            return True
        if not self._early_refresh_eligible():
            return False
        # Open an earlier refill window only when its full time budget remains.
        # If the worker misses it, the ordinary <= margin trigger still applies.
        return remaining_actions == self._fresh_margin

    def _infer_policy(self, obs: dict, remaining_actions: int):
        force_fresh = remaining_actions >= self._fresh_margin and self._early_refresh_eligible()
        # A normal call still decodes at startup or after cache expiry. This
        # bounds reuse when an early refill window never becomes available.
        return infer_with_subtask(self._policy, obs, self._subtask_cache, force_fresh=force_fresh)


def configure_parser(parser):
    parser.description = __doc__
    parser.add_argument("--subtask-prefetch-age", type=float, default=0.5,
                        help="cache age (s) at which an early fresh decode becomes eligible")
    parser.add_argument("--fresh-infer-budget-s", type=float, default=0.55,
                        help="buffer time (s) required to request a fresh decode before cache expiry")


if __name__ == "__main__":
    main(HalfSecondPolicyNode, configure_parser=configure_parser)
