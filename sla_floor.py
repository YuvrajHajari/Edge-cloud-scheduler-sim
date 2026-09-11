"""
sla_floor.py
=============
Neither RL agent trained so far had any explicit penalty for letting
deadline misses run away, only the joint cost term (which blends latency
and energy, and can in principle tolerate a worse latency if the energy
savings look good enough). This module adds a hard floor on top of that:
if the agent's own recent decisions have been missing deadlines more often
than a fixed cap, any further action that would ALSO miss its deadline
gets a large additional penalty, regardless of how good it looks on pure
cost.

This is deliberately a small, bolt-on piece rather than a rewrite of the
reward function used elsewhere in the project. It tracks a rolling window
of "would this action's predicted latency have met the task's deadline"
outcomes and only engages once that rolling rate crosses the cap, so it
stays out of the way under normal operation (where miss rates are already
low) and only bites when things are already going wrong, exactly the
regime an SLA guarantee is meant to protect.
"""

from collections import deque


class SLAFloor:
    """
    Mixed into a scheduler via composition (not inheritance) so it can be
    attached to the tabular agent, the DQN agent, or anything else that
    computes a predicted latency per candidate action.

    window_size:  how many recent decisions the rolling miss rate is
                  computed over.
    miss_rate_cap: the rolling miss rate has to exceed this before the
                   floor engages at all.
    penalty:      the flat penalty added (as positive cost, i.e.
                   subtracted from reward) once the floor is active AND
                   the action under consideration would itself miss its
                   deadline.
    """

    def __init__(self, window_size: int = 50, miss_rate_cap: float = 0.10, penalty: float = 5.0):
        self.window_size = window_size
        self.miss_rate_cap = miss_rate_cap
        self.penalty = penalty
        self._recent_outcomes = deque(maxlen=window_size)

    @property
    def rolling_miss_rate(self) -> float:
        if not self._recent_outcomes:
            return 0.0
        return 1.0 - (sum(self._recent_outcomes) / len(self._recent_outcomes))

    def record(self, deadline_met: bool):
        """Call once per decision with whether the PREDICTED latency for
        the action actually taken would have met its deadline."""
        self._recent_outcomes.append(deadline_met)

    def adjusted_reward(self, base_reward: float, predicted_deadline_met: bool) -> float:
        """Applies the floor penalty if the rolling miss rate is already
        over the cap and this particular action would also miss."""
        if self.rolling_miss_rate > self.miss_rate_cap and not predicted_deadline_met:
            return base_reward - self.penalty
        return base_reward