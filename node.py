"""
node.py
=======
Wraps a SimPy Resource around each physical/virtual compute node.

WHY a SimPy Resource instead of a closed-form queuing formula?
Papers like Paper 4 derive closed-form M/M/c queuing delay (their eq. 10-11)
because they need it inside a *convex optimisation* problem. We don't --
we're running a discrete-event simulation, so we let contention for the
node's `cores` naturally produce queuing delay by making tasks actually wait
for a free core. This is more faithful to a live system and is precisely
why the brief specifies SimPy over an analytical model.
"""

import simpy

from config import NodeSpec


class ComputeNode:
    """
    A compute node backed by a simpy.Resource with `spec.cores` slots.
    Each task that lands here must acquire one core-slot for the duration
    of its processing time; if all cores are busy, the task queues -- and
    that wait time IS the queuing delay we report.
    """

    def __init__(self, env: simpy.Environment, name: str, spec: NodeSpec):
        self.env = env
        self.name = name
        self.spec = spec
        # capacity = number of tasks this node can genuinely run in parallel.
        # We use a PriorityResource (not a plain Resource) because mixing
        # latency-critical microservices with long-running AI tasks in one
        # FIFO queue causes severe head-of-line blocking: a single AI task
        # holding a core for hundreds of ms will stall every microservice
        # queued behind it. Real edge schedulers avoid this with QoS-class
        # priority queuing, so waiting microservices jump ahead of waiting
        # AI tasks (this does NOT preempt a task already running -- only
        # affects queue ordering, which is the standard, non-preemptive
        # notion of priority scheduling used in the offloading literature).
        self.resource = simpy.PriorityResource(env, capacity=spec.cores)
        # running tallies, useful both for metrics and for RL state later
        self.tasks_completed = 0
        self.total_busy_time_ms = 0.0

        # Per-core "free at" timestamps (sim-time ms). Maintained by the
        # simulator every time a task actually starts processing here,
        # regardless of which scheduler chose it. This is bookkeeping, not
        # a scheduling decision -- it exists so the Oracle scheduler
        # (oracle_scheduler.py) can PREDICT completion times before
        # committing to a node, the way a scheduler with perfect state
        # visibility would. See oracle_scheduler.py for how it's used.
        self.core_free_times = [0.0] * spec.cores

    @property
    def queue_length(self) -> int:
        """Number of tasks currently waiting (not yet holding a core).
        This is exactly the kind of live load signal an RL agent's
        observation space will need in Phase 2."""
        return len(self.resource.queue)

    @property
    def utilization(self) -> float:
        """Fraction of cores currently busy -- another natural RL state
        feature (and useful for sanity-checking the sim isn't over/under
        loaded)."""
        return self.resource.count / self.spec.cores