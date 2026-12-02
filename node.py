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

import bisect
import dataclasses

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

        # --- v2 exact bookkeeping (used by predictor.py and v2 policies) ---
        # pending: task_id -> (arrival_at_node_ms, proc_ms, priority, seq)
        #   for every task COMMITTED to this node (decision made) that has
        #   not yet been granted a core -- including tasks still in transit.
        # running_ends: task_id/phantom key -> end time of work currently
        #   holding a core (real tasks and disruption phantoms alike).
        self.pending = {}
        self.running_ends = {}
        self.seized_cores = 0          # cores held by an active disruption
        self.running_count = [0, 0]    # real tasks holding a core, by priority (0=micro, 1=AI)
        # Per-class pending lists sorted by (arrival_at_node, seq): FIFO order
        # within a class, which is all the priority replay needs (predictor.py).
        self.pending_lists = ([], [])
        self.pending_n = [0, 0]
        self.pending_work = [0.0, 0.0]
        self.bw_factor = 1.0           # multiplicative bandwidth factor (link degradation)
        self.extra_delay_ms = 0.0      # additive propagation delay (link degradation)
        self._seq = 0

    def effective_spec(self) -> NodeSpec:
        """The spec as it currently behaves, including any live link
        degradation. Identical object to self.spec when the link is healthy,
        so legacy code paths are bit-for-bit unchanged."""
        if self.bw_factor == 1.0 and self.extra_delay_ms == 0.0:
            return self.spec
        return dataclasses.replace(
            self.spec,
            bandwidth_mbps=self.spec.bandwidth_mbps * self.bw_factor,
            prop_delay_ms=self.spec.prop_delay_ms + self.extra_delay_ms,
        )

    @property
    def available_cores(self) -> int:
        """Cores not taken away by an active disruption."""
        return self.spec.cores - self.seized_cores

    def backlog_ms(self, priority=None) -> float:
        """Total committed-but-not-started processing work (ms) on this
        node, optionally restricted to one priority class."""
        if priority is None:
            return self.pending_work[0] + self.pending_work[1]
        return self.pending_work[priority]

    def pending_count(self, priority=None) -> int:
        if priority is None:
            return self.pending_n[0] + self.pending_n[1]
        return self.pending_n[priority]

    def commit(self, task_id, arrival_at_node, proc, priority):
        seq = self.next_seq()
        self.pending[task_id] = (arrival_at_node, proc, priority, seq)
        bisect.insort(self.pending_lists[priority], (arrival_at_node, seq, proc, task_id))
        self.pending_n[priority] += 1
        self.pending_work[priority] += proc

    def grant(self, task_id):
        arrival, proc, priority, seq = self.pending.pop(task_id)
        lst = self.pending_lists[priority]
        if lst and lst[0][3] == task_id:
            lst.pop(0)
        else:  # tie at identical arrival times -> remove explicitly
            lst.remove((arrival, seq, proc, task_id))
        self.pending_n[priority] -= 1
        self.pending_work[priority] -= proc

    def next_seq(self) -> int:
        self._seq += 1
        return self._seq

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