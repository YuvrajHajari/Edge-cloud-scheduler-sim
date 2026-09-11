"""
simulator.py
============
Orchestrates one full simulation run: builds the node topology, starts the
Poisson workload generators, routes each arriving task through a scheduler,
executes it on a SimPy resource, and records the full latency/energy
breakdown onto the Task object. Scheduler-agnostic by design.
"""

import random
import simpy

from config import NODE_SPECS, DEFAULT_SIM_CONFIG, SimConfig, TaskType
from node import ComputeNode
from generator import start_generators
from schedulers import BaseScheduler


class NetworkSimulator:
    def __init__(self, scheduler: BaseScheduler, cfg: SimConfig = DEFAULT_SIM_CONFIG,
                 seed: int = None, monitor_interval_ms: float = None, disruptions: list = None):
        """
        disruptions: optional list of (node_name, start_ms, end_ms, reduced_capacity)
        tuples. At start_ms, (original_cores - reduced_capacity) "phantom"
        high-priority requests seize that many cores on the named node and
        hold them until end_ms, simulating a partial node failure/capacity
        loss without needing to forcibly evict already-running tasks (which
        would be unrealistic). Real tasks simply see fewer available cores
        for the disruption's duration.
        """
        self.cfg = cfg
        self.rng = random.Random(seed if seed is not None else cfg.random_seed)
        self.env = simpy.Environment()
        self.scheduler = scheduler

        self.nodes = {
            name: ComputeNode(self.env, name, spec)
            for name, spec in NODE_SPECS.items()
        }

        self.completed_tasks = []
        self.timeseries = []
        self._monitor_interval_ms = monitor_interval_ms
        self.disruptions = disruptions or []

    def _on_arrival(self, task):
        self.env.process(self._execute_task(task))

    def _execute_task(self, task):
        node_name = self.scheduler.choose_node(task, self.nodes)
        node = self.nodes[node_name]
        spec = node.spec

        tx_delay = task.transmission_delay_ms(spec)
        proc_delay = task.processing_delay_ms(spec)

        # Commit this task's slot in the VIRTUAL schedule immediately, at
        # decision time, rather than waiting for the real SimPy resource
        # grant to resolve. This matters: if we only updated core_free_times
        # once a task actually started processing, a large backlog of
        # already-queued-but-not-yet-granted tasks would be invisible to
        # this bookkeeping, and a predictive scheduler (Oracle, Q-Learning's
        # reward) would keep seeing a falsely "soon free" slot and keep
        # piling more tasks onto an already saturated node. Committing here
        # makes core_free_times a proper running projection: each new
        # commitment extends the chosen slot from wherever the LAST
        # committed task on that slot left off, not from real-time
        # completion. Real execution below is unaffected and still goes
        # through SimPy's actual priority-queued resource.
        arrival_at_node = self.env.now + tx_delay
        idx = node.core_free_times.index(min(node.core_free_times))
        virtual_start = max(arrival_at_node, node.core_free_times[idx])
        node.core_free_times[idx] = virtual_start + proc_delay

        yield self.env.timeout(tx_delay)

        priority = 0 if task.task_type == TaskType.MICROSERVICE else 1
        queue_enter_time = self.env.now
        with node.resource.request(priority=priority) as req:
            yield req
            queue_delay = self.env.now - queue_enter_time
            yield self.env.timeout(proc_delay)

        task.assigned_node = node_name
        task.tx_delay_ms = tx_delay
        task.queue_delay_ms = queue_delay
        task.proc_delay_ms = proc_delay
        task.total_latency_ms = tx_delay + queue_delay + proc_delay
        task.energy_mj = (task.processing_energy_mj(spec)
                           + task.transmission_energy_mj(spec, tx_delay))
        task.deadline_met = task.total_latency_ms <= task.deadline_ms
        task.finish_time_ms = self.env.now
        task.cost = task.compute_cost(self.cfg)

        node.tasks_completed += 1
        node.total_busy_time_ms += proc_delay

        self.completed_tasks.append(task)

    def _monitor_process(self):
        while True:
            for name, node in self.nodes.items():
                self.timeseries.append({
                    "time_ms": self.env.now,
                    "node": name,
                    "queue_len": node.queue_length,
                    "utilization": node.utilization,
                })
            yield self.env.timeout(self._monitor_interval_ms)

    def _phantom_hold(self, node_name, start_ms, end_ms, reduced_capacity):
        """Seizes (original_cores - reduced_capacity) cores on node_name for
        [start_ms, end_ms), simulating a partial capacity loss.

        Also marks the corresponding slots in node.core_free_times as
        unavailable until end_ms. Without this, the Oracle and Q-Learning
        schedulers, which both predict node availability by reading
        core_free_times, would remain blind to the disruption: the real
        SimPy resource would correctly have fewer free cores, but the
        bookkeeping array used for prediction would not reflect that,
        making "perfect information" actually stale information.
        """
        yield self.env.timeout(max(0.0, start_ms - self.env.now))
        node = self.nodes[node_name]
        n_seize = node.spec.cores - reduced_capacity
        if n_seize <= 0:
            return
        holds = []
        for _ in range(n_seize):
            req = node.resource.request(priority=-1)  # highest priority: jumps ahead of all real tasks
            holds.append(req)
        for req in holds:
            yield req
            # Mark one bookkeeping slot as occupied until the disruption ends,
            # so predictive schedulers see the real reduced capacity.
            idx = node.core_free_times.index(min(node.core_free_times))
            node.core_free_times[idx] = end_ms
        yield self.env.timeout(max(0.0, end_ms - self.env.now))
        for req in holds:
            node.resource.release(req)

    def run(self):
        start_generators(self.env, self.cfg, self.rng, self._on_arrival)
        if self._monitor_interval_ms is not None:
            self.env.process(self._monitor_process())
        for (node_name, start_ms, end_ms, reduced_capacity) in self.disruptions:
            self.env.process(self._phantom_hold(node_name, start_ms, end_ms, reduced_capacity))
        self.env.run(until=self.cfg.sim_time_ms)
        return self.completed_tasks