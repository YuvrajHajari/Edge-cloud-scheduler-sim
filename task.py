"""
task.py
=======
Defines a single unit of work flowing through the network, and the joint
latency-energy cost function used to score every scheduling decision.

Keeping the cost math here (rather than buried inside the simulator) means
it can be unit-tested in isolation and cited directly in the report next to
the formulas from Paper 3 (Cost = gamma_T*T + gamma_E*E) that inspired it.
"""

from dataclasses import dataclass, field
import itertools
import random

from config import TaskType, TASK_PROFILES, NodeSpec, SimConfig

_id_counter = itertools.count(1)


@dataclass
class Task:
    """A single task instance sampled from a TaskProfile."""
    task_id: int
    task_type: TaskType
    data_size_mb: float
    cpu_cycles_gc: float
    deadline_ms: float
    gamma_t: float
    gamma_e: float
    arrival_time_ms: float

    # populated once the task finishes execution
    assigned_node: str = None
    tx_delay_ms: float = None
    queue_delay_ms: float = None
    proc_delay_ms: float = None
    total_latency_ms: float = None
    energy_mj: float = None
    deadline_met: bool = None
    finish_time_ms: float = None
    cost: float = None

    @staticmethod
    def sample(task_type: TaskType, arrival_time_ms: float, rng: random.Random) -> "Task":
        """Draw a new task of the given type from its statistical profile."""
        profile = TASK_PROFILES[task_type]
        return Task(
            task_id=next(_id_counter),
            task_type=task_type,
            data_size_mb=rng.uniform(*profile.data_size_mb),
            cpu_cycles_gc=rng.uniform(*profile.cpu_cycles_gc),
            deadline_ms=rng.uniform(*profile.deadline_ms),
            gamma_t=profile.gamma_t,
            gamma_e=profile.gamma_e,
            arrival_time_ms=arrival_time_ms,
        )

    # -- Math model -----------------------------------------------------
    # These three methods correspond directly to the T_tx / T_proc / E
    # terms described in the accompanying README's system model, which is
    # a simplified synthesis of the delay/energy structure common to
    # Papers 3 and 4.

    def transmission_delay_ms(self, node: NodeSpec) -> float:
        """T_tx = data_size / bandwidth. Local device has ~infinite
        bandwidth to itself, so this collapses to ~0 for local execution."""
        return (self.data_size_mb / node.bandwidth_mbps) * 1000.0 + node.prop_delay_ms

    def processing_delay_ms(self, node: NodeSpec) -> float:
        """T_proc = cycles required / clock speed (per-core)."""
        return (self.cpu_cycles_gc / node.freq_ghz) * 1000.0

    def transmission_energy_mj(self, node: NodeSpec, tx_delay_ms: float) -> float:
        """E_tx = P_tx * T_tx (Joules -> convert to mJ)."""
        return node.tx_power_w * (tx_delay_ms / 1000.0) * 1000.0

    def processing_energy_mj(self, node: NodeSpec) -> float:
        """
        Dynamic CMOS energy model: P = kappa * f^3, so
        E_proc = P * t_proc = kappa * f^3 * (cycles / f) = kappa * f^2 * cycles.
        This is the standard DVFS energy formulation used throughout the
        MEC offloading literature (consistent with the delay/energy cost
        pairing formalised in Paper 3, eq. 11-13).
        """
        return node.kappa * (node.freq_ghz ** 2) * self.cpu_cycles_gc * 1e9  # scaled to mJ range

    def compute_cost(self, cfg: SimConfig) -> float:
        """
        Joint normalised cost used as both an evaluation metric and (once we
        get to Phase 2/3) the RL reward signal:

            Cost = gamma_T * (T_total / T_norm) + gamma_E * (E_total / E_norm)

        Lower is better. gamma_T/gamma_E come from the task's own profile,
        so microservices penalise latency far more than AI tasks do, and
        vice-versa for energy -- directly mirroring Paper 3's adaptive
        weighting rationale (their eq. 14-16), just without the sigmoid
        load-based recalibration (left as a documented extension).
        """
        norm_t = self.total_latency_ms / cfg.latency_norm_ms
        norm_e = self.energy_mj / cfg.energy_norm_mj
        return self.gamma_t * norm_t + self.gamma_e * norm_e
