"""
config.py
=========
Single source of truth for every simulation parameter.

WHY a dedicated config module?
Reviewers (and future-you, debugging at 2am before a viva) need to see the
entire experimental setup at a glance, and every parameter needs to be
justifiable with an order-of-magnitude argument. Scattering numbers through
the codebase makes both of those impossible.

Units are chosen to keep computations numerically well-scaled for RL:
- Time      -> milliseconds (ms) internally in SimPy's clock
- Data      -> Megabits (Mb)          (so bandwidth is in Mbps)
- Compute   -> Giga-CPU-cycles (GC)   (so frequency is in GHz = GC/s)
- Energy    -> milliJoules (mJ)
"""

from dataclasses import dataclass, field
from enum import Enum, auto


class TaskType(Enum):
    """
    The two workload classes required by the project brief.

    MICROSERVICE: small, latency-critical (e.g. auth check, API call,
                  sensor read-back). Modelled after the lightweight,
                  latency-sensitive class discussed across Papers 1-5
                  (e.g. Paper 4's "B ∪ M" lightweight/microservice class).
    AI_TASK:      large, compute-heavy inference/training job (e.g. CNN
                  inference, video analytics). Modelled after the "full-size
                  AI service" class in Paper 4 (their set A), which is
                  explicitly routed to more powerful nodes due to its
                  compute intensity.
    """
    MICROSERVICE = auto()
    AI_TASK = auto()


class NodeType(Enum):
    LOCAL_DEVICE = auto()   # the end device generating the task (weakest)
    EDGE_SERVER = auto()    # nearby MEC server (moderate, low RTT)
    CLOUD_SERVER = auto()   # remote datacenter (strongest, high RTT)


@dataclass(frozen=True)
class TaskProfile:
    """
    Statistical profile used to *sample* tasks of a given TaskType.
    Values are (min, max) for uniform sampling -- deliberately simple
    distributions for Phase 1; swap for empirical traces later without
    touching any other module.
    """
    data_size_mb: tuple      # (min, max) Megabits to transmit if offloaded
    cpu_cycles_gc: tuple     # (min, max) Giga-cycles required to execute
    deadline_ms: tuple       # (min, max) soft deadline, used only for metrics
    gamma_t: float           # latency weight in the joint cost (Paper 3, eq.13/16)
    gamma_e: float           # energy weight,  gamma_t + gamma_e == 1


# --- Workload profiles -----------------------------------------------------
# Microservices: tiny payloads, tiny compute, but latency dominates the cost
# function because SLAs are tight (matches Paper 4's queue-delay-sensitive
# lightweight service class).
MICROSERVICE_PROFILE = TaskProfile(
    data_size_mb=(0.05, 0.5),
    cpu_cycles_gc=(0.004, 0.02),
    deadline_ms=(30, 90),
    gamma_t=0.85,
    gamma_e=0.15,
)

# AI tasks: large payloads (e.g. an image/video batch), heavy compute
# (e.g. CNN inference), and the cost function leans toward energy because
# these jobs are throughput-oriented rather than sub-50ms-critical
# (matches the full-size AI service class A in Paper 4, eq. 8 & 10).
AI_TASK_PROFILE = TaskProfile(
    data_size_mb=(5.0, 20.0),
    cpu_cycles_gc=(2.0, 8.0),
    deadline_ms=(400, 1000),
    gamma_t=0.35,
    gamma_e=0.65,
)

TASK_PROFILES = {
    TaskType.MICROSERVICE: MICROSERVICE_PROFILE,
    TaskType.AI_TASK: AI_TASK_PROFILE,
}


@dataclass(frozen=True)
class NodeSpec:
    """
    Static hardware/network spec for one compute node.

    freq_ghz     : effective clock speed available per task (GC/s)
    cores        : number of tasks this node can process truly in parallel
                   (modelled as a SimPy Resource capacity -> this is what
                   *creates* queuing delay endogenously instead of us having
                   to hand-derive an M/M/c closed form like Paper 4 eq. 10-11)
    bandwidth_mbps: uplink bandwidth from the requesting device to this node
    prop_delay_ms : one-way propagation/RTT-ish fixed network delay
                    (edge is "close", cloud is "far" -- this is what makes
                    cloud offloading a genuine trade-off, not a free lunch)
    kappa        : effective-capacitance coefficient in the dynamic power
                    model P = kappa * f^3 (standard DVFS energy model used
                    throughout the MEC offloading literature, consistent
                    with the delay/energy cost structure of Paper 3 eq. 11-13)
    tx_power_w   : radio transmit power used while sending data to this node
    """
    node_type: NodeType
    freq_ghz: float
    cores: int
    bandwidth_mbps: float
    prop_delay_ms: float
    kappa: float
    tx_power_w: float


# --- Network topology (Phase 1: 1 local device, 2 edge servers, 1 cloud) ---
NODE_SPECS = {
    "local":  NodeSpec(NodeType.LOCAL_DEVICE, freq_ghz=1.0,  cores=1,
                        bandwidth_mbps=1e6,   prop_delay_ms=0.0,
                        kappa=5e-11, tx_power_w=0.0),
    "edge_1": NodeSpec(NodeType.EDGE_SERVER,  freq_ghz=4.0,  cores=4,
                        bandwidth_mbps=100.0, prop_delay_ms=5.0,
                        kappa=2e-11, tx_power_w=0.6),
    "edge_2": NodeSpec(NodeType.EDGE_SERVER,  freq_ghz=3.5,  cores=4,
                        bandwidth_mbps=80.0,  prop_delay_ms=6.0,
                        kappa=2e-11, tx_power_w=0.6),
    "cloud":  NodeSpec(NodeType.CLOUD_SERVER, freq_ghz=16.0, cores=16,
                        bandwidth_mbps=50.0,  prop_delay_ms=40.0,
                        kappa=1e-11, tx_power_w=0.8),
}

# Nodes an offload *decision* can actually target (local excluded on purpose:
# Phase 1 studies the offload-placement problem, not local-vs-offload; that
# binary can be re-added trivially once the base env is validated).
OFFLOAD_TARGETS = ["edge_1", "edge_2", "cloud"]


@dataclass(frozen=True)
class BurstConfig:
    """
    Two-state Markov-modulated Poisson process (MMPP-2) for bursty traffic.
    The modulating chain alternates between a NORMAL state (rate x1) and a
    BURST state (rate x `burst_multiplier`), with exponentially distributed
    sojourn times. Long-run fraction of time in BURST is
    mean_burst_ms / (mean_burst_ms + mean_normal_ms).
    """
    burst_multiplier: float = 3.0
    mean_normal_ms: float = 4500.0
    mean_burst_ms: float = 500.0


@dataclass
class SimConfig:
    """Top-level experiment knobs."""
    sim_time_ms: float = 20_000.0        # total simulated wall-clock time
    microservice_arrival_rate: float = 0.5   # tasks/ms (Poisson lambda)
    ai_task_arrival_rate: float = 0.035      # tasks/ms (Poisson lambda)
    random_seed: int = 42
    # normalisation constants for the joint cost (keeps T and E comparable
    # in magnitude before weighting -- see Paper 3's rationale for why raw
    # delay/energy cannot simply be summed, eq. 13 and surrounding text)
    latency_norm_ms: float = 200.0
    energy_norm_mj: float = 500.0

    # --- v2 extensions (all default to the legacy behaviour) -------------
    # topology: {name: NodeSpec}. None -> the fixed legacy NODE_SPECS.
    topology: dict = None
    # drain_ms: after sim_time_ms, arrivals stop but the simulation keeps
    # running this long so in-flight work can finish. Tasks STILL unfinished
    # at the end are counted as deadline misses by metrics.full_summary.
    # Choosing drain_ms > max deadline makes that count exact (any task
    # unfinished drain_ms after arrivals stop has provably missed). 0 keeps
    # the legacy hard cutoff (which silently censors unfinished tasks).
    drain_ms: float = 0.0
    # burst: optional BurstConfig -> MMPP-2 arrivals instead of Poisson.
    burst: BurstConfig = None


DEFAULT_SIM_CONFIG = SimConfig()


def offload_targets(nodes: dict) -> list:
    """Every node an offload decision may target (all non-local nodes), in
    dict order. For the legacy topology this is exactly OFFLOAD_TARGETS."""
    return [n for n, nd in nodes.items() if nd.spec.node_type != NodeType.LOCAL_DEVICE]


def edge_targets(nodes: dict) -> list:
    return [n for n, nd in nodes.items() if nd.spec.node_type == NodeType.EDGE_SERVER]


def scaled_config(base: SimConfig, load_multiplier: float) -> SimConfig:
    """
    Returns a copy of `base` with both arrival rates scaled by
    `load_multiplier`. Used by the load-sweep experiment to answer "how
    does each scheduler degrade as traffic grows?" without hand-editing
    SimConfig for every point on the sweep.
    """
    import dataclasses
    return dataclasses.replace(
        base,
        microservice_arrival_rate=base.microservice_arrival_rate * load_multiplier,
        ai_task_arrival_rate=base.ai_task_arrival_rate * load_multiplier,
    )


# Data-flow note: NodeSpec is frozen; a time-varying link (bandwidth drop /
# extra propagation delay) is applied by ComputeNode.effective_spec(), never
# by mutating NODE_SPECS.