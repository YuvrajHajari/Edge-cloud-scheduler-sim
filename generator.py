"""
generator.py
============
Generates the mixed workload arriving into the network.

Task arrivals for each class are modelled as independent Poisson processes
(exponential inter-arrival times) -- this is the same arrival assumption
underlying the M/M/c queuing analysis in Paper 4 (eq. 8-9: "arrivals of
user requests ... follow a Poisson distribution"), so our simulated traffic
is directly comparable to that class of analytical model even though we're
not solving the closed form ourselves.

v2: optional bursty traffic via a two-state Markov-modulated Poisson process
(MMPP-2, see config.BurstConfig), implemented by thinning: candidate
arrivals are drawn at the peak rate and each is kept with probability
current_rate / peak_rate, which yields an exact non-homogeneous Poisson
process for any piecewise-constant rate. Under the default (no burst) the
code path and the RNG draw sequence are identical to the legacy generator,
so every legacy result reproduces bit-for-bit.
"""

import random
import simpy

from config import TaskType, SimConfig
from task import Task


class _BurstState:
    """Shared modulating state for MMPP-2 (one chain drives both classes,
    so bursts are correlated across task types, as real traffic spikes are)."""
    def __init__(self):
        self.multiplier = 1.0


def _burst_chain(env, burst_cfg, rng, state):
    while True:
        yield env.timeout(rng.expovariate(1.0 / burst_cfg.mean_normal_ms))
        state.multiplier = burst_cfg.burst_multiplier
        yield env.timeout(rng.expovariate(1.0 / burst_cfg.mean_burst_ms))
        state.multiplier = 1.0


def task_arrival_process(env: simpy.Environment, task_type: TaskType,
                          rate_per_ms: float, rng: random.Random,
                          on_arrival, stop_time_ms: float = None,
                          burst_state: _BurstState = None, peak_multiplier: float = 1.0):
    """
    A SimPy process that yields new tasks of `task_type` at rate
    `rate_per_ms` (Poisson), calling `on_arrival(task)` for each one.

    Exponential inter-arrival time = -ln(U)/lambda is the standard method
    for sampling a Poisson process's arrival times.
    """
    if burst_state is None:
        while True:
            inter_arrival_ms = rng.expovariate(rate_per_ms)
            yield env.timeout(inter_arrival_ms)
            if stop_time_ms is not None and env.now > stop_time_ms:
                return
            task = Task.sample(task_type, env.now, rng)
            on_arrival(task)
    else:
        peak = rate_per_ms * peak_multiplier
        while True:
            yield env.timeout(rng.expovariate(peak))
            if stop_time_ms is not None and env.now > stop_time_ms:
                return
            if rng.random() < burst_state.multiplier / peak_multiplier:
                on_arrival(Task.sample(task_type, env.now, rng))


def start_generators(env: simpy.Environment, cfg: SimConfig, rng: random.Random, on_arrival):
    """Kick off one arrival process per task type (skipping zero-rate classes)."""
    stop = cfg.sim_time_ms
    burst_state, peak = None, 1.0
    if cfg.burst is not None:
        burst_state = _BurstState()
        peak = max(1.0, cfg.burst.burst_multiplier)
        env.process(_burst_chain(env, cfg.burst, rng, burst_state))
    for task_type, rate in ((TaskType.MICROSERVICE, cfg.microservice_arrival_rate),
                            (TaskType.AI_TASK, cfg.ai_task_arrival_rate)):
        if rate > 0:
            env.process(task_arrival_process(env, task_type, rate, rng, on_arrival,
                                             stop_time_ms=stop, burst_state=burst_state,
                                             peak_multiplier=peak))
