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
"""

import random
import simpy

from config import TaskType, SimConfig
from task import Task


def task_arrival_process(env: simpy.Environment, task_type: TaskType,
                          rate_per_ms: float, rng: random.Random,
                          on_arrival):
    """
    A SimPy process that yields new tasks of `task_type` at rate
    `rate_per_ms` (Poisson), calling `on_arrival(task)` for each one.

    Exponential inter-arrival time = -ln(U)/lambda is the standard method
    for sampling a Poisson process's arrival times.
    """
    while True:
        inter_arrival_ms = rng.expovariate(rate_per_ms)
        yield env.timeout(inter_arrival_ms)
        task = Task.sample(task_type, env.now, rng)
        on_arrival(task)


def start_generators(env: simpy.Environment, cfg: SimConfig, rng: random.Random, on_arrival):
    """Kick off one Poisson arrival process per task type."""
    env.process(task_arrival_process(
        env, TaskType.MICROSERVICE, cfg.microservice_arrival_rate, rng, on_arrival))
    env.process(task_arrival_process(
        env, TaskType.AI_TASK, cfg.ai_task_arrival_rate, rng, on_arrival))
