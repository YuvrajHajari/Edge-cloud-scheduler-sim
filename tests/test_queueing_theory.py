"""
External validation of the simulation engine against closed-form queueing
theory. Configures a single 1-core node with zero transmission delay (so
arrivals at the node stay Poisson) and uniform service times, then checks
measured mean waiting times against:

  * Pollaczek-Khinchine (M/G/1, FIFO):   Wq = lam E[S^2] / (2 (1 - rho))
  * Cobham (M/G/1, 2-class non-preemptive priority):
        W0   = sum_k lam_k E[S_k^2] / 2
        Wq_1 = W0 / (1 - rho_1)
        Wq_2 = W0 / ((1 - rho_1)(1 - rho_1 - rho_2))

Passing these means the event engine, priority discipline, and Poisson
generator are mutually correct -- not merely self-consistent.
"""
import statistics as st

import pytest

import config
from config import NodeSpec, NodeType, SimConfig, TaskProfile, TaskType
from schedulers import BaseScheduler
from simulator import NetworkSimulator

FREQ = 1.0  # GHz -> processing ms = cycles_gc * 1000
MICRO = TaskProfile(data_size_mb=(0.0, 0.0), cpu_cycles_gc=(0.002, 0.006),
                    deadline_ms=(1e9, 1e9), gamma_t=0.5, gamma_e=0.5)       # S ~ U[2, 6] ms
AI = TaskProfile(data_size_mb=(0.0, 0.0), cpu_cycles_gc=(0.010, 0.030),
                 deadline_ms=(1e9, 1e9), gamma_t=0.5, gamma_e=0.5)          # S ~ U[10, 30] ms
TOPO = {"edge_1": NodeSpec(NodeType.EDGE_SERVER, freq_ghz=FREQ, cores=1, bandwidth_mbps=100.0,
                           prop_delay_ms=0.0, kappa=1e-11, tx_power_w=0.0)}


def _moments(a, b):  # uniform[a, b]
    return (a + b) / 2.0, (a * a + a * b + b * b) / 3.0


class _Only(BaseScheduler):
    def choose_node(self, task, nodes):
        return "edge_1"


@pytest.fixture
def patched_profiles():
    saved = dict(config.TASK_PROFILES)
    config.TASK_PROFILES[TaskType.MICROSERVICE] = MICRO
    config.TASK_PROFILES[TaskType.AI_TASK] = AI
    yield
    config.TASK_PROFILES.clear()
    config.TASK_PROFILES.update(saved)


def _mean_waits(lam_m, lam_a, seeds=(1, 2, 3), horizon=300_000.0, warmup=20_000.0):
    waits = {TaskType.MICROSERVICE: [], TaskType.AI_TASK: []}
    for s in seeds:
        cfg = SimConfig(sim_time_ms=horizon, microservice_arrival_rate=lam_m,
                        ai_task_arrival_rate=lam_a, topology=TOPO, drain_ms=0.0)
        sim = NetworkSimulator(_Only(), cfg, seed=s)
        for t in sim.run():
            if t.arrival_time_ms >= warmup:
                waits[t.task_type].append(t.queue_delay_ms)
    return {k: (st.mean(v) if v else float("nan")) for k, v in waits.items()}


def test_pollaczek_khinchine_fifo(patched_profiles):
    lam = 0.15
    es, es2 = _moments(2.0, 6.0)
    rho = lam * es
    expected = lam * es2 / (2 * (1 - rho))
    measured = _mean_waits(lam, 0.0)[TaskType.MICROSERVICE]
    assert measured == pytest.approx(expected, rel=0.05), (measured, expected)


def test_cobham_nonpreemptive_priority(patched_profiles):
    lam_m, lam_a = 0.10, 0.015
    es_m, es2_m = _moments(2.0, 6.0)
    es_a, es2_a = _moments(10.0, 30.0)
    rho_m, rho_a = lam_m * es_m, lam_a * es_a
    w0 = (lam_m * es2_m + lam_a * es2_a) / 2.0
    exp_m = w0 / (1 - rho_m)
    exp_a = w0 / ((1 - rho_m) * (1 - rho_m - rho_a))
    m = _mean_waits(lam_m, lam_a)
    assert m[TaskType.MICROSERVICE] == pytest.approx(exp_m, rel=0.05), (m, exp_m)
    assert m[TaskType.AI_TASK] == pytest.approx(exp_a, rel=0.08), (m, exp_a)
