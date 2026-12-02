"""The paper objective must never reward leaving a task unfinished."""
from types import SimpleNamespace

from config import DEFAULT_SIM_CONFIG, TaskType
from metrics import MISS_W, objective, realized_cost, unfinished_cost
from task import Task


def _task(arrival=0.0, deadline=500.0):
    return Task(task_id=1, task_type=TaskType.AI_TASK, data_size_mb=10.0, cpu_cycles_gc=4.0,
                deadline_ms=deadline, gamma_t=0.35, gamma_e=0.65, arrival_time_ms=arrival)


def _finish(t, latency, energy=0.0):
    t.total_latency_ms, t.energy_mj = latency, energy
    t.deadline_met = latency <= t.deadline_ms
    return t


def test_unfinished_never_cheaper_than_finishing_earlier():
    cfg = DEFAULT_SIM_CONFIG
    for latency in (600.0, 2000.0, 4999.0):
        done = realized_cost(_finish(_task(), latency), cfg)          # energy 0 isolates latency+miss terms
        for end in (latency, latency + 1.0, latency + 3000.0):
            assert unfinished_cost(_task(), cfg, end) >= done - 1e-12, (latency, end)


def test_unfinished_cost_is_miss_plus_censored_latency():
    cfg = DEFAULT_SIM_CONFIG
    t = _task(arrival=1000.0)
    assert unfinished_cost(t, cfg, 6000.0) == MISS_W + 0.35 * 5000.0 / cfg.latency_norm_ms


def test_objective_mixes_finished_and_unfinished():
    cfg = DEFAULT_SIM_CONFIG
    a = _finish(_task(), 400.0, energy=100.0)     # on time
    b = _task()                                     # never finished
    sim = SimpleNamespace(arrived_tasks=[a, b], cfg=cfg, env=SimpleNamespace(now=3000.0))
    expected = (realized_cost(a, cfg) + unfinished_cost(b, cfg, 3000.0)) / 2
    assert objective(sim) == expected
