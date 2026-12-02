"""
metrics.py
==========
Aggregates the raw per-task results produced by the simulator into the
summary statistics you'll actually put in tables/plots for your report:
mean latency, mean energy, deadline-miss rate, mean joint cost -- each
broken down overall and per task type, since a scheduler that's great for
microservices but terrible for AI tasks (or vice versa) is hiding a real
problem behind a good-looking average.
"""

from dataclasses import dataclass, asdict
import statistics as stats

from config import TaskType


@dataclass
class RunSummary:
    scheduler_name: str
    num_tasks: int
    mean_latency_ms: float
    mean_energy_mj: float
    mean_cost: float
    deadline_miss_rate: float
    mean_latency_microservice_ms: float
    mean_latency_ai_task_ms: float
    mean_energy_microservice_mj: float
    mean_energy_ai_task_mj: float
    throughput_tasks_per_sec: float


def summarize(scheduler_name: str, tasks: list, sim_time_ms: float) -> RunSummary:
    """Reduce a list of completed Task objects into a RunSummary."""
    completed = [t for t in tasks if t.total_latency_ms is not None]
    if not completed:
        raise ValueError("No completed tasks to summarize -- check sim_time_ms "
                          "is long enough relative to arrival rates.")

    micro = [t for t in completed if t.task_type == TaskType.MICROSERVICE]
    ai = [t for t in completed if t.task_type == TaskType.AI_TASK]

    def _mean(lst, attr):
        vals = [getattr(t, attr) for t in lst]
        return stats.mean(vals) if vals else float("nan")

    return RunSummary(
        scheduler_name=scheduler_name,
        num_tasks=len(completed),
        mean_latency_ms=_mean(completed, "total_latency_ms"),
        mean_energy_mj=_mean(completed, "energy_mj"),
        mean_cost=_mean(completed, "cost"),
        deadline_miss_rate=1 - (sum(t.deadline_met for t in completed) / len(completed)),
        mean_latency_microservice_ms=_mean(micro, "total_latency_ms"),
        mean_latency_ai_task_ms=_mean(ai, "total_latency_ms"),
        mean_energy_microservice_mj=_mean(micro, "energy_mj"),
        mean_energy_ai_task_mj=_mean(ai, "energy_mj"),
        throughput_tasks_per_sec=len(completed) / (sim_time_ms / 1000.0),
    )


MISS_W = 2.0   # deadline-miss penalty in the realized-cost objective


def realized_cost(task, cfg, include_miss=True):
    """Realized per-task cost: the joint latency/energy cost of task.py plus a
    MISS_W penalty if the deadline was missed."""
    c = (task.gamma_t * task.total_latency_ms / cfg.latency_norm_ms
         + task.gamma_e * task.energy_mj / cfg.energy_norm_mj)
    if include_miss and not task.deadline_met:
        c += MISS_W
    return c


def unfinished_cost(task, cfg, end_time_ms):
    """Cost charged to a task that never completed: MISS_W plus the latency
    term evaluated at its CENSORED latency (time in system until the end of
    the run), which is a lower bound on its true latency. Energy is not
    charged (the work was never executed).

    Correctness note (fixed 2026-11-29, see CLAIMS.md C12): an earlier
    version charged only MISS_W, which made never finishing a late task
    CHEAPER than finishing it late -- a non-monotone objective. With the
    censored-latency charge, finishing at any time t is never charged more
    than remaining unfinished past t (for the latency+miss terms)."""
    return MISS_W + task.gamma_t * max(0.0, end_time_ms - task.arrival_time_ms) / cfg.latency_norm_ms


def objective(sim) -> float:
    """THE paper objective: mean realized cost per ARRIVED task. Completed
    tasks pay realized_cost; unfinished tasks pay unfinished_cost.
    Identical for every policy."""
    arrived = sim.arrived_tasks
    end = sim.env.now
    tot = sum(realized_cost(t, sim.cfg) if t.total_latency_ms is not None
              else unfinished_cost(t, sim.cfg, end) for t in arrived)
    return tot / max(1, len(arrived))


@dataclass
class FullSummary:
    """v2 summary: denominators are ARRIVED tasks, not completed ones.
    A task that never completes counts as a deadline miss (with drain_ms >
    max deadline this is exact, see config.SimConfig.drain_ms)."""
    scheduler_name: str
    n_arrived: int
    n_completed: int
    completion_rate: float
    miss_rate: float                 # overall, unfinished = missed
    miss_rate_micro: float
    miss_rate_ai: float
    mean_latency_micro_ms: float     # over completed tasks of that class
    p95_latency_micro_ms: float
    p99_latency_micro_ms: float
    mean_latency_ai_ms: float
    p95_latency_ai_ms: float
    mean_energy_mj: float            # over completed tasks
    mean_cost: float                 # over completed tasks
    goodput_per_s: float             # deadline-meeting completions per second of arrivals
    objective: float                 # mean realized cost per arrived task (paper objective)

    def as_dict(self):
        return asdict(self)


def _pct(vals, q):
    if not vals:
        return float("nan")
    s = sorted(vals)
    k = (len(s) - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def full_summary(scheduler_name: str, sim) -> FullSummary:
    arrived = sim.arrived_tasks
    done = [t for t in arrived if t.total_latency_ms is not None]
    micro_all = [t for t in arrived if t.task_type == TaskType.MICROSERVICE]
    ai_all = [t for t in arrived if t.task_type == TaskType.AI_TASK]

    def miss(lst):
        if not lst:
            return float("nan")
        return 1.0 - sum(1 for t in lst if t.deadline_met) / len(lst)

    def lat(lst):
        return [t.total_latency_ms for t in lst if t.total_latency_ms is not None]

    lm, la = lat(micro_all), lat(ai_all)
    return FullSummary(
        scheduler_name=scheduler_name,
        n_arrived=len(arrived),
        n_completed=len(done),
        completion_rate=len(done) / len(arrived) if arrived else float("nan"),
        miss_rate=miss(arrived),
        miss_rate_micro=miss(micro_all),
        miss_rate_ai=miss(ai_all),
        mean_latency_micro_ms=stats.mean(lm) if lm else float("nan"),
        p95_latency_micro_ms=_pct(lm, 95),
        p99_latency_micro_ms=_pct(lm, 99),
        mean_latency_ai_ms=stats.mean(la) if la else float("nan"),
        p95_latency_ai_ms=_pct(la, 95),
        mean_energy_mj=stats.mean(t.energy_mj for t in done) if done else float("nan"),
        mean_cost=stats.mean(t.cost for t in done) if done else float("nan"),
        goodput_per_s=sum(1 for t in done if t.deadline_met) / (sim.cfg.sim_time_ms / 1000.0),
        objective=objective(sim),
    )


def print_summary_table(summaries: list):
    """Quick console table -- no external deps needed for a sanity check."""
    headers = ["Scheduler", "Latency(ms)", "Energy(mJ)", "Cost", "MissRate", "Throughput/s"]
    rows = [[s.scheduler_name, f"{s.mean_latency_ms:.2f}", f"{s.mean_energy_mj:.2f}",
             f"{s.mean_cost:.3f}", f"{s.deadline_miss_rate:.2%}", f"{s.throughput_tasks_per_sec:.1f}"]
            for s in summaries]
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    line = " | ".join(h.ljust(w) for h, w in zip(headers, widths))
    print(line)
    print("-" * len(line))
    for r in rows:
        print(" | ".join(c.ljust(w) for c, w in zip(r, widths)))
