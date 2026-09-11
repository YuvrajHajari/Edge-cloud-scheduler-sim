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
