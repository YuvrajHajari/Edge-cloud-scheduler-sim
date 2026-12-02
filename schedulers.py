"""
schedulers.py
=============
Baseline offload-placement policies. The whole point of Phase 1 is to prove
these are *beatable* -- so each one is implemented as a pure function of
(task, node states) with NO foresight and NO learning, exactly the
static-policy strawmen your brief asks us to outperform later with RL.

Every scheduler implements the same interface:
    choose_node(task, nodes: dict[str, ComputeNode]) -> str (node name)
so `simulator.py` can swap between them (and, in Phase 2, the RL agent)
without any other code changing. This is the seam where the Gymnasium
`step()` action will plug in later.
"""

import itertools
import random
from abc import ABC, abstractmethod

import itertools as _itertools

from config import OFFLOAD_TARGETS, TaskType, offload_targets, edge_targets


class BaseScheduler(ABC):
    name: str = "base"

    @abstractmethod
    def choose_node(self, task, nodes: dict) -> str:
        ...


class RoundRobinScheduler(BaseScheduler):
    """
    Cycles through OFFLOAD_TARGETS in a fixed order, completely ignoring
    task type and current load. This is the canonical static baseline
    named explicitly in the brief -- simple, deterministic, and blind to
    the exact conditions (queue backlog, task heaviness) that actually
    determine good placement.
    """
    name = "Round-Robin"

    def __init__(self):
        self._cycle = None

    def choose_node(self, task, nodes: dict) -> str:
        if self._cycle is None:
            self._cycle = itertools.cycle(offload_targets(nodes))
        return next(self._cycle)


class RandomScheduler(BaseScheduler):
    """Uniformly random placement -- the weakest possible baseline, useful
    as a sanity floor (any sensible policy should beat pure chance)."""
    name = "Random"

    def __init__(self, rng: random.Random):
        self.rng = rng

    def choose_node(self, task, nodes: dict) -> str:
        return self.rng.choice(offload_targets(nodes))


class GreedyShortestQueueScheduler(BaseScheduler):
    """
    A stronger, load-aware (but still static/myopic) baseline: always send
    the task to whichever node currently has the fewest queued tasks. This
    is a common "load balancing" heuristic in the offloading literature and
    a much harder baseline to beat than Round-Robin -- exactly the kind of
    ablation reviewers will ask for ("did you compare against more than a
    strawman?").
    """
    name = "Greedy-Shortest-Queue"

    def choose_node(self, task, nodes: dict) -> str:
        return min(offload_targets(nodes), key=lambda n: nodes[n].queue_length)


class TypeAwareStaticScheduler(BaseScheduler):
    """
    A hand-crafted, *still static* rule: microservices always go to
    whichever edge server (round-robin between them) is closest/cheapest,
    AI tasks always go to the cloud. This is the "obvious fix" a reviewer
    will ask about -- "why not just hard-code node-per-type?" -- so we
    include it deliberately as the strongest static baseline.

    It is expected to perform very well under the *fixed* conditions this
    Phase-1 environment simulates. Its purpose in the report is to set up
    Phase 2/3's actual contribution: this rule is brittle. It cannot adapt
    when conditions change underneath it -- a cloud link degrading, an edge
    node failing, a burst that saturates the "correct" node, or workload
    profiles drifting over time. An RL agent conditioned on live queue
    state can react to exactly those situations; a hard-coded rule cannot.
    Measuring this gap under non-stationary conditions is the headline
    experiment for Phase 3.
    """
    name = "Type-Aware Static"

    def __init__(self):
        self._edge_cycle = None

    def choose_node(self, task, nodes: dict) -> str:
        if task.task_type == TaskType.AI_TASK:
            return "cloud"
        if self._edge_cycle is None:
            self._edge_cycle = _itertools.cycle(edge_targets(nodes))
        return next(self._edge_cycle)
