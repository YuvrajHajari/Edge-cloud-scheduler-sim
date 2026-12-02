"""
predictor.py
============
Priority-aware completion-time prediction.

WHY this exists: the legacy prediction (node.core_free_times, used by the
myopic oracle and as the legacy RL reward) projects each node as a FIFO
list schedule. Real execution is NOT FIFO: ComputeNode uses a non-preemptive
PriorityResource in which waiting microservices (priority 0) overtake
waiting AI tasks (priority 1). The FIFO projection therefore over-predicts
microservice waits behind queued AI work and under-predicts AI waits, and
the error grows exactly when it matters most (overload).

This module replays the node's real discipline on its exact committed state:
  - cores currently busy until known end times (node.running_ends: real
    tasks and disruption phantoms alike),
  - every task committed to the node but not yet started (node.pending),
    including tasks still in transit, with its arrival-at-node time,
  - non-preemptive priority list scheduling: whenever a core frees, the
    highest-priority task that has ARRIVED takes it (FIFO within a class,
    which matches simpy.PriorityResource's (priority, request-time) order).

Remaining, irreducible error: tasks that will be committed to the node
AFTER this decision but arrive earlier / outrank this task (future
arrivals are unknown by construction). For a microservice the only such
tasks are other microservices with shorter transmission times, so its
prediction is near-exact; for an AI task, any future microservice can
overtake it, so its prediction is a lower bound.
"""

import bisect
import heapq


_INF = float("inf")


def predict_start_ms(node, now_ms: float, arrival_at_node_ms: float, priority: int,
                     horizon_ms: float = _INF) -> float:
    """Predicted time at which a NEW task (not yet committed) with the given
    arrival-at-node time and priority would be granted a core.

    Exact replay of non-preemptive priority list scheduling, implemented
    with two FIFO pointers over the node's per-class arrival-sorted pending
    lists (node.pending_lists): within a class service is FIFO by arrival,
    so the next task a freed core takes is always the head of the
    micro list if it has arrived, else the head of the AI list. Cost is
    O(k log c) for k tasks started before the new one, versus
    O(n log n) per call for the full replay (predict_start_ms_reference),
    with identical results (tests/test_predictor.py checks equivalence).

    horizon_ms: optional early exit. Core-free times pop in non-decreasing
    order, so once the replay clock passes horizon_ms the true start is
    known to exceed it and that clock value is returned. Callers that clip
    predictions at the horizon (the learned agent clips at 5x deadline)
    therefore get exactly the same features at a fraction of the cost.
    """
    cores = node.spec.cores
    busy = list(node.running_ends.values())
    free = [now_ms] * max(0, cores - len(busy)) + busy
    heapq.heapify(free)

    lists = node.pending_lists
    n = [len(lists[0]), len(lists[1])]
    pos = bisect.bisect_right(lists[priority], (arrival_at_node_ms, _INF))
    n[priority] += 1
    idx = [0, 0]

    def elem(c, j):
        lst = lists[c]
        if c == priority:
            if j == pos:
                return arrival_at_node_ms, None          # the NEW task
            if j > pos:
                j -= 1
        a, _, proc, _ = lst[j]
        return a, proc

    while True:
        t = heapq.heappop(free)
        if t > horizon_ms:
            return t
        a0 = elem(0, idx[0])[0] if idx[0] < n[0] else _INF
        a1 = elem(1, idx[1])[0] if idx[1] < n[1] else _INF
        if a0 <= t:
            c = 0
        elif a1 <= t:
            c = 1
        else:
            c = 0 if a0 <= a1 else 1
            t = a0 if c == 0 else a1
        a, proc = elem(c, idx[c])
        if proc is None:
            return t
        idx[c] += 1
        heapq.heappush(free, t + proc)


def predict_start_ms_reference(node, now_ms: float, arrival_at_node_ms: float, priority: int,
                               exclude_task_id=None) -> float:
    """Reference implementation: full replay from node.pending (O(n log n)).
    Kept for equivalence testing of the fast version above."""
    cores = node.spec.cores
    busy = sorted(node.running_ends.values())
    free_times = [now_ms] * max(0, cores - len(busy)) + busy
    heapq.heapify(free_times)

    # Pending tasks sorted by arrival at node; the new task is appended with
    # seq=+inf so it loses FIFO ties against already-committed work.
    pend = [(a, pr, seq, p) for tid, (a, p, pr, seq) in node.pending.items() if tid != exclude_task_id]
    NEW = float("inf")
    pend.append((arrival_at_node_ms, priority, NEW, None))
    pend.sort(key=lambda x: (x[0], x[2]))

    ready = []   # heap of (priority, arrival, seq, proc)
    i, n = 0, len(pend)
    while True:
        t = heapq.heappop(free_times)
        # admit everything that has arrived by t
        while i < n and pend[i][0] <= t:
            a, pr, seq, p = pend[i]
            heapq.heappush(ready, (pr, a, seq, p))
            i += 1
        if not ready:
            # core idles until the next arrival
            a, pr, seq, p = pend[i]
            t = a
            while i < n and pend[i][0] <= t:
                a2, pr2, seq2, p2 = pend[i]
                heapq.heappush(ready, (pr2, a2, seq2, p2))
                i += 1
        pr, a, seq, p = heapq.heappop(ready)
        if seq == NEW:
            return t
        heapq.heappush(free_times, t + p)


def predict(task, node, now_ms: float):
    """Return (predicted_latency_ms, predicted_energy_mj, tx_ms, proc_ms) for
    placing `task` on `node` right now, using live link state and the exact
    priority-aware queue replay."""
    spec = node.effective_spec()
    tx = task.transmission_delay_ms(spec)
    proc = task.processing_delay_ms(spec)
    priority = 0 if task.task_type.name == "MICROSERVICE" else 1
    start = predict_start_ms(node, now_ms, now_ms + tx, priority)
    latency = (start - now_ms) + proc
    energy = task.processing_energy_mj(spec) + task.transmission_energy_mj(spec, tx)
    return latency, energy, tx, proc
