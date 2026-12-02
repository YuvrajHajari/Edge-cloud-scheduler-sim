"""
afterstate_agent.py
===================
Externality-aware learned offloading via approximate policy iteration on
DECOMPOSED AFTERSTATE VALUES.

Value function
    V(x_k) = expected discounted future cost incurred by tasks served at
    node k, given node k's current feature vector x_k. One small MLP is
    shared by all nodes (node identity enters only through features such as
    cores, clock, link, cloud/edge flag), so the same network evaluates any
    topology, any number of nodes, and nodes that have lost capacity.

Decision rule
    a* = argmin_k  [ V(after_k) - V(pre_k) ]
    where after_k is node k's features with the arriving task added. Only
    the chosen node's state changes, so this difference is exactly the
    action's marginal effect on total system cost -- INCLUDING the delay it
    imposes on every other task at that node (the externality the legacy
    agents' myopic reward could not see).

Learning signal (per node, continuous-time TD(0))
    Each completed task charges its realized cost to the node it ran on:
        c = MISS_W * 1[deadline missed] + gamma_T*T/T_norm + gamma_E*E/E_norm
    A task still unfinished at its deadline is charged the miss penalty AT
    its deadline (so starving tasks is never free). Between consecutive
    decisions at t and t', every node yields one transition
        V(x_k(t)) <- C_k(t, t') + exp(-(t'-t)/TAU) * V_target(x_k(t'))
    with C_k the discounted cost charged to node k in (t, t']. One decision
    therefore produces one transition PER NODE, each regressing a local
    cost stream -- far lower variance than a single global reward.

Multi-step transitions
    Decisions arrive every ~2 ms while the cost horizon is ~TAU_MS, so
    one-decision TD would need ~750 bootstrap hops to propagate a cost.
    Instead each node opens an anchor at every decision and closes it at the
    first decision >= SPAN_MS later; the transition carries the exact
    discounted cost charged to that node over the whole span. Bootstrap
    chains shrink to ~TAU_MS/SPAN_MS hops while every decision still yields
    one transition per node.

Conservative policy improvement (Kakade & Langford, 2002, in spirit)
    A base policy (the tuned Reservation-EFT heuristic) is evaluated first
    (warm phase). Thereafter the agent deviates from the base action only
    when the learned marginal cost of the best alternative beats the base
    action's by more than `margin` (value units). margin=0 is plain greedy
    improvement; margin=inf recovers the base heuristic exactly. The margin
    is selected on the validation set, never on the evaluation suite.
"""

from collections import deque

import heapq
import math
import random

import numpy as np

from config import NodeType, TaskType, offload_targets, edge_targets
from schedulers import BaseScheduler
from predictor import predict_start_ms
from mlp import SimpleMLP

from metrics import MISS_W, realized_cost

TAU_MS = 1500.0
COST_SCALE = 0.1      # values are learned in units of 10 cost points (keeps targets ~O(1))
SPAN_MS = 100.0
N_FEAT = 27


task_cost = realized_cost   # backwards-compatible alias


class _Ctx:
    """Per-decision global context shared by all node feature vectors."""
    __slots__ = ("now", "ema_micro", "ema_ai", "n_edges", "edge_cores")


def node_features(node, ctx, add=None):
    """Feature vector for node k. `add` = (task, pred_latency_ms, proc_ms,
    priority) to build the AFTERSTATE with that task committed."""
    spec = node.spec
    eff = node.effective_spec()
    avail = max(1, node.available_cores)
    rm, ra = node.running_count
    pm, pa = node.pending_n
    bm, ba = node.pending_work
    if node.running_ends:
        earliest = min(node.running_ends.values()) - ctx.now
        idle = node.spec.cores - len(node.running_ends)
        earliest = 0.0 if idle > 0 else max(0.0, earliest)
    else:
        earliest = 0.0
    added = [0.0] * 6
    if add is not None:
        task, lat, proc, pr = add
        if pr == 0:
            pm += 1; bm += proc
        else:
            pa += 1; ba += proc
        dl = task.deadline_ms
        added = [1.0 if pr == 0 else 0.0, 1.0 if pr == 1 else 0.0,
                 min(lat / dl, 5.0), max(-2.0, (dl - lat) / dl), proc / 1000.0, 1.0 if lat > dl else 0.0]
    is_cloud = 1.0 if spec.node_type == NodeType.CLOUD_SERVER else 0.0
    return [
        is_cloud, 1.0 - is_cloud,
        spec.freq_ghz / 10.0, spec.cores / 16.0, node.available_cores / spec.cores,
        eff.bandwidth_mbps / 100.0, eff.prop_delay_ms / 50.0,
        rm / avail, ra / avail,
        min(pm / avail, 20.0) / 10.0, min(pa / avail, 20.0) / 10.0,
        min(bm / avail / 100.0, 20.0), min(ba / avail / 1000.0, 20.0),
        min(earliest / 500.0, 10.0),
        ctx.ema_micro / 0.5, ctx.ema_ai / 0.035, ctx.n_edges / 6.0, ctx.edge_cores / 24.0,
        (rm + ra) / avail,                       # occupancy incl. new info
        1.0 if node.available_cores < spec.cores else 0.0,
        min((ra + pa) / avail, 5.0),             # AI share of this node's cores (head-of-line risk)
    ] + added


class AfterstateAgent(BaseScheduler):
    name = "Afterstate-PI (ours)"

    def __init__(self, cfg, net: SimpleMLP = None, training=False, epsilon=0.05,
                 base=None, margin=0.0, rng=None, np_rng=None, lr=5e-4, batch=128,
                 train_every=4, sync_every=1500, buffer_cap=150_000, hidden=64):
        self.cfg = cfg
        self.rng = rng or random.Random(0)
        self.np_rng = np_rng or np.random.default_rng(0)
        self.net = net if net is not None else SimpleMLP([N_FEAT, hidden, hidden, 1], self.np_rng)
        self.target = self.net.copy()
        self.training = training
        self.epsilon = epsilon
        self.base = base                    # base policy for warm start + conservative improvement
        self.margin = margin
        self.warm = False                   # True -> follow base (policy evaluation phase)
        self.lr, self.batch, self.train_every, self.sync_every = lr, batch, train_every, sync_every
        # replay buffer of (x, C, discount, x')
        self.cap = buffer_cap
        self.X = np.zeros((buffer_cap, N_FEAT), np.float32)
        self.Xn = np.zeros((buffer_cap, N_FEAT), np.float32)
        self.C = np.zeros(buffer_cap, np.float32)
        self.D = np.zeros(buffer_cap, np.float32)
        self.size = self.ptr = 0
        self.updates = 0
        self.decisions = 0
        self.losses = []
        self.reset_episode()

    # ---------------------------------------------------------------- episode
    def reset_episode(self):
        self.sim = None
        self._anchors = {}         # node -> deque of (t_open, feature vector)
        self._charges = {}         # node -> deque of (t, cost)
        self._deadlines = []       # heap (abs_deadline, task_id)
        self._task_node = {}
        self._charged_miss = set()
        self._ema_m = self._ema_a = None
        self._last_arrival = {TaskType.MICROSERVICE: None, TaskType.AI_TASK: None}

    def attach(self, sim):
        self.reset_episode()
        self.sim = sim
        if self.base is not None and hasattr(self.base, "attach"):
            self.base.attach(sim)

    def _charge(self, node_name, cost, t):
        self._charges.setdefault(node_name, deque()).append((t, cost))

    def on_task_complete(self, task, sim):
        if not self.training:
            return
        missed_already = task.task_id in self._charged_miss
        c = task_cost(task, self.cfg, include_miss=not missed_already)
        self._charge(task.assigned_node, c, sim.env.now)

    def _expire_deadlines(self, now):
        while self._deadlines and self._deadlines[0][0] <= now:
            dl, tid, task = heapq.heappop(self._deadlines)
            if task.total_latency_ms is None:     # still unfinished at its deadline
                self._charged_miss.add(tid)
                self._charge(self._task_node[tid], MISS_W, dl)

    # ---------------------------------------------------------------- context
    def _update_ema(self, task):
        # exponentially-weighted arrival-rate estimates (per ms), 500 ms memory
        t = task.arrival_time_ms
        last = self._last_arrival[task.task_type]
        self._last_arrival[task.task_type] = t
        if last is None:
            return
        inst = 1.0 / max(t - last, 1e-3)
        alpha = 1.0 - math.exp(-(t - last) / 500.0)
        if task.task_type == TaskType.MICROSERVICE:
            self._ema_m = inst if self._ema_m is None else self._ema_m + alpha * (inst - self._ema_m)
        else:
            self._ema_a = inst if self._ema_a is None else self._ema_a + alpha * (inst - self._ema_a)

    def _ctx(self, nodes, now):
        ctx = _Ctx()
        ctx.now = now
        ctx.ema_micro = min(self._ema_m if self._ema_m is not None else 0.5, 5.0)
        ctx.ema_ai = min(self._ema_a if self._ema_a is not None else 0.035, 0.5)
        edges = edge_targets(nodes)
        ctx.n_edges = len(edges)
        ctx.edge_cores = sum(nodes[n].available_cores for n in edges)
        return ctx

    # ---------------------------------------------------------------- decide
    def choose_node(self, task, nodes):
        now = task.arrival_time_ms
        self._update_ema(task)
        targets = offload_targets(nodes)
        ctx = self._ctx(nodes, now)
        pr = 0 if task.task_type == TaskType.MICROSERVICE else 1

        pre = {n: node_features(nodes[n], ctx) for n in targets}
        if self.training:
            self._expire_deadlines(now)
            self._close_anchors(pre, now)

        after = {}
        for n in targets:
            node = nodes[n]
            spec = node.effective_spec()
            tx = task.transmission_delay_ms(spec)
            proc = task.processing_delay_ms(spec)
            # horizon = 6x deadline: features clip latency at 5x deadline, so this is exact
            start = predict_start_ms(node, now, now + tx, pr, horizon_ms=now + 6.0 * task.deadline_ms)
            after[n] = node_features(node, ctx, add=(task, (start - now) + proc, proc, pr))

        base_choice = self.base.choose_node(task, nodes) if self.base is not None else None
        if self.training and self.rng.random() < self.epsilon:
            choice = self.rng.choice(targets)
        elif self.training and self.warm and base_choice is not None:
            choice = base_choice
        else:
            X = np.array([after[n] for n in targets] + [pre[n] for n in targets], np.float32)
            v = self.net.forward(X)[:, 0]
            k = len(targets)
            delta = v[:k] - v[k:]
            best = int(np.argmin(delta))
            choice = targets[best]
            if base_choice is not None and choice != base_choice:
                if delta[targets.index(base_choice)] - delta[best] <= self.margin:
                    choice = base_choice

        if self.training:
            for n in targets:
                self._anchors.setdefault(n, deque()).append((now, after[n] if n == choice else pre[n]))
            self._task_node[task.task_id] = choice
            heapq.heappush(self._deadlines, (now + task.deadline_ms, task.task_id, task))
            self.decisions += 1
            if self.decisions % self.train_every == 0:
                self._train_step()
        return choice

    # ---------------------------------------------------------------- learn
    def _close_anchors(self, pre_now, now):
        for n, x_now in pre_now.items():
            anchors = self._anchors.get(n)
            if not anchors:
                continue
            charges = self._charges.get(n, ())
            while anchors and now - anchors[0][0] >= SPAN_MS:
                t0, x0 = anchors.popleft()
                cost = 0.0
                for (tc, c) in charges:
                    if tc > t0:
                        cost += c * math.exp(-(tc - t0) / TAU_MS)
                i = self.ptr
                self.X[i] = x0
                self.Xn[i] = x_now
                self.C[i] = cost * COST_SCALE
                self.D[i] = math.exp(-(now - t0) / TAU_MS)
                self.ptr = (self.ptr + 1) % self.cap
                self.size = min(self.size + 1, self.cap)
            # charges older than the oldest open anchor can never be needed again
            if charges:
                horizon = anchors[0][0] if anchors else now
                while charges and charges[0][0] <= horizon:
                    charges.popleft()

    def _train_step(self):
        if self.size < 2000:
            return
        idx = self.np_rng.integers(0, self.size, self.batch)
        target = self.C[idx] + self.D[idx] * self.target.forward(self.Xn[idx])[:, 0]
        pred, acts, zs = self.net.forward(self.X[idx], cache=True)
        err = pred[:, 0] - target
        # Huber-style clipping of the TD error for robustness to rare large costs
        err = np.clip(err, -1.0, 1.0)
        self.net.backward(acts, zs, err[:, None].astype(np.float32), lr=self.lr)
        self.updates += 1
        if self.updates % 200 == 0:
            self.losses.append(float(np.mean(err ** 2)))
        if self.updates % self.sync_every == 0:
            self.target.load_from(self.net)

    # ---------------------------------------------------------------- io
    def save(self, path):
        np.savez(path, *self.net.weights, *self.net.biases, sizes=np.array(self.net.sizes))

    @staticmethod
    def load_net(path):
        d = np.load(path)
        sizes = [int(s) for s in d["sizes"]]
        L = len(sizes) - 1
        net = SimpleMLP(sizes, np.random.default_rng(0))
        net.weights = [d[f"arr_{i}"] for i in range(L)]
        net.biases = [d[f"arr_{L + i}"] for i in range(L)]
        return net
