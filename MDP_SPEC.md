# Formal MDP Specification for the Offload Placement Problem

This document formalizes the task-offloading decision as a Markov Decision
Process (MDP), **before any learning agent is implemented**. Writing this
now (Review 1) instead of at Review 2 does two things: it proves the
environment was designed with RL as the end goal from day one, and it gives
Review 2 a fixed contract to implement against rather than a moving target.

This mirrors the structure of Paper 3's P2 formulation (their eq. 18,
`max_π E[Σ γ^t R(s_t,a_t,s_{t+1})]`), specialized to our simpler
single-task-at-a-time offload decision rather than their two-timescale
resource-orchestration problem.

## 1. Why RL (and not exact optimization)?

Paper 3 proves their related joint scheduling problem P1 is NP-hard (a
polynomial reduction to the generalized assignment / multiple-knapsack
problem). Our problem has the same combinatorial structure: assigning a
stream of tasks to nodes to minimize a joint cost, under capacity and
deadline constraints. Exact solving is intractable at real-time speed for a
live system, which is the standard justification (used across Papers 1-5)
for learning an approximate policy instead of solving the MINLP/ILP exactly
every time a task arrives.

## 2. State space (S)

At the moment a task arrives, the agent observes:

| Feature | Range / Type | Why it's needed |
|---|---|---|
| `task_type` | {MICROSERVICE, AI_TASK} | Determines γ_T/γ_E weighting — no static queue-only heuristic can use this |
| `data_size_mb` | continuous | Drives transmission delay/energy per candidate node |
| `cpu_cycles_gc` | continuous | Drives processing delay/energy per candidate node |
| `deadline_ms` | continuous | Lets the agent trade off risk of a miss against energy savings |
| `queue_len(edge_1)` | integer ≥ 0 | Live congestion signal, node 1 |
| `queue_len(edge_2)` | integer ≥ 0 | Live congestion signal, node 2 |
| `queue_len(cloud)` | integer ≥ 0 | Live congestion signal, node 3 |
| `utilization(edge_1/2/cloud)` | [0, 1] | Fraction of cores busy per node |

For **Phase 2 (Tabular Q-Learning)**, continuous features are discretized
into bins (e.g. queue length bucketed into {0, 1-2, 3-5, 6+}) to keep the
Q-table tractable. For **Phase 3 (DQN)**, the full continuous vector is fed
directly to a neural network — this is the concrete, motivated reason the
project graduates from a table to function approximation, rather than
jumping to deep RL for its own sake.

## 3. Action space (A)

Discrete: `A = {edge_1, edge_2, cloud}` — pick exactly one node to receive
the arriving task. (Local execution is excluded in Phase 1/2 by design; see
`config.py::OFFLOAD_TARGETS`. Re-adding it is a same-shape extension: `A`
just grows by one.)

## 4. Reward (R)

Negative joint cost, already implemented and used as the evaluation metric
in `task.py::Task.compute_cost`:

```
R(s, a) = -[ γ_T · (T_total / T_norm) + γ_E · (E_total / E_norm) ]
```

Lower cost → higher (less negative) reward. Using the *same* function for
both the RL reward and the baseline evaluation metric is deliberate: it
guarantees an apples-to-apples comparison between the RL agent and the
static baselines in the final report — nobody can argue the agent was
optimized for a different objective than the one it's being graded on.

**Optional deadline-miss penalty** (documented for Phase 2, not yet
implemented): `R -= penalty` if `total_latency_ms > deadline_ms`, to make
hard SLA violations explicitly costly rather than only implicitly costly
through the latency term.

## 5. Transition dynamics (P)

Not modelled explicitly — this is precisely why RL (model-free) is
appropriate instead of classical dynamic programming. The transition from
one decision point to the next is whatever SimPy's discrete-event engine
produces: the chosen node's queue and core occupancy change, and the next
task's state depends on whatever arrives next from the Poisson generators.
The agent must learn the *consequences* of actions through interaction
(trial and error against the simulator), not from a known transition
model — this is the standard model-free RL setting.

## 6. Episode structure

- One episode = one full simulated run (`cfg.sim_time_ms`, currently 20,000 ms).
- Each *step* within an episode = one arriving task's placement decision
  (a "decision epoch"), not a fixed wall-clock tick — the environment is
  event-driven, not time-step-driven, matching SimPy's own execution model.
- Episode ends when `env.run(until=sim_time_ms)` completes.

## 7. Discount factor (γ)

γ ≈ 0.95–0.99 planned for Phase 2 — tasks are largely independent (no
strong long-horizon dependency between one task's placement and the next,
beyond shared queue state), so a high but not extreme discount is
appropriate; this will be tuned empirically once training starts.

## 8. Gymnasium mapping (Phase 2 implementation contract)

| Gymnasium concept | Maps to |
|---|---|
| `observation_space` | `Box`/`MultiDiscrete` over the State table above |
| `action_space` | `Discrete(3)` — index into `OFFLOAD_TARGETS` |
| `step(action)` | Wraps `simulator.py::NetworkSimulator._execute_task`'s scheduling choice; blocks (in SimPy terms) until the *next* task arrival, returns `(obs, reward, terminated, truncated, info)` |
| `reset()` | Rebuilds `NetworkSimulator` with a fresh seed |

This table is the exact contract Phase 2's `gym_env.py` will implement —
nothing here should need to change when that file is written.