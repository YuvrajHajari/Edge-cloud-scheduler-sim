# Teaching a Cloud-Edge Network to Route Its Own Traffic

*A simulation-based study of reinforcement learning for mixed-workload task offloading*

This project simulates a small cloud-edge network, a local device, two edge servers, and a cloud server, handling a live mix of lightweight microservices and heavy AI workloads, and asks a specific question: **when does a learned routing policy actually earn its complexity over a well-designed static rule?**

It is not another paper proving "RL beats static scheduling." That result is already well established across the literature this project is grounded in. The actual contribution here is figuring out *when* that's true, *when* it isn't, and building three concrete pieces of infrastructure around the answer.

---

## What's inside

- A validated discrete-event network simulation (built with [SimPy](https://simpy.readthedocs.io/))
- Four static routing strategies and a computed upper-bound "oracle," checked across multiple seeds and traffic levels
- A Tabular Q-Learning agent, trained from scratch
- A Deep Q-Network agent, using a small neural network **written from scratch in NumPy** (no PyTorch/TensorFlow dependency)
- A disruption experiment simulating a real mid-run server failure
- Three original additions built on top of the findings:
  - A safety floor that caps runaway deadline misses during agent training
  - A working auto-switching controller that hands control between the static rule and the RL agent based on live anomaly detection
  - A corrected oracle that fixes a specific, diagnosed failure mode under heavy overload

---

## Key results

| Scheduler | Latency (ms) | Deadline Miss Rate |
|---|---|---|
| Round-Robin | 312.8 | 66.5% |
| Random | 303.1 | 65.9% |
| Greedy-Shortest-Queue | 101.4 | 27.0% |
| Type-Aware Static (hand-coded) | 49.3 | 2.2% |
| Tabular Q-Learning (trained) | 48.4 | 2.2% |
| DQN (trained) | 48.3 | 2.2% |
| Oracle (theoretical ceiling) | 48.3 | 2.2% |

Under normal traffic, both RL agents converge to performance statistically tied with the theoretical best-possible scheduler, and barely edge out the hand-coded rule. The more interesting results show up under stress:

- **Under heavy overload (2x traffic)**, the "perfect information" oracle collapses to a 78% deadline miss rate, worse than the hand-coded rule, because independent, myopic decisions can correlate and pile onto the same server. A corrected version of the oracle, accounting for this, brings that back down to roughly 5%.
- **Under a simulated server failure**, the RL agents adapt on their own without ever being told a failure occurred, something a static rule structurally cannot do. The two learning approaches fail in different, specific, explainable ways when pushed outside their training conditions.
- **A curriculum-trained agent** (practiced on simulated failures, not just normal traffic) closes most of the remaining performance gap in the harder failure scenarios.

---

## Project structure

```
cloud-edge-rl-offloading/
├── config.py                          # topology, workload, and cost model parameters
├── task.py                            # task representation and latency/energy math
├── node.py                            # compute node, backed by a SimPy resource
├── generator.py                       # Poisson arrival processes for both task types
├── simulator.py                       # core discrete-event simulation loop
├── metrics.py                         # aggregation and summary statistics
│
├── schedulers.py                      # Random, Round-Robin, Greedy, Type-Aware Static
├── oracle_scheduler.py                # myopic upper-bound oracle
├── oracle_upgrades.py                 # urgency-weighted and batch-window oracle variants
│
├── q_learning_scheduler.py            # Tabular Q-Learning agent
├── mlp.py                             # from-scratch NumPy neural network
├── dqn_scheduler.py                   # Deep Q-Network agent
├── sla_floor.py                       # rolling deadline-miss safety constraint
├── gated_controller.py                # auto-switching disruption-gated controller
│
├── train_q_learning.py                # train + evaluate the tabular agent
├── train_dqn.py                       # train + evaluate the DQN agent
├── train_q_learning_curriculum.py     # tabular agent trained on injected disruptions
│
├── main.py                            # static baseline + oracle comparison
├── experiment_load_sweep.py           # robustness across traffic intensity
├── experiment_multi_seed.py           # robustness across random seeds
├── experiment_rl_robustness.py        # same robustness checks, for the RL agents
├── experiment_disruption.py           # mid-run server failure scenario
├── experiment_gated_controller.py     # auto-switching controller under disruption
├── experiment_curriculum_comparison.py # curriculum vs. normal-only training
│
└── MDP_SPEC.md                        # formal state/action/reward specification
```

---

## Getting started

### Requirements

```bash
pip install simpy matplotlib seaborn pandas numpy
```

No deep learning framework is required. The DQN agent's neural network is implemented from scratch in NumPy.

### Run order

```bash
# 1. Validate the environment and static baselines
python main.py

# 2. Check robustness across seeds and traffic levels
python experiment_load_sweep.py
python experiment_multi_seed.py

# 3. Train and evaluate the RL agents
python train_q_learning.py
python train_dqn.py
python experiment_rl_robustness.py

# 4. Test everything under a simulated server failure
python experiment_disruption.py

# 5. Run the auto-switching controller and its curriculum-trained variant
python experiment_gated_controller.py
python train_q_learning_curriculum.py
python experiment_curriculum_comparison.py
```

Each script prints a results table to the console and saves any corresponding chart as a `.png` in the working directory. Trained models are cached to disk (`trained_q_table.pkl`, `trained_dqn_net.pkl`) after their first training run, so later scripts reuse them instead of retraining from scratch.

---

## Why this is structured the way it is

Every routing decision, whether made by a static rule, the oracle, or an RL agent, goes through the exact same `BaseScheduler` interface and the exact same simulator. This was a deliberate design choice: it means every comparison in this project is a fair, apples-to-apples comparison through identical code, not results assembled from differently-configured runs.

## Known limitations

- The RL agents plug into the simulator through this shared scheduler interface rather than a formal `gym.Env` wrapper. Functionally equivalent, but worth noting if you're looking for a literal Gymnasium implementation.
- The oracle upgrades stop at urgency-weighting and batch-window correction. A full model-predictive-control-style lookahead oracle was scoped but not implemented.
- All experiments run on one fixed simulated topology. The qualitative findings (static rules being close to optimal normally, RL's value showing up under disruption) are likely to generalize, but the exact numbers are specific to this topology.

---

## Author

Yuvraj Singh Hajari
Domain: Resource Allocation and Orchestration Mechanisms under Mission and Network Constraints