"""
scenarios.py
============
The PRE-REGISTERED evaluation suite. Written and frozen BEFORE the v2
learning agent was designed or trained, so no scenario can have been
chosen (or tuned) to flatter it. Do not edit scenario definitions after
results exist; add new ones under a new name instead.

Every scenario uses drain_ms = 5000 (> the 1000 ms maximum deadline), so
"unfinished at end of run" is an exact, not approximate, deadline miss.

EVALUATION SEEDS are disjoint from every training seed used anywhere in
this repository (legacy training used 42..241; v2 training uses
10_000+). Scenario S09/S10 topologies are fixed instances that are never
sampled during v2 training.
"""

import dataclasses

from config import (DEFAULT_SIM_CONFIG, NODE_SPECS, BurstConfig, NodeSpec, NodeType,
                    scaled_config)

EVAL_SEEDS = list(range(1000, 1020))
DRAIN_MS = 5000.0
WINDOW = (8000.0, 13000.0)  # disruption window used by all timed events

CLOUD = NODE_SPECS["cloud"]


def _edge(freq, cores, bw, prop):
    return NodeSpec(NodeType.EDGE_SERVER, freq_ghz=freq, cores=cores, bandwidth_mbps=bw,
                    prop_delay_ms=prop, kappa=2e-11, tx_power_w=0.6)


# Fixed held-out topologies (never sampled in training).
TOPO_6EDGE = {
    "edge_1": _edge(4.0, 4, 100.0, 5.0),
    "edge_2": _edge(3.5, 4, 80.0, 6.0),
    "edge_3": _edge(3.0, 2, 120.0, 4.0),
    "edge_4": _edge(4.5, 6, 60.0, 8.0),
    "edge_5": _edge(2.5, 2, 90.0, 3.0),
    "edge_6": _edge(3.8, 4, 70.0, 7.0),
    "cloud": CLOUD,
}
TOPO_2SMALL = {
    "edge_1": _edge(3.0, 2, 80.0, 5.0),
    "edge_2": _edge(3.0, 2, 80.0, 6.0),
    "cloud": CLOUD,
}


@dataclasses.dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    cfg: object
    disruptions: tuple = ()
    link_events: tuple = ()

    def sim_kwargs(self):
        return dict(cfg=self.cfg, disruptions=list(self.disruptions),
                    link_events=list(self.link_events))


def _base(load=1.0, **kw):
    cfg = scaled_config(DEFAULT_SIM_CONFIG, load)
    return dataclasses.replace(cfg, drain_ms=DRAIN_MS, **kw)


A, B = WINDOW
SUITE = [
    Scenario("S01_nominal", "Default topology and load (in-distribution).", _base()),
    Scenario("S02_load_1.5x", "Both arrival rates x1.5.", _base(1.5)),
    Scenario("S03_load_2.0x", "Both arrival rates x2.0 (cloud AI capacity oversubscribed, rho~1.37).", _base(2.0)),
    Scenario("S04_fail_edge1", "edge_1 loses 3 of 4 cores during the window.", _base(),
             disruptions=(("edge_1", A, B, 1),)),
    Scenario("S05_fail_both_edges", "Both edges lose 3 of 4 cores during the window.", _base(),
             disruptions=(("edge_1", A, B, 1), ("edge_2", A, B, 1))),
    Scenario("S06_cloud_link_degraded", "Cloud uplink at 25% bandwidth and +80 ms during the window.", _base(),
             link_events=(("cloud", A, B, 0.25, 80.0),)),
    Scenario("S07_bursty", "MMPP-2 arrivals: 3x bursts, ~10% of time.", _base(burst=BurstConfig())),
    Scenario("S08_ai_heavy_mix", "AI arrival rate x2.5, microservices unchanged (workload-mix shift).",
             dataclasses.replace(_base(), ai_task_arrival_rate=DEFAULT_SIM_CONFIG.ai_task_arrival_rate * 2.5)),
    Scenario("S09_topo_6edge_2.0x", "Held-out 6-edge heterogeneous topology at 2x load.",
             _base(2.0, topology=TOPO_6EDGE)),
    Scenario("S10_topo_2small", "Held-out topology: two 2-core edges, nominal load.",
             _base(topology=TOPO_2SMALL)),
    Scenario("S11_compound", "1.25x load + bursty arrivals + edge_1 failure.",
             _base(1.25, burst=BurstConfig()), disruptions=(("edge_1", A, B, 1),)),
]

SUITE_BY_NAME = {s.name: s for s in SUITE}
