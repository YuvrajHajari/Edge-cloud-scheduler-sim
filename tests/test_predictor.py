"""Tests for the priority-aware predictor: hand-computed states, and exact
equivalence of the fast two-pointer replay with the full reference replay
on tens of thousands of real simulator states."""
import simpy

from config import DEFAULT_SIM_CONFIG, NodeSpec, NodeType, TaskType, offload_targets, scaled_config
from node import ComputeNode
from predictor import predict_start_ms, predict_start_ms_reference
from schedulers import BaseScheduler, GreedyShortestQueueScheduler
from simulator import NetworkSimulator

SPEC = NodeSpec(NodeType.EDGE_SERVER, freq_ghz=1.0, cores=2, bandwidth_mbps=100.0,
                prop_delay_ms=0.0, kappa=1e-11, tx_power_w=0.0)


def _node():
    node = ComputeNode(simpy.Environment(), "edge_1", SPEC)
    node.running_ends = {"a": 10.0, "b": 20.0}
    node.commit("ai0", 0.0, 50.0, 1)
    node.commit("mu5", 5.0, 3.0, 0)
    return node


def _both(node, now, arr, pr):
    fast = predict_start_ms(node, now, arr, pr)
    ref = predict_start_ms_reference(node, now, arr, pr)
    assert fast == ref, (fast, ref)
    return fast


def test_new_microservice_overtakes_queued_ai():
    # Core frees at t=10. Ready: ai0(prio1,arr0), NEW micro(prio0,arr1), mu5(prio0,arr5).
    # Priority 0 first, FIFO within class -> NEW (arr 1) beats mu5 (arr 5).
    assert _both(_node(), 0.0, 1.0, 0) == 10.0


def test_new_ai_waits_behind_micro_and_earlier_ai():
    # t=10: mu5 runs 10->13. t=13: ai0 runs 13->63. t=20: NEW ai starts.
    assert _both(_node(), 0.0, 1.0, 1) == 20.0


def test_idle_core_starts_at_arrival():
    node = ComputeNode(simpy.Environment(), "edge_1", SPEC)
    assert _both(node, 0.0, 7.5, 1) == 7.5


def test_phantom_seized_cores_respected():
    node = ComputeNode(simpy.Environment(), "edge_1", SPEC)
    node.running_ends = {("phantom", 0, 0): 100.0}   # 1 of 2 cores seized until t=100
    node.commit("x", 0.0, 40.0, 1)                   # occupies the other core 0->40
    assert _both(node, 0.0, 1.0, 0) == 40.0


class _Probe(BaseScheduler):
    """Wraps a scheduler; at every decision checks fast == reference for
    every node and both priorities at this task's real arrival time."""
    def __init__(self, inner):
        self.inner, self.checked = inner, 0

    def choose_node(self, task, nodes):
        now = task.arrival_time_ms
        for n in offload_targets(nodes):
            node = nodes[n]
            tx = task.transmission_delay_ms(node.effective_spec())
            for pr in (0, 1):
                f = predict_start_ms(node, now, now + tx, pr)
                r = predict_start_ms_reference(node, now, now + tx, pr)
                assert abs(f - r) < 1e-9, (n, pr, f, r)
                self.checked += 1
        return self.inner.choose_node(task, nodes)


def test_fast_equals_reference_on_real_states():
    cfg = scaled_config(DEFAULT_SIM_CONFIG, 1.6)
    cfg = type(cfg)(**{**cfg.__dict__, "sim_time_ms": 4000.0})
    probe = _Probe(GreedyShortestQueueScheduler())      # mixes classes on every node
    NetworkSimulator(probe, cfg, seed=3,
                     disruptions=[("edge_1", 1000.0, 3000.0, 1)]).run()
    assert probe.checked > 15_000
