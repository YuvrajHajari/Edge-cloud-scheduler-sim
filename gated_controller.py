"""
gated_controller.py
=====================
This is the actual implementation of the architecture that was, until
now, only a diagram. Everything up to this point tested the static rule
and the RL agent as two SEPARATE runs, compared by a human reading two
tables side by side. This scheduler is the real thing: one object that
watches the network live and decides, on its own, which policy should be
driving at any given moment.

DESIGN

The controller wraps two sub-schedulers, a fast static rule and an RL
agent, and a lightweight anomaly detector. It starts in NORMAL mode,
routing every decision through the static rule (Section VIII of the
accompanying paper showed this is already within a hair of the myopic
oracle under ordinary conditions, so there is very little to gain by
running the RL agent all the time). It switches to DISRUPTED mode, handing
control to the RL agent, once the detector flags sustained abnormal queue
buildup, and switches back to NORMAL once conditions have been quiet for
a cooldown period.

ONE DELIBERATE DEPARTURE FROM THE ORIGINAL DIAGRAM: the original
disruption-gated design proposed letting the RL agent keep learning
("warm-started, online") while it is in control. The disruption
experiment in Section IX found that continued online exploration during
an anomaly introduced its own extra latency spikes, worse in places than
just using the already-trained, frozen policy. This controller therefore
hands control to the FROZEN RL agent by default, a direct, evidence-based
change from the original plan rather than an untested assumption carried
over from the diagram.

ANOMALY DETECTION

A simple, explainable rule rather than a learned detector: for each node,
track a short rolling window of recent queue lengths. If any node's
CURRENT queue length exceeds a fixed threshold for several consecutive
decisions in a row, that is treated as a disruption. This mirrors the
queue-bin discretisation already used by the tabular agent (a queue of 6
or more is its top bin), so the trigger threshold is grounded in the same
scale the rest of the project already uses, not an arbitrary new number.
"""

from collections import deque

from config import OFFLOAD_TARGETS
from schedulers import BaseScheduler


class GatedController(BaseScheduler):
    name = "Disruption-Gated Controller"

    def __init__(self, static_scheduler: BaseScheduler, rl_scheduler: BaseScheduler,
                 queue_threshold: int = 6, trigger_streak: int = 5, cooldown_streak: int = 10):
        """
        static_scheduler: the default, fast policy (Type-Aware Static in
                           every experiment in this project).
        rl_scheduler:      the trained RL agent, used FROZEN (see module
                           docstring for why).
        queue_threshold:   a node's queue length at or above this is
                           counted as "abnormal" for that decision.
        trigger_streak:    number of consecutive abnormal decisions
                           required before switching into DISRUPTED mode.
                           Requiring a streak, rather than a single
                           observation, avoids flapping on an ordinary,
                           self-clearing queue blip.
        cooldown_streak:   number of consecutive NORMAL decisions required
                           before switching back out of DISRUPTED mode.
                           Deliberately longer than trigger_streak so the
                           controller is quick to react but slow to stand
                           down, which is the safer asymmetry.
        """
        self.static_scheduler = static_scheduler
        self.rl_scheduler = rl_scheduler
        self.queue_threshold = queue_threshold
        self.trigger_streak = trigger_streak
        self.cooldown_streak = cooldown_streak

        self.mode = "NORMAL"
        self._abnormal_streak = 0
        self._normal_streak = 0

        # Diagnostics: every mode transition gets logged with the sim
        # time it happened at, so the switching behaviour itself can be
        # plotted and checked, not just inferred from the outcome.
        self.transition_log = []

    def _is_abnormal(self, nodes) -> bool:
        return any(nodes[n].queue_length >= self.queue_threshold for n in OFFLOAD_TARGETS)

    def choose_node(self, task, nodes: dict) -> str:
        abnormal = self._is_abnormal(nodes)

        if self.mode == "NORMAL":
            self._abnormal_streak = self._abnormal_streak + 1 if abnormal else 0
            if self._abnormal_streak >= self.trigger_streak:
                self.mode = "DISRUPTED"
                self._normal_streak = 0
                self.transition_log.append((task.arrival_time_ms, "NORMAL -> DISRUPTED"))
        else:  # DISRUPTED
            self._normal_streak = self._normal_streak + 1 if not abnormal else 0
            if self._normal_streak >= self.cooldown_streak:
                self.mode = "NORMAL"
                self._abnormal_streak = 0
                self.transition_log.append((task.arrival_time_ms, "DISRUPTED -> NORMAL"))

        active = self.rl_scheduler if self.mode == "DISRUPTED" else self.static_scheduler
        return active.choose_node(task, nodes)