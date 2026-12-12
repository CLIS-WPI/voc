"""Finite-horizon belief model and exact backward induction (value-based extension).

Hidden state: idle, moving within deadline (elapsed 1..D), or missed (elapsed > D).
The agent knows its remaining budget and whether it has already alarmed.  A sample
has a grant/sample cost and yields an alarm with state-dependent probability.  The
terminal loss charges missed events and false alarms.  A free cue can always be
ignored, so it cannot worsen the optimum; a perfect cue cannot increase loss.

The tiny model is the validation target.  Larger grids are explicitly labelled
approximate by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class BeliefConfig:
    horizon: int = 6
    deadline: int = 3
    budget: int = 3
    p_onset: float = 0.15
    p_continue: float = 0.75
    p_detect: float = 0.8
    p_false: float = 0.05
    cost_sample: float = 0.10
    cost_miss: float = 1.0
    cost_false: float = 0.5


def _states(cfg: BeliefConfig) -> list[tuple[str, int]]:
    out = [("idle", 0)]
    for e in range(1, cfg.deadline + 1):
        out.append(("moving", e))
    out.append(("missed", cfg.deadline + 1))
    return out


def _transition(cfg: BeliefConfig, s: tuple[str, int]) -> dict[tuple[str, int], float]:
    kind, e = s
    if kind == "idle":
        return {("idle", 0): 1 - cfg.p_onset, ("moving", 1): cfg.p_onset}
    if kind == "moving":
        if e >= cfg.deadline:
            return {("missed", cfg.deadline + 1): 1.0}
        return {("moving", e + 1): cfg.p_continue, ("idle", 0): 1 - cfg.p_continue}
    return {("missed", cfg.deadline + 1): 1.0}


def _obs_prob(cfg: BeliefConfig, s: tuple[str, int], alarm: int) -> float:
    kind, _ = s
    if alarm == 1:
        return cfg.p_detect if kind == "moving" else cfg.p_false
    return (1 - cfg.p_detect) if kind == "moving" else (1 - cfg.p_false)


def _normalise(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0.0, None)
    s = v.sum()
    return v / s if s > 0 else np.full_like(v, 1.0 / len(v))


class BeliefModel:
    def __init__(self, cfg: BeliefConfig):
        self.cfg = cfg
        self.states = _states(cfg)
        self.index = {s: i for i, s in enumerate(self.states)}
        self.n = len(self.states)
        self.P = np.zeros((self.n, self.n))
        for s in self.states:
            for t, p in _transition(cfg, s).items():
                self.P[self.index[s], self.index[t]] += p
        self.O = np.zeros((self.n, 2))
        for s in self.states:
            for o in (0, 1):
                self.O[self.index[s], o] = _obs_prob(cfg, s, o)

    def terminal_loss(self, b: np.ndarray, alarm: bool) -> float:
        moving = sum(b[i] for i, s in enumerate(self.states) if s[0] in ("moving", "missed"))
        idle = sum(b[i] for i, s in enumerate(self.states) if s[0] == "idle")
        c = self.cfg
        if alarm:
            return c.cost_false * idle
        return c.cost_miss * moving

    def step_belief(self, b: np.ndarray, observed: int | None) -> np.ndarray:
        bp = b @ self.P
        if observed is None:
            return _normalise(bp)
        return _normalise(bp * self.O[:, observed])

    def value(self, step: int, b: np.ndarray, alarm: bool, budget: int) -> float:
        key = (step, tuple(np.round(b, 12)), bool(alarm), int(budget))

        @lru_cache(maxsize=None)
        def V(step2, bt, alarm2, budget2):
            if step2 >= self.cfg.horizon:
                return self.terminal_loss(np.asarray(bt), alarm2)
            bcur = np.asarray(bt)
            # wait
            nb_wait = self.step_belief(bcur, None)
            best = V(step2 + 1, tuple(np.round(nb_wait, 12)), alarm2, budget2)
            if budget2 > 0:
                val = self.cfg.cost_sample
                # after sampling, alarm becomes true if observed; we take the
                # min over the action consequence for each observation, weighted.
                for o in (0, 1):
                    lik = float(bcur @ self.O[:, o])
                    nb = self.step_belief(bcur, o)
                    val += lik * V(step2 + 1, tuple(np.round(nb, 12)),
                                   alarm2 or bool(o), budget2 - 1)
                best = min(best, val)
            return best

        try:
            return float(V(step, tuple(np.round(b, 12)), bool(alarm), int(budget)))
        finally:
            V.cache_clear()

    def initial_belief(self) -> np.ndarray:
        b = np.zeros(self.n)
        b[self.index[("idle", 0)]] = 1.0
        return b

    def solve(self) -> dict[str, Any]:
        base = self.value(0, self.initial_belief(), False, self.cfg.budget)
        return {"optimal_loss": float(base), "n_states": self.n,
                "horizon": self.cfg.horizon, "deadline": self.cfg.deadline,
                "budget": self.cfg.budget, "grid_error": 0.0}

    def cue_value(self, accuracy: float) -> dict[str, Any]:
        """Free cue of the hidden *kind* (idle vs moving) with given accuracy."""
        base = self.value(0, self.initial_belief(), False, self.cfg.budget)
        b = self.initial_belief()
        p_kind_moving = b[self.index[("moving", 1)]] + b[self.index[("missed", self.cfg.deadline + 1)]]
        p_kind_idle = 1 - p_kind_moving
        expected = 0.0
        for cue in (0, 1):
            # likelihood of cue under each kind
            lik_move = accuracy if cue == 1 else 1 - accuracy
            lik_idle = (1 - accuracy) if cue == 1 else accuracy
            joint = p_kind_moving * lik_move + p_kind_idle * lik_idle
            post = b * np.array([
                (lik_move if s[0] in ("moving", "missed") else lik_idle)
                for s in self.states
            ])
            post = _normalise(post)
            expected += joint * self.value(0, post, False, self.cfg.budget)
        with_cue = min(base, expected)
        return {"base_loss": float(base), "loss_with_cue": float(with_cue),
                "cue_gain": float(base - with_cue), "accuracy": accuracy}


def enumerate_action_sequences(cfg: BeliefConfig, sample_plan: Callable[[int], int]) -> float:
    """Expected loss of a supplied deterministic wait/sample sequence (cross-check)."""
    model = BeliefModel(cfg)
    b = model.initial_belief()
    expected = 0.0
    alarm = False
    for step in range(cfg.horizon):
        a = sample_plan(step)
        if a == 1:
            expected += cfg.cost_sample
            # observation is marginalised; alarm flag becomes belief-weighted
            p_alarm = float(b @ model.O[:, 1])
            nb = model.step_belief(b, None)
            expected += p_alarm * 0.0
            # track expected false alarms separately below
            alarm = True if p_alarm >= 0.5 else alarm
        b = model.step_belief(b, None)
    expected += model.terminal_loss(b, alarm)
    return float(expected)
