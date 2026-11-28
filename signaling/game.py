"""Lewis signaling games.

Nature draws a state with probability ``priors[s]``. The sender sees the state
and sends a signal. The receiver sees only the signal and picks an act. Each
player then gets a payoff that depends on the state and the act.

In the basic Lewis game the two players share one payoff: 1 when the act fits
the state (act index == state index) and 0 otherwise. Sender and receiver
payoffs are kept separate so that later phases (conflicting interests, costly
signals) can reuse the same structure.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Game:
    n_states: int
    n_signals: int
    n_acts: int
    priors: np.ndarray            # shape (n_states,), sums to 1
    sender_payoff: np.ndarray     # shape (n_states, n_acts)
    receiver_payoff: np.ndarray   # shape (n_states, n_acts)
    # Cost to the sender of sending each signal in each state, shape (n_states, n_signals).
    # None means no costs.
    signal_cost: np.ndarray | None = field(default=None)

    def __post_init__(self) -> None:
        if self.signal_cost is None:
            object.__setattr__(self, "signal_cost", np.zeros((self.n_states, self.n_signals)))
        cost = np.asarray(self.signal_cost, dtype=float)
        object.__setattr__(self, "signal_cost", cost)
        if cost.shape != (self.n_states, self.n_signals):
            raise ValueError("signal_cost must have shape (n_states, n_signals)")
        if np.any(cost < 0):
            raise ValueError("signal costs must be non-negative")
        if self.priors.shape != (self.n_states,):
            raise ValueError("priors must have one entry per state")
        if not np.isclose(self.priors.sum(), 1.0):
            raise ValueError("priors must sum to 1")
        if np.any(self.priors < 0):
            raise ValueError("priors must be non-negative")
        for name in ("sender_payoff", "receiver_payoff"):
            pay = getattr(self, name)
            if pay.shape != (self.n_states, self.n_acts):
                raise ValueError(f"{name} must have shape (n_states, n_acts)")
            # Urn learning adds payoffs as balls, so they cannot be negative.
            if np.any(pay < 0):
                raise ValueError(f"{name} must be non-negative for urn learning")

    @property
    def has_costs(self) -> bool:
        return bool(np.any(self.signal_cost > 0))

    @property
    def cost_baseline(self) -> float:
        """Constant added to every sender reinforcement so it is never negative.

        Urn learning adds balls, so payoff minus cost cannot go below zero. Adding
        the largest cost to every reinforcement keeps the ranking of outcomes
        (a costly mistake still adds fewer balls than a cheap success) at the
        price of slower learning. With no costs the baseline is 0, so the
        original game is unchanged.
        """
        return float(self.signal_cost.max())

    @property
    def common_interest(self) -> bool:
        return bool(np.array_equal(self.sender_payoff, self.receiver_payoff))

    @property
    def is_lewis(self) -> bool:
        """Both players are paid 1 exactly when the act matches the state.

        The success-based outcome labels (signaling, pooling) only make sense
        for this payoff structure.
        """
        lewis = lewis_payoff(self.n_states, self.n_acts)
        return bool(
            np.array_equal(self.sender_payoff, lewis)
            and np.array_equal(self.receiver_payoff, lewis)
        )


def lewis_payoff(n_states: int, n_acts: int) -> np.ndarray:
    """1 when act index == state index, else 0."""
    payoff = np.zeros((n_states, n_acts))
    for s in range(min(n_states, n_acts)):
        payoff[s, s] = 1.0
    return payoff


# Payoff presets: name -> (number of states it needs or None for any, builder).
# Each builder takes the number of states and returns (sender, receiver) payoffs.
def _common(n: int) -> tuple[np.ndarray, np.ndarray]:
    return lewis_payoff(n, n), lewis_payoff(n, n)


def _partial_conflict(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Receiver wants act = state. Sender agrees, except in state 1, where it wants act 2."""
    receiver = lewis_payoff(n, n)
    sender = receiver.copy()
    sender[0] = 0.0
    sender[0, 1] = 1.0
    return sender, receiver


def _total_conflict(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Receiver wants act = state; sender wants any other act."""
    receiver = lewis_payoff(n, n)
    return 1.0 - receiver, receiver


def _handicap(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Sender always wants act 2; receiver wants act 2 only in state 2 (high quality)."""
    receiver = lewis_payoff(n, n)
    sender = np.zeros((n, n))
    sender[:, 1] = 1.0
    return sender, receiver


PAYOFF_PRESETS = {
    "Common interest": (None, _common),
    "Partial conflict": (3, _partial_conflict),
    "Total conflict": (2, _total_conflict),
    "Handicap": (2, _handicap),
}


# Presets that only make sense with a set number of signals. In the handicap
# game an extra, free signal would let a low-quality sender hide, so it is
# fixed at two: one free signal and one costly one.
PRESET_SIGNALS = {"Handicap": 2}


def _handicap_costs(n_states: int, n_signals: int) -> np.ndarray:
    """Signal B costs more than act 2 is worth in state 1, and little in state 2."""
    cost = np.zeros((n_states, n_signals))
    cost[0, 1] = 1.2
    cost[1, 1] = 0.2
    return cost


def preset_costs(preset: str, n_states: int, n_signals: int) -> np.ndarray:
    """Starting signal costs for a payoff preset: zero except for the handicap game."""
    if preset == "Handicap":
        return _handicap_costs(n_states, n_signals)
    return np.zeros((n_states, n_signals))
CUSTOM = "Custom"


def payoff_game(
    sender_payoff: np.ndarray,
    receiver_payoff: np.ndarray,
    n_signals: int | None = None,
    priors: np.ndarray | list[float] | None = None,
    signal_cost: np.ndarray | None = None,
) -> Game:
    """A signaling game with any (non-negative) payoff tables, acts = columns."""
    sender_payoff = np.asarray(sender_payoff, dtype=float)
    receiver_payoff = np.asarray(receiver_payoff, dtype=float)
    n_states, n_acts = receiver_payoff.shape
    n_signals = n_states if n_signals is None else n_signals
    if priors is None:
        priors = np.full(n_states, 1.0 / n_states)
    priors = np.asarray(priors, dtype=float)
    return Game(
        n_states=n_states,
        n_signals=n_signals,
        n_acts=n_acts,
        priors=priors / priors.sum(),
        sender_payoff=sender_payoff,
        receiver_payoff=receiver_payoff,
        signal_cost=signal_cost,
    )


def lewis_game(
    n_states: int = 2,
    n_signals: int | None = None,
    n_acts: int | None = None,
    priors: np.ndarray | list[float] | None = None,
) -> Game:
    """The standard Lewis game: payoff 1 to both when act index == state index."""
    n_signals = n_states if n_signals is None else n_signals
    n_acts = n_states if n_acts is None else n_acts
    if priors is None:
        priors = np.full(n_states, 1.0 / n_states)
    priors = np.asarray(priors, dtype=float)
    priors = priors / priors.sum()

    payoff = lewis_payoff(n_states, n_acts)

    return Game(
        n_states=n_states,
        n_signals=n_signals,
        n_acts=n_acts,
        priors=priors,
        sender_payoff=payoff,
        receiver_payoff=payoff.copy(),
    )
