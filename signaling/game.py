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

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Game:
    n_states: int
    n_signals: int
    n_acts: int
    priors: np.ndarray            # shape (n_states,), sums to 1
    sender_payoff: np.ndarray     # shape (n_states, n_acts)
    receiver_payoff: np.ndarray   # shape (n_states, n_acts)

    def __post_init__(self) -> None:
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
    def common_interest(self) -> bool:
        return bool(np.array_equal(self.sender_payoff, self.receiver_payoff))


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

    payoff = np.zeros((n_states, n_acts))
    for s in range(min(n_states, n_acts)):
        payoff[s, s] = 1.0

    return Game(
        n_states=n_states,
        n_signals=n_signals,
        n_acts=n_acts,
        priors=priors,
        sender_payoff=payoff,
        receiver_payoff=payoff.copy(),
    )
