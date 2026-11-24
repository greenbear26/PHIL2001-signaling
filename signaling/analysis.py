"""Turning urn contents into strategies, payoffs and outcome labels."""

from __future__ import annotations

import numpy as np

from .game import Game

SIGNALING_SYSTEM = "Signaling system"
PARTIAL_POOLING = "Partial pooling"
TOTAL_POOLING = "Total pooling"
OUTCOMES = (SIGNALING_SYSTEM, PARTIAL_POOLING, TOTAL_POOLING)


def strategies(urns: np.ndarray) -> np.ndarray:
    """Normalise ball counts to choice probabilities along the last axis."""
    return urns / urns.sum(axis=-1, keepdims=True)


def expected_payoff(
    sender_urns: np.ndarray,
    receiver_urns: np.ndarray,
    game: Game,
    payoff: np.ndarray | None = None,
) -> np.ndarray:
    """Expected payoff per round if both players drew from the current urns.

    Works on a single run, (S, M) and (M, A), or a stack with any leading axes,
    (..., S, M) and (..., M, A). Defaults to the receiver's payoff, which in the
    Lewis game is the probability that the act fits the state.
    """
    payoff = game.receiver_payoff if payoff is None else payoff
    P = strategies(sender_urns)            # (..., S, M)
    Q = strategies(receiver_urns)          # (..., M, A)
    state_act = P @ Q                      # (..., S, A) = P(act | state)
    return np.einsum("s,...sa,sa->...", game.priors, state_act, payoff)


def outcome_thresholds(game: Game) -> tuple[float, float]:
    """Cut-offs on expected success that separate the three outcome types.

    In the Lewis game the stable end points have these success rates:
      signaling system: 1
      best partial pooling: 1 - min(priors)  (two states share a signal)
      total pooling: max(priors)  (the receiver ignores the signal)
    A run is labelled by whichever level its success is closest to. Each
    cut-off is the midpoint between two neighbouring levels.
    """
    p = np.sort(game.priors)
    total = p[-1]
    best_partial = 1.0 - p[0]
    hi = (1.0 + best_partial) / 2.0
    # With two states, partial pooling and total pooling are the same thing.
    lo = hi if game.n_states <= 2 else (total + best_partial) / 2.0
    return lo, hi


def classify(success: np.ndarray | float, game: Game) -> np.ndarray:
    """Label each expected-success value with an outcome type."""
    lo, hi = outcome_thresholds(game)
    success = np.asarray(success)
    return np.where(
        success >= hi,
        SIGNALING_SYSTEM,
        np.where(success >= lo, PARTIAL_POOLING, TOTAL_POOLING),
    )


def signal_meaning(sender_urns: np.ndarray, game: Game) -> np.ndarray:
    """P(state | signal) for a single run: what a signal tells you. Shape (M, S).

    A signal that is never sent has a uniform row by convention.
    """
    joint = game.priors[:, None] * strategies(sender_urns)   # (S, M)
    totals = joint.sum(axis=0)                                # (M,)
    with np.errstate(invalid="ignore", divide="ignore"):
        post = np.where(totals > 0, joint / totals, 1.0 / game.n_states)
    return post.T


def information_bits(sender_urns: np.ndarray, game: Game) -> np.ndarray:
    """Mutual information I(state; signal) in bits. Any leading axes are kept."""
    joint = game.priors[:, None] * strategies(sender_urns)   # (..., S, M)
    p_signal = joint.sum(axis=-2, keepdims=True)
    p_state = game.priors[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        terms = np.where(joint > 0, joint * np.log2(joint / (p_state * p_signal)), 0.0)
    return terms.sum(axis=(-2, -1))
