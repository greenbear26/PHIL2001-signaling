"""Turning urn contents into strategies, payoffs and outcome labels."""

from __future__ import annotations

import numpy as np

from .game import Game

SIGNALING_SYSTEM = "Signaling"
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


def outcome_thresholds(game: Game) -> np.ndarray:
    """Cut-offs on expected success between neighbouring outcome levels.

    Returns the midpoints between consecutive values of ``outcome_levels``,
    in increasing order (one fewer than the number of levels).
    """
    levels = outcome_levels(game)
    return (levels[:-1] + levels[1:]) / 2.0


def max_groups(game: Game) -> int:
    """How many groups of states the players can tell apart at most.

    Each group needs its own signal and its own act, so this is the smallest of
    the number of states, signals and acts.
    """
    return min(game.n_states, game.n_signals, game.n_acts)


def outcome_levels(game: Game) -> np.ndarray:
    """Success rate of the best strategy that separates the states into k groups.

    In the Lewis game the receiver can do no better than guess the most likely
    state in each group, so the best k-group strategy succeeds with the sum of
    the k largest priors. Entry k-1 is that value, for k = 1 (total pooling:
    the receiver ignores the signal) up to ``max_groups`` (the best the
    signals allow). With n equally likely states and enough signals the levels
    are 1/n, 2/n, ..., 1.
    """
    top = np.sort(game.priors)[::-1]
    return np.cumsum(top)[: max_groups(game)]


def best_label(game: Game) -> str:
    """Name of the top outcome: a signaling system if the signals allow one."""
    k = max_groups(game)
    if k == game.n_states:
        return SIGNALING_SYSTEM
    return f"Best possible ({k} signal{'s' if k != 1 else ''})"


def outcome_names(game: Game) -> list[str]:
    """Outcome labels that can occur in this game, from best to worst."""
    k = max_groups(game)
    if k == 1:
        return [TOTAL_POOLING]
    names = [best_label(game)]
    if k > 2:
        names.append(PARTIAL_POOLING)
    return names + [TOTAL_POOLING]


def classify(success: np.ndarray | float, game: Game) -> np.ndarray:
    """Label each expected-success value with the outcome whose level is closest."""
    cuts = outcome_thresholds(game)
    k = np.searchsorted(cuts, np.asarray(success), side="right") + 1  # groups, 1..max
    top = max_groups(game)
    return np.where(
        k >= top,
        best_label(game) if top > 1 else TOTAL_POOLING,
        np.where(k == 1, TOTAL_POOLING, PARTIAL_POOLING),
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
