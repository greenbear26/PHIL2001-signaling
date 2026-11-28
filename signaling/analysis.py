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


def expected_cost(sender_urns: np.ndarray, game: Game) -> np.ndarray:
    """Average signal cost the sender pays per round with the current urns (any leading axes)."""
    P = strategies(sender_urns)                                  # (..., S, M)
    return np.einsum("s,...sm,sm->...", game.priors, P, game.signal_cost)


def sender_net_payoff(sender_urns: np.ndarray, receiver_urns: np.ndarray, game: Game) -> np.ndarray:
    """Sender's expected payoff minus expected signal cost, per round."""
    gross = expected_payoff(sender_urns, receiver_urns, game, game.sender_payoff)
    return gross - expected_cost(sender_urns, game)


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
    return f"Best possible"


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


# --- information-based labels (games with conflicting interests) -------------

INFORMATIVE = "Informative"
PARTLY_INFORMATIVE = "Partly informative"
UNINFORMATIVE = "Uninformative"
INFO_HIGH = 0.9   # share of the maximum information needed to count as informative
INFO_LOW = 0.1    # at or below this share, signals count as uninformative


def max_information_bits(game: Game) -> float:
    """Most information the signals could carry about the state.

    This is the uncertainty about the state, capped at log2(signals) when
    there are fewer signals than states.
    """
    p = game.priors[game.priors > 0]
    entropy = float(-(p * np.log2(p)).sum())
    return min(entropy, float(np.log2(game.n_signals)))


def information_share(sender_urns: np.ndarray, game: Game) -> np.ndarray:
    """Information in the signals as a share (0 to 1) of the maximum possible."""
    top = max_information_bits(game)
    if top <= 0:
        return np.zeros(np.shape(sender_urns)[:-2])
    return information_bits(sender_urns, game) / top


def classify_information(share: np.ndarray | float) -> np.ndarray:
    share = np.asarray(share)
    return np.where(
        share >= INFO_HIGH,
        INFORMATIVE,
        np.where(share > INFO_LOW, PARTLY_INFORMATIVE, UNINFORMATIVE),
    )


def label_names(game: Game) -> list[str]:
    """Labels used for this game, best first: success-based for the Lewis game,
    information-based for any other payoffs."""
    if game.is_lewis:
        return outcome_names(game)
    return [INFORMATIVE, PARTLY_INFORMATIVE, UNINFORMATIVE]


def label_runs(sender_urns: np.ndarray, receiver_urns: np.ndarray, game: Game) -> np.ndarray:
    """Outcome label for each run (any leading axes), using the right scheme for the game."""
    if game.is_lewis:
        return classify(expected_payoff(sender_urns, receiver_urns, game), game)
    return classify_information(information_share(sender_urns, game))


# --- deception (Skyrms 2010, ch. 6) --------------------------------------------

MISLEAD_TOL = 0.05   # a false state's probability must rise by this much
PAYOFF_TOL = 1e-6


def deception_table(sender_urns: np.ndarray, receiver_urns: np.ndarray, game: Game) -> dict:
    """Which signals, sent in which states, are deceptive. Single run only.

    Following Skyrms (2010), signal m sent in state s is deceptive when:
      misleading: m raises the probability of some false state s' above its
        prior (by at least MISLEAD_TOL), and
      exploitative: the acts the receiver takes on m pay the sender more, and
        the receiver less, than the act the receiver would choose if it knew
        the true state.

    Returns arrays of shape (S, M): use (P(m | s)), misleading, sender_gain,
    receiver_loss, deceptive. Also "rate": the chance that a round involves a
    deceptive signal.
    """
    P = strategies(sender_urns)                       # (S, M)
    Q = strategies(receiver_urns)                     # (M, A)
    post = signal_meaning(sender_urns, game)          # (M, S)

    S = game.n_states
    misleading = np.zeros((S, game.n_signals), dtype=bool)
    for s in range(S):
        others = [x for x in range(S) if x != s]
        misleading[s] = (post[:, others] - game.priors[others] >= MISLEAD_TOL).any(axis=1)

    # The act the receiver would pick knowing the state (ties: the one best for the sender).
    best_act = np.empty(S, dtype=int)
    for s in range(S):
        row = game.receiver_payoff[s]
        candidates = np.flatnonzero(np.isclose(row, row.max()))
        best_act[s] = candidates[np.argmax(game.sender_payoff[s, candidates])]

    sender_on = Q @ game.sender_payoff.T              # (M, S): sender's expected payoff for m in s
    receiver_on = Q @ game.receiver_payoff.T          # (M, S)
    idx = np.arange(S)
    sender_gain = sender_on.T - game.sender_payoff[idx, best_act][:, None]      # (S, M)
    receiver_loss = game.receiver_payoff[idx, best_act][:, None] - receiver_on.T

    deceptive = misleading & (sender_gain > PAYOFF_TOL) & (receiver_loss > PAYOFF_TOL)
    rate = float((game.priors[:, None] * P * deceptive).sum())
    return {
        "use": P,
        "misleading": misleading,
        "sender_gain": sender_gain,
        "receiver_loss": receiver_loss,
        "deceptive": deceptive,
        "rate": rate,
    }
