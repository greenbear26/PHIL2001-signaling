"""Urn (Roth-Erev) reinforcement learning for signaling games.

Sender: one urn per state, holding balls for each signal.
Receiver: one urn per signal, holding balls for each act.

Each round:
  1. Nature draws a state from the priors.
  2. The sender draws a ball from that state's urn; its colour is the signal.
  3. The receiver draws a ball from that signal's urn; its colour is the act.
  4. Each player returns the ball and adds as many extra balls of the same
     colour as their payoff. In the Lewis game that means one extra ball on
     success and nothing on failure.

With signal costs, the sender adds payoff - cost + baseline balls, where the
baseline is the largest cost (see Game.cost_baseline) so the number added
is never negative.

Many independent runs are simulated at once, vectorised over the first array
axis, so a batch of 1,000 runs costs about the same Python overhead as one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .game import Game


@dataclass
class SimulationResult:
    game: Game
    n_rounds: int
    n_runs: int
    checkpoints: np.ndarray        # (C,) rounds completed at each snapshot
    sender_urns: np.ndarray        # (C, R, S, M) ball counts at each checkpoint
    receiver_urns: np.ndarray      # (C, R, M, A)
    success_rate: np.ndarray       # (n_rounds,) fraction of runs that succeeded each round

    @property
    def final_sender_urns(self) -> np.ndarray:
        return self.sender_urns[-1]

    @property
    def final_receiver_urns(self) -> np.ndarray:
        return self.receiver_urns[-1]


def make_checkpoints(n_rounds: int, n_points: int = 200) -> np.ndarray:
    """Snapshot times: log-spaced early (where learning is fast) plus evenly spaced."""
    half = max(n_points // 2, 2)
    log_pts = np.geomspace(1, max(n_rounds, 1), half)
    lin_pts = np.linspace(0, n_rounds, half)
    pts = np.unique(np.round(np.concatenate([[0], log_pts, lin_pts])).astype(int))
    return pts[(pts >= 0) & (pts <= n_rounds)]


def _draw(weights: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Draw one index per row with probability proportional to ``weights``.

    weights: (R, K) non-negative; u: (R,) uniforms in [0, 1).
    """
    cum = np.cumsum(weights, axis=1)
    target = u * cum[:, -1]
    idx = (cum <= target[:, None]).sum(axis=1)
    return np.minimum(idx, weights.shape[1] - 1)


def simulate(
    game: Game,
    n_rounds: int,
    n_runs: int = 1,
    initial_balls: float = 1.0,
    seed: int | None = None,
    n_checkpoints: int = 200,
    progress: Callable[[float], None] | None = None,
) -> SimulationResult:
    """Run ``n_runs`` independent urn-learning games for ``n_rounds`` rounds each.

    ``progress``, if given, is called with the fraction completed (0 to 1)
    about a hundred times during the run.
    """
    rng = np.random.default_rng(seed)
    S, M, A = game.n_states, game.n_signals, game.n_acts
    R = n_runs

    sender = np.full((R, S, M), float(initial_balls))
    receiver = np.full((R, M, A), float(initial_balls))

    checkpoints = make_checkpoints(n_rounds, n_checkpoints)
    snap_sender = np.empty((len(checkpoints), R, S, M))
    snap_receiver = np.empty((len(checkpoints), R, M, A))
    next_cp = 0

    success_rate = np.empty(n_rounds, dtype=np.float32)
    runs = np.arange(R)
    cum_priors = np.cumsum(game.priors)
    hit = game.receiver_payoff > 0  # "act fits state" for the success chart
    report_every = max(n_rounds // 100, 1)
    baseline = game.cost_baseline  # 0 without costs; keeps reinforcements non-negative

    def snapshot(t: int) -> None:
        nonlocal next_cp
        while next_cp < len(checkpoints) and checkpoints[next_cp] == t:
            snap_sender[next_cp] = sender
            snap_receiver[next_cp] = receiver
            next_cp += 1

    snapshot(0)
    for t in range(n_rounds):
        u = rng.random((3, R))
        states = np.minimum(np.searchsorted(cum_priors, u[0], side="right"), S - 1)
        signals = _draw(sender[runs, states], u[1])
        acts = _draw(receiver[runs, signals], u[2])

        sender[runs, states, signals] += (
            game.sender_payoff[states, acts] - game.signal_cost[states, signals] + baseline
        )
        receiver[runs, signals, acts] += game.receiver_payoff[states, acts]

        success_rate[t] = hit[states, acts].mean()
        snapshot(t + 1)
        if progress is not None and (t + 1) % report_every == 0:
            progress((t + 1) / n_rounds)

    return SimulationResult(
        game=game,
        n_rounds=n_rounds,
        n_runs=R,
        checkpoints=checkpoints,
        sender_urns=snap_sender,
        receiver_urns=snap_receiver,
        success_rate=success_rate,
    )
