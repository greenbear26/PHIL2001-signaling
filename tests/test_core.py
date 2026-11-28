import random

import numpy as np
import pytest

from signaling.analysis import (
    PARTIAL_POOLING,
    SIGNALING_SYSTEM,
    TOTAL_POOLING,
    best_label,
    classify,
    outcome_levels,
    outcome_names,
    outcome_thresholds,
    expected_payoff,
    information_bits,
    signal_meaning,
)
from signaling.game import Game, lewis_game
from signaling.learning import _draw, make_checkpoints, simulate

BIG = 1e9  # ball count that makes an urn effectively deterministic


def pure(mapping, n_out):
    """Urns that (almost) always return mapping[i] from urn i."""
    urns = np.ones((len(mapping), n_out))
    for i, j in enumerate(mapping):
        urns[i, j] = BIG
    return urns


# --- game -----------------------------------------------------------------

def test_lewis_game_defaults():
    g = lewis_game(3)
    assert (g.n_states, g.n_signals, g.n_acts) == (3, 3, 3)
    np.testing.assert_allclose(g.priors, [1 / 3] * 3)
    np.testing.assert_array_equal(g.sender_payoff, np.eye(3))
    assert g.common_interest


def test_lewis_game_normalises_priors():
    np.testing.assert_allclose(lewis_game(2, priors=[3, 1]).priors, [0.75, 0.25])


def test_game_rejects_negative_payoffs():
    with pytest.raises(ValueError):
        Game(2, 2, 2, np.array([0.5, 0.5]), -np.eye(2), np.eye(2))


# --- analysis -------------------------------------------------------------

def test_signaling_system_succeeds():
    g = lewis_game(3)
    # state s -> signal (s+1)%3 -> act s: a permuted but perfect system
    sender = pure([1, 2, 0], 3)
    receiver = pure([2, 0, 1], 3)
    assert expected_payoff(sender, receiver, g) == pytest.approx(1.0, abs=1e-6)
    assert classify(expected_payoff(sender, receiver, g), g) == SIGNALING_SYSTEM
    assert information_bits(sender, g) == pytest.approx(np.log2(3), abs=1e-6)


def test_total_pooling():
    g = lewis_game(3)
    sender = pure([0, 0, 0], 3)  # every state sends signal 0
    receiver = pure([1, 1, 1], 3)
    e = expected_payoff(sender, receiver, g)
    assert e == pytest.approx(1 / 3, abs=1e-6)
    assert classify(e, g) == TOTAL_POOLING
    assert information_bits(sender, g) == pytest.approx(0.0, abs=1e-6)


def test_partial_pooling():
    g = lewis_game(3)
    sender = pure([0, 0, 2], 3)    # states 0 and 1 share signal 0; state 2 sends signal 2
    receiver = pure([0, 1, 2], 3)  # signal 0 -> act 0, signal 2 -> act 2
    e = expected_payoff(sender, receiver, g)
    assert e == pytest.approx(2 / 3, abs=1e-6)
    assert classify(e, g) == PARTIAL_POOLING


def test_two_states_have_no_partial_pooling():
    g = lewis_game(2)
    assert classify(0.6, g) == TOTAL_POOLING
    assert classify(0.8, g) == SIGNALING_SYSTEM


def test_levels_with_enough_signals_match_old_cutoffs():
    g = lewis_game(3)
    np.testing.assert_allclose(outcome_levels(g), [1 / 3, 2 / 3, 1.0])
    np.testing.assert_allclose(outcome_thresholds(g), [0.5, 5 / 6])
    assert outcome_names(g) == [SIGNALING_SYSTEM, PARTIAL_POOLING, TOTAL_POOLING]


def test_fewer_signals_than_states():
    g = lewis_game(4, n_signals=2)
    np.testing.assert_allclose(outcome_levels(g), [0.25, 0.5])
    assert best_label(g) == "Best possible"
    assert outcome_names(g) == ["Best possible", TOTAL_POOLING]
    # states {0,1} -> signal 0 -> act 0, states {2,3} -> signal 1 -> act 2: success 1/2
    sender = pure([0, 0, 1, 1], 2)
    receiver = pure([0, 2], 4)
    e = expected_payoff(sender, receiver, g)
    assert e == pytest.approx(0.5, abs=1e-6)
    assert classify(e, g) == "Best possible"
    assert classify(0.27, g) == TOTAL_POOLING


def test_three_signals_for_four_states_has_partial_pooling():
    g = lewis_game(4, n_signals=3)
    assert outcome_names(g) == ["Best possible", PARTIAL_POOLING, TOTAL_POOLING]
    assert classify(0.75, g) == "Best possible"
    assert classify(0.5, g) == PARTIAL_POOLING


def test_unequal_priors_levels():
    g = lewis_game(3, priors=[0.5, 0.3, 0.2])
    np.testing.assert_allclose(outcome_levels(g), [0.5, 0.8, 1.0])


def test_expected_payoff_batches():
    g = lewis_game(2)
    sender = np.stack([pure([0, 1], 2), pure([0, 0], 2)])
    receiver = np.stack([pure([0, 1], 2), pure([0, 0], 2)])
    np.testing.assert_allclose(expected_payoff(sender, receiver, g), [1.0, 0.5], atol=1e-6)


def test_signal_meaning_is_posterior():
    g = lewis_game(2, priors=[0.75, 0.25])
    sender = np.ones((2, 2))  # both states send each signal half the time
    np.testing.assert_allclose(signal_meaning(sender, g), [[0.75, 0.25], [0.75, 0.25]])


# --- learning -------------------------------------------------------------

def test_draw_matches_weights():
    rng = np.random.default_rng(0)
    n = 200_000
    weights = np.tile([1.0, 2.0, 7.0], (n, 1))
    counts = np.bincount(_draw(weights, rng.random(n)), minlength=3) / n
    np.testing.assert_allclose(counts, [0.1, 0.2, 0.7], atol=0.005)


def test_checkpoints_cover_ends():
    cp = make_checkpoints(1000, 50)
    assert cp[0] == 0 and cp[-1] == 1000
    assert np.all(np.diff(cp) > 0)


def test_simulate_is_reproducible():
    g = lewis_game(2)
    a = simulate(g, 500, n_runs=3, seed=42)
    b = simulate(g, 500, n_runs=3, seed=42)
    np.testing.assert_array_equal(a.final_sender_urns, b.final_sender_urns)


def test_one_ball_added_per_success():
    g = lewis_game(3)
    r = simulate(g, 2000, n_runs=1, seed=3)
    successes = r.success_rate.sum()
    start = 3 * 3  # nine balls in each player's urns at the start
    assert r.final_sender_urns.sum() == pytest.approx(start + successes)
    assert r.final_receiver_urns.sum() == pytest.approx(start + successes)


def test_matches_reference_implementation():
    """The vectorised simulator should agree in distribution with a plain loop."""
    g = lewis_game(2)

    def reference(rng, rounds=100):
        s = [[1.0, 1.0], [1.0, 1.0]]
        r = [[1.0, 1.0], [1.0, 1.0]]
        for _ in range(rounds):
            st = rng.randrange(2)
            sig = rng.choices([0, 1], weights=s[st])[0]
            act = rng.choices([0, 1], weights=r[sig])[0]
            if act == st:
                s[st][sig] += 1
                r[sig][act] += 1
        return expected_payoff(np.array(s), np.array(r), g)

    rng = random.Random(0)
    ref = np.array([reference(rng) for _ in range(2000)])
    vec = simulate(g, 100, n_runs=2000, seed=0, n_checkpoints=2)
    got = expected_payoff(vec.final_sender_urns, vec.final_receiver_urns, g)
    # standard error of each mean is about 0.003
    assert got.mean() == pytest.approx(ref.mean(), abs=0.015)


def test_three_states_mostly_reach_signaling_systems():
    g = lewis_game(3)
    r = simulate(g, 5000, n_runs=300, seed=7, n_checkpoints=2)
    labels = classify(expected_payoff(r.final_sender_urns, r.final_receiver_urns, g), g)
    share = (labels == SIGNALING_SYSTEM).mean()
    assert 0.75 < share < 0.98


# --- unequal state probabilities ------------------------------------------

def test_states_drawn_at_prior_rates():
    """With a payoff of 1 every round, each state's urn gains one ball per visit."""
    priors = np.array([0.6, 0.3, 0.1])
    always = np.ones((3, 3))
    g = Game(3, 3, 3, priors, always, always.copy())
    n = 30_000
    r = simulate(g, n, n_runs=4, seed=5, n_checkpoints=2)
    visits = (r.final_sender_urns.sum(axis=2) - 3).sum(axis=0) / (4 * n)  # (S,)
    np.testing.assert_allclose(visits, priors, atol=0.01)


def test_impossible_state_never_learns():
    g = lewis_game(2, priors=[1.0, 0.0])
    r = simulate(g, 2000, n_runs=3, seed=1)
    np.testing.assert_array_equal(r.final_sender_urns[:, 1], np.ones((3, 2)))
    assert r.final_sender_urns[:, 0].sum() > 3 * 2


def test_priors_helpers():
    from signaling.ui import priors_equal, priors_text

    assert priors_equal([0.25] * 4)
    assert not priors_equal([0.7, 0.3])
    assert priors_text([0.5, 0.5]) == "equally likely states"
    assert priors_text([0.7, 0.3]) == "state probabilities 70% / 30%"


# --- conflicting interests and deception -----------------------------------

from signaling.analysis import (  # noqa: E402
    INFORMATIVE,
    PARTLY_INFORMATIVE,
    UNINFORMATIVE,
    deception_table,
    information_share,
    label_names,
    label_runs,
)
from signaling.game import PAYOFF_PRESETS, payoff_game  # noqa: E402


def preset(name, n=None):
    fixed, build = PAYOFF_PRESETS[name]
    return payoff_game(*build(fixed or n))


def test_presets_shapes_and_lewis_flag():
    assert preset("Common interest", 3).is_lewis
    pc = preset("Partial conflict")
    assert pc.n_states == 3 and not pc.is_lewis
    np.testing.assert_array_equal(pc.sender_payoff[0], [0, 1, 0])
    np.testing.assert_array_equal(pc.receiver_payoff, np.eye(3))
    tc = preset("Total conflict")
    np.testing.assert_array_equal(tc.sender_payoff, [[0, 1], [1, 0]])


def test_information_labels_for_conflict_games():
    g = preset("Total conflict")
    assert label_names(g) == [INFORMATIVE, PARTLY_INFORMATIVE, UNINFORMATIVE]
    separating = pure([0, 1], 2)
    pooling = pure([0, 0], 2)
    recv = pure([0, 1], 2)
    assert information_share(separating, g) == pytest.approx(1.0, abs=1e-6)
    assert label_runs(separating, recv, g) == INFORMATIVE
    assert label_runs(pooling, recv, g) == UNINFORMATIVE
    half = np.array([[3.0, 1.0], [1.0, 3.0]])  # signals lean towards states
    assert label_runs(half, recv, g) == PARTLY_INFORMATIVE


def test_lewis_game_keeps_success_labels():
    g = lewis_game(3)
    assert label_names(g)[0] == SIGNALING_SYSTEM
    assert label_runs(pure([0, 1, 2], 3), pure([0, 1, 2], 3), g) == SIGNALING_SYSTEM


def test_no_deception_with_common_interest():
    g = lewis_game(3)
    sender = pure([1, 1, 2], 3)    # states 1 and 2 pool on signal B: misleading but not exploitative
    receiver = pure([0, 0, 2], 3)
    t = deception_table(sender, receiver, g)
    assert t["misleading"][0, 1] and t["misleading"][1, 1]
    assert not t["deceptive"].any()
    assert t["rate"] == 0.0


def test_partial_conflict_deception():
    g = preset("Partial conflict")
    # State 1 sends signal B, the signal state 2 uses; the receiver does act 2 on B.
    sender = pure([1, 1, 2], 3)
    receiver = pure([0, 1, 2], 3)  # A -> act 1 (unused), B -> act 2, C -> act 3
    t = deception_table(sender, receiver, g)
    assert t["deceptive"][0, 1]          # state 1 sending B is deceptive
    assert not t["deceptive"][1, 1]      # state 2 sending B is honest about getting act 2
    assert not t["deceptive"][2].any()
    assert t["rate"] == pytest.approx(1 / 3, abs=1e-6)


def test_payoff_game_rejects_negative():
    with pytest.raises(ValueError):
        payoff_game(-np.eye(2), np.eye(2))


# --- costly signals ----------------------------------------------------------

from signaling.analysis import expected_cost, sender_net_payoff  # noqa: E402
from signaling.game import preset_costs  # noqa: E402


def test_no_costs_changes_nothing():
    g0 = lewis_game(3)
    g1 = payoff_game(np.eye(3), np.eye(3), signal_cost=np.zeros((3, 3)))
    assert g0.cost_baseline == 0 and not g1.has_costs
    a = simulate(g0, 1000, n_runs=5, seed=9)
    b = simulate(g1, 1000, n_runs=5, seed=9)
    np.testing.assert_array_equal(a.final_sender_urns, b.final_sender_urns)


def test_costs_subtracted_with_baseline():
    """Payoff 1 every round; signal B costs 0.5, so baseline 0.5.
    Signal A balls grow by 1.5 per use and signal B balls by 1.0."""
    always = np.ones((2, 2))
    cost = np.array([[0.0, 0.5], [0.0, 0.5]])
    g = payoff_game(always, always, signal_cost=cost)
    assert g.cost_baseline == 0.5
    r = simulate(g, 500, n_runs=3, seed=4)
    added_a = r.final_sender_urns[..., 0] - 1
    added_b = r.final_sender_urns[..., 1] - 1
    np.testing.assert_allclose(added_a / 1.5, np.round(added_a / 1.5))
    np.testing.assert_allclose(added_b, np.round(added_b))
    # receiver is unaffected by costs: one ball per round
    assert r.final_receiver_urns.sum() == pytest.approx(3 * (4 + 500))


def test_reinforcements_never_negative():
    fixed, build = PAYOFF_PRESETS["Handicap"]
    g = payoff_game(*build(fixed), signal_cost=preset_costs("Handicap", 2, 2))
    r = simulate(g, 3000, n_runs=20, seed=2, n_checkpoints=20)
    assert np.all(np.diff(r.sender_urns, axis=0) >= -1e-12)


def test_handicap_preset():
    fixed, build = PAYOFF_PRESETS["Handicap"]
    sender, receiver = build(fixed)
    np.testing.assert_array_equal(sender, [[0, 1], [0, 1]])
    np.testing.assert_array_equal(receiver, np.eye(2))
    np.testing.assert_allclose(preset_costs("Handicap", 2, 3), [[0, 1.2, 0], [0, 0.2, 0]])
    np.testing.assert_array_equal(preset_costs("Common interest", 3, 2), np.zeros((3, 2)))


def test_expected_cost_and_net_payoff():
    fixed, build = PAYOFF_PRESETS["Handicap"]
    g = payoff_game(*build(fixed), signal_cost=preset_costs("Handicap", 2, 2))
    honest = pure([0, 1], 2)        # state 1 sends free A, state 2 sends costly B
    receiver = pure([0, 1], 2)      # A -> act 1, B -> act 2
    assert expected_cost(honest, g) == pytest.approx(0.5 * 0.2, abs=1e-6)
    # sender gets act 2 only in state 2: payoff 0.5, minus cost 0.1
    assert sender_net_payoff(honest, receiver, g) == pytest.approx(0.4, abs=1e-6)


def test_negative_cost_rejected():
    with pytest.raises(ValueError):
        payoff_game(np.eye(2), np.eye(2), signal_cost=-np.ones((2, 2)))


def test_handicap_fixes_two_signals():
    from signaling.game import PRESET_SIGNALS

    assert PRESET_SIGNALS == {"Handicap": 2}
