import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from signaling.analysis import (
    INFO_HIGH,
    INFO_LOW,
    SIGNALING_SYSTEM,
    best_label,
    classify,
    classify_information,
    deception_table,
    expected_cost,
    expected_payoff,
    information_share,
    label_names,
    max_groups,
    outcome_levels,
    outcome_thresholds,
    sender_net_payoff,
)
from signaling.game import CUSTOM, payoff_game
from signaling.learning import simulate
from signaling.ui import (
    INK_2,
    MAX_N,
    MUTED,
    OUTCOME_COLORS,
    base_layout,
    cost_note,
    cost_table,
    payoff_preset_select,
    payoff_tables,
    prior_sliders,
    priors_equal,
    priors_text,
    signals_control,
    states_control,
    unequal_note,
)

RUN_CHOICES = [100, 200, 500, 1_000, 2_000]
ROUND_CHOICES = [1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000, 1_000_000]

# Rough cost model measured on a laptop, used only for the time estimate shown.
SEC_PER_ROUND = 25e-6
SEC_PER_RUN_ROUND = 0.18e-6
DECEPTION_MIN = 0.05  # a run "uses deception" if at least this share of rounds is deceptive


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson confidence interval for a proportion."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def as_key(table: np.ndarray) -> tuple:
    return tuple(tuple(float(v) for v in row) for row in table)


with st.sidebar:
    st.header("Setup")
    preset = payoff_preset_select()
    n_states = states_control(preset, default=3)
    n_signals = signals_control(preset, default=3)
    priors = tuple(float(p) for p in prior_sliders(n_states))
    n_runs = st.select_slider("Independent runs", RUN_CHOICES, value=1_000)
    n_rounds = st.select_slider("Rounds per run", ROUND_CHOICES, value=20_000)
    balls = st.number_input("Starting balls of each colour", 0.1, 100.0, 1.0, 0.5)
    seed = st.number_input("Random seed", min_value=0, value=1, step=1)
    est = n_rounds * (SEC_PER_ROUND + n_runs * SEC_PER_RUN_ROUND)
    st.caption(f"Estimated time: about {est:,.0f} s" if est >= 1 else "Estimated time: under a second")
    go_clicked = st.button("Run batch", type="primary", width="stretch")

st.title("Many runs")
st.markdown(
    "Run many independent sender–receiver pairs from scratch and count how each one "
    "ends up. This is how the claims on the Overview page are checked."
)
sender_pay, receiver_pay, payoff_name = payoff_tables(preset, n_states)
cost, cost_changed = cost_table(preset, n_states, n_signals)
if cost_changed:
    payoff_name = CUSTOM

setup_game = payoff_game(sender_pay, receiver_pay, n_signals=n_signals, priors=list(priors),
                         signal_cost=cost)
if setup_game.is_lewis:
    best_success = outcome_levels(setup_game)[-1]
    if max_groups(setup_game) == n_states:
        why = f"{n_signals} signals are enough to give each of the {n_states} states its own signal."
    else:
        why = (
            f"With {n_signals} signals the {n_states} states can be split into at most "
            f"{n_signals} groups, and the receiver can only get one state per group right."
        )
    st.markdown(f"**Best possible success rate: {best_success:.0%}.** {why}")
else:
    st.markdown(
        "**The players' interests conflict**, so runs are labelled by how much "
        f"**information** the signals carry: informative at {INFO_HIGH:.0%} or more of the "
        f"maximum, uninformative at {INFO_LOW:.0%} or less."
    )

params = (as_key(sender_pay), as_key(receiver_pay), as_key(cost), n_signals, priors, n_runs, n_rounds,
          float(balls), int(seed))

if go_clicked:
    game = setup_game
    bar = st.progress(0.0, text="Simulating…")
    start = time.time()
    res = simulate(
        game, n_rounds, n_runs=n_runs, initial_balls=float(balls), seed=int(seed),
        n_checkpoints=60, progress=lambda f: bar.progress(f, text=f"Simulating… {f:.0%}"),
    )
    bar.empty()
    final_s, final_r = res.final_sender_urns, res.final_receiver_urns
    st.session_state.batch = {
        "params": params,
        "preset": payoff_name,
        "game": game,
        "checkpoints": res.checkpoints,
        "E": expected_payoff(res.sender_urns, res.receiver_urns, game),       # (C, R) receiver
        "E_sender": sender_net_payoff(final_s, final_r, game),  # (R,) after signal costs
        "cost": expected_cost(final_s, game),                     # (R,)
        "I": information_share(res.sender_urns, game),                         # (C, R)
        "deception": np.array([
            deception_table(final_s[i], final_r[i], game)["rate"] for i in range(n_runs)
        ]) if not game.is_lewis else np.zeros(n_runs),
        "seconds": time.time() - start,
    }

batch = st.session_state.get("batch")
if batch is None or len(batch["params"]) != len(params):  # none yet, or saved by an older version
    st.info("Choose a setup in the sidebar and press **Run batch**.")
    st.stop()

if batch["params"] != params:
    st.warning("The settings have changed since this batch ran. Press **Run batch** to update.")

_, _, _, b_signals, b_priors, b_runs, b_rounds, b_balls, b_seed = batch["params"]
game = batch["game"]
b_states = game.n_states
lewis = game.is_lewis
equal = priors_equal(b_priors)
checkpoints = batch["checkpoints"]

# The score each run is labelled by: success for the Lewis game, information otherwise.
if lewis:
    score = batch["E"]
    score_name = "Success"
    labels_over_time = classify(score, game)
else:
    score = batch["I"]
    score_name = "Information"
    labels_over_time = classify_information(score)
final = score[-1]
labels = labels_over_time[-1]
outcomes = label_names(game)
top = outcomes[0]

st.caption(
    f"{batch['preset']} payoffs{' with signal costs' if batch['game'].has_costs else ''} · {b_states} states, {b_signals} signals, {priors_text(b_priors)} · "
    f"{b_runs:,} runs × {b_rounds:,} rounds · {b_balls:g} starting balls · seed {b_seed} · "
    f"took {batch['seconds']:.1f} s"
)

# --- headline numbers ---------------------------------------------------------

cols = st.columns(len(outcomes))
for col, name in zip(cols, outcomes):
    k = int((labels == name).sum())
    lo_ci, hi_ci = wilson(k, b_runs)
    col.metric(name, f"{k / b_runs:.1%}", help="Share of runs that ended with this label.")
    col.caption(f"{k:,} of {b_runs:,} runs · 95% CI {lo_ci:.1%} to {hi_ci:.1%}")

if not lewis:
    deceptive_runs = int((batch["deception"] >= DECEPTION_MIN).sum())
    d1, d2, d3 = st.columns(3)
    d1.metric("Sender's average payoff", f"{batch['E_sender'].mean():.2f}",
              help="Expected payoff per round after the last round, minus signal costs, "
                   "averaged over runs.")
    if game.has_costs:
        d1.caption(f"After paying {batch['cost'].mean():.2f} per round in signal costs")
    d2.metric("Receiver's average payoff", f"{batch['E'][-1].mean():.2f}",
              help="Expected payoff per round after the last round, averaged over runs.")
    d3.metric("Runs using deception", f"{deceptive_runs / b_runs:.1%}",
              help=f"Runs where at least {DECEPTION_MIN:.0%} of rounds involve a deceptive signal "
                   "(misleading, and good for the sender at the receiver's expense).")
    d3.caption(f"Average share of deceptive rounds: {batch['deception'].mean():.0%}")

if lewis and game.has_costs:
    st.metric("Average cost paid", f"{batch['cost'].mean():.2f}",
              help="Signal cost the sender pays per round after the last round, averaged over runs.")
if game.has_costs:
    st.caption(cost_note(game))

if lewis and equal and b_states == 2 and b_signals == 2:
    stuck = int((labels != SIGNALING_SYSTEM).sum())
    st.info(
        "**Theorem (Argiento et al. 2009):** with two equally likely states, urn learners "
        "reach a signaling system with probability 1. "
        + (
            f"Here {stuck} run{'s' if stuck != 1 else ''} had not got there yet. "
            "The theorem is about the limit, and a run that starts near pooling can take a "
            "very long time to escape. Watch these runs' success rise in the chart below, "
            "or try more rounds."
            if stuck
            else "Every run here reached one."
        )
    )
elif lewis and equal and b_states == 3 and b_signals == 3:
    st.info(
        "**Simulation claim:** with three equally likely states, about one run in ten "
        "gets stuck in partial pooling. Unlike the two-state case, partial pooling here "
        "does not go away with more rounds: it is a stable trap."
    )
elif lewis and not equal:
    st.caption(unequal_note(game))
elif batch["preset"] == "Total conflict":
    st.caption(
        "With total conflict, signals carry little information on average, but they drift: "
        "whenever a signal briefly correlates with the state, the sender can exploit it. That "
        "is why many runs show some deception even though nothing stable is communicated."
    )

# --- outcome shares over time ---------------------------------------------------

st.subheader("How the outcomes develop")
shares = {name: (labels_over_time == name).mean(axis=1) for name in outcomes}
x = np.maximum(checkpoints, 1)
fig = go.Figure()
for name in outcomes:
    fig.add_trace(go.Scatter(
        x=x, y=shares[name], name=name, mode="lines",
        line=dict(color=OUTCOME_COLORS.get(name, OUTCOME_COLORS[SIGNALING_SYSTEM]), width=2),
        hovertemplate="%{y:.1%}<extra>" + name + "</extra>",
    ))
    fig.add_annotation(
        x=np.log10(x[-1]), y=shares[name][-1], text=f"{name} {shares[name][-1]:.0%}",
        xanchor="left", showarrow=False, xshift=6, font=dict(color=INK_2, size=12),
    )
base_layout(fig, x_title="Round", y_title="Share of runs")
fig.update_xaxes(type="log")
fig.update_yaxes(tickformat=".0%", range=[0, 1.02])
fig.update_layout(hovermode="x unified", margin=dict(r=170))
st.plotly_chart(fig, width="stretch")

# --- distribution of final scores -----------------------------------------------

st.subheader("Where the runs end up")
fig = go.Figure(go.Histogram(
    x=final, xbins=dict(start=0, end=1.0001, size=0.01),
    marker=dict(color="#2a78d6", line=dict(color="#fcfcfb", width=1)),
    hovertemplate=score_name + " %{x}<br>%{y} runs<extra></extra>",
))
cuts = outcome_thresholds(game) if lewis else [INFO_LOW, INFO_HIGH]
for thr in cuts:
    fig.add_vline(x=thr, line=dict(color=MUTED, width=1, dash="dot"))
if lewis:
    x_title = "Expected success after the last round"
    x_min = max(0, outcome_levels(game)[0] - 0.05)
else:
    x_title = "Information in the signals after the last round (share of the maximum)"
    x_min = 0
base_layout(fig, x_title=x_title, y_title="Runs", height=300)
fig.update_xaxes(tickformat=".0%", range=[x_min, 1.01])
st.plotly_chart(fig, width="stretch")

if lewis:
    levels = outcome_levels(game)
    if len(levels) > 2:
        hist_note = (
            "Dotted lines are the cut-offs used to label runs, set halfway between the success "
            "levels of neighbouring outcomes. Runs stuck in partial pooling form a separate "
            f"cluster near {levels[-2]:.0%} success. {top} gives {levels[-1]:.0%}."
        )
    else:
        hist_note = (
            f"Dotted line: the cut-off between total pooling at {levels[0]:.0%} success "
            f"and {top.lower()} at {levels[-1]:.0%}."
        )
else:
    hist_note = (
        f"Dotted lines: at or below {INFO_LOW:.0%} of the maximum information the signals "
        f"count as uninformative, at {INFO_HIGH:.0%} or more as informative."
    )
st.caption(hist_note)

# --- the runs that did not make it ----------------------------------------------

not_best = np.where(labels != top)[0]
if lewis:
    target = "a signaling system" if top == SIGNALING_SYSTEM else "the best possible outcome"
else:
    target = "informative signaling"
with st.expander(f"Runs that did not reach {target} ({len(not_best)})"):
    if len(not_best) == 0:
        st.write("None.")
    else:
        half = len(checkpoints) // 2
        df = pd.DataFrame({
            "Run": not_best + 1,
            "Outcome": labels[not_best],
            f"{score_name} at round {checkpoints[half]:,}": score[half, not_best],
            f"{score_name} at round {checkpoints[-1]:,}": final[not_best],
        })
        st.dataframe(
            df, hide_index=True, width="stretch",
            column_config={c: st.column_config.NumberColumn(format="percent") for c in df.columns[2:]},
        )
        st.caption(f"If {score_name.lower()} is still rising between the two columns, the run is still learning.")
