import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from signaling.analysis import (
    SIGNALING_SYSTEM,
    classify,
    expected_payoff,
    max_groups,
    best_label,
    outcome_levels,
    outcome_names,
    outcome_thresholds,
)
from signaling.game import lewis_game
from signaling.learning import simulate
from signaling.ui import (
    INK_2,
    MAX_N,
    MUTED,
    OUTCOME_COLORS,
    base_layout,
    prior_sliders,
    priors_equal,
    priors_text,
    unequal_note,
)

RUN_CHOICES = [100, 200, 500, 1_000, 2_000]
ROUND_CHOICES = [1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000, 1_000_000]

# Rough cost model measured on a laptop, used only for the time estimate shown.
SEC_PER_ROUND = 25e-6
SEC_PER_RUN_ROUND = 0.18e-6


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson confidence interval for a proportion."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


with st.sidebar:
    st.header("Setup")
    n_states = st.slider("States (and acts)", 2, MAX_N, 3)
    n_signals = st.slider("Signals", 2, MAX_N, 3)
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

setup_game = lewis_game(n_states, n_signals=n_signals, priors=list(priors))
best_success = outcome_levels(setup_game)[-1]
if max_groups(setup_game) == n_states:
    why = f"{n_signals} signals are enough to give each of the {n_states} states its own signal."
else:
    why = (
        f"With {n_signals} signals the {n_states} states can be split into at most "
        f"{n_signals} groups, and the receiver can only get one state per group right."
    )
st.markdown(f"**Best possible success rate: {best_success:.0%}.** {why}")

params = (n_states, n_signals, priors, n_runs, n_rounds, float(balls), int(seed))

if go_clicked:
    game = lewis_game(n_states, n_signals=n_signals, priors=list(priors))
    bar = st.progress(0.0, text="Simulating…")
    start = time.time()
    res = simulate(
        game, n_rounds, n_runs=n_runs, initial_balls=float(balls), seed=int(seed),
        n_checkpoints=60, progress=lambda f: bar.progress(f, text=f"Simulating… {f:.0%}"),
    )
    bar.empty()
    st.session_state.batch = {
        "params": params,
        "game": game,
        "checkpoints": res.checkpoints,
        "E": expected_payoff(res.sender_urns, res.receiver_urns, game),  # (C, R)
        "seconds": time.time() - start,
    }

batch = st.session_state.get("batch")
if batch is None or len(batch["params"]) != len(params):  # none yet, or saved by an older version
    st.info("Choose a setup in the sidebar and press **Run batch**.")
    st.stop()

if batch["params"] != params:
    st.warning("The settings have changed since this batch ran. Press **Run batch** to update.")

b_states, b_signals, b_priors, b_runs, b_rounds, b_balls, b_seed = batch["params"]
equal = priors_equal(b_priors)
game = batch["game"]
E = batch["E"]
checkpoints = batch["checkpoints"]
final = E[-1]
labels = classify(final, game)

st.caption(
    f"{b_states} states, {b_signals} signals, {priors_text(b_priors)} · {b_runs:,} runs × {b_rounds:,} rounds · "
    f"{b_balls:g} starting balls · seed {b_seed} · took {batch['seconds']:.1f} s"
)

# --- headline numbers ---------------------------------------------------------

outcomes = outcome_names(game)
cols = st.columns(len(outcomes))
for col, name in zip(cols, outcomes):
    k = int((labels == name).sum())
    lo_ci, hi_ci = wilson(k, b_runs)
    col.metric(name, f"{k / b_runs:.1%}", help="Share of runs whose final expected success is closest to this outcome.")
    col.caption(f"{k:,} of {b_runs:,} runs · 95% CI {lo_ci:.1%} to {hi_ci:.1%}")

if equal and b_states == 2 and b_signals == 2:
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
elif equal and b_states == 3 and b_signals == 3:
    st.info(
        "**Simulation claim:** with three equally likely states, about one run in ten "
        "gets stuck in partial pooling. Unlike the two-state case, partial pooling here "
        "does not go away with more rounds: it is a stable trap."
    )
elif not equal:
    st.caption(unequal_note(game))

# --- outcome shares over time ---------------------------------------------------

st.subheader("How the outcomes develop")
shares = {name: (classify(E, game) == name).mean(axis=1) for name in outcomes}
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

# --- distribution of final success ----------------------------------------------

st.subheader("Where the runs end up")
fig = go.Figure(go.Histogram(
    x=final, xbins=dict(start=0, end=1.0001, size=0.01),
    marker=dict(color="#2a78d6", line=dict(color="#fcfcfb", width=1)),
    hovertemplate="Success %{x}<br>%{y} runs<extra></extra>",
))
for thr in outcome_thresholds(game):
    fig.add_vline(x=thr, line=dict(color=MUTED, width=1, dash="dot"))
base_layout(fig, x_title="Expected success after the last round", y_title="Runs", height=300)
fig.update_xaxes(tickformat=".0%", range=[max(0, outcome_levels(game)[0] - 0.05), 1.01])
st.plotly_chart(fig, width="stretch")
levels = outcome_levels(game)
top = best_label(game)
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
st.caption(hist_note)

# --- the runs that did not make it ----------------------------------------------

not_best = np.where(labels != top)[0]
target = "a signaling system" if top == SIGNALING_SYSTEM else "the best possible outcome"
with st.expander(f"Runs that did not reach {target} ({len(not_best)})"):
    if len(not_best) == 0:
        st.write("None.")
    else:
        half = len(checkpoints) // 2
        df = pd.DataFrame({
            "Run": not_best + 1,
            "Outcome": labels[not_best],
            f"Success at round {checkpoints[half]:,}": E[half, not_best],
            f"Success at round {checkpoints[-1]:,}": final[not_best],
        })
        st.dataframe(
            df, hide_index=True, width="stretch",
            column_config={c: st.column_config.NumberColumn(format="percent") for c in df.columns[2:]},
        )
        st.caption("If success is still rising between the two columns, the run is still learning.")
