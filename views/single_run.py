import numpy as np
import plotly.graph_objects as go
import streamlit as st

from signaling.analysis import (
    classify,
    expected_payoff,
    information_bits,
    best_label,
    outcome_levels,
    signal_meaning,
    strategies,
)
from signaling.game import lewis_game
from signaling.learning import simulate
from signaling.ui import (
    ACT_COLORS,
    INK_2,
    MAX_N,
    MUTED,
    SIGNAL_COLORS,
    act_label,
    prior_sliders,
    priors_equal,
    priors_text,
    unequal_note,
    base_layout,
    prob_column_config,
    prob_table,
    rolling_mean,
    signal_label,
    state_label,
    urn_row_html,
)

ROUND_CHOICES = [100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000]


@st.cache_data(show_spinner="Simulating…")
def run_single(n_states: int, n_signals: int, priors: tuple[float, ...], n_rounds: int,
               balls: float, seed: int):
    game = lewis_game(n_states, n_signals=n_signals, priors=list(priors))
    return simulate(game, n_rounds, n_runs=1, initial_balls=balls, seed=seed, n_checkpoints=300)


# --- controls --------------------------------------------------------------

if "seed" not in st.session_state:
    st.session_state.seed = 1

with st.sidebar:
    st.header("Setup")
    n_states = st.slider("States (and acts)", 2, MAX_N, 2)
    n_signals = st.slider("Signals", 2, MAX_N, 2)
    priors = prior_sliders(n_states)
    n_rounds = st.select_slider("Rounds", ROUND_CHOICES, value=5_000)
    balls = st.number_input(
        "Starting balls of each colour", min_value=0.1, max_value=100.0, value=1.0, step=0.5,
        help="More starting balls make early learning slower and less driven by chance.",
    )
    seed = st.number_input("Random seed", min_value=0, step=1, key="seed")

    def _new_seed() -> None:
        st.session_state.seed = int(np.random.default_rng().integers(0, 1_000_000))

    st.button("New random run", width="stretch", on_click=_new_seed)

st.title("One sender, one receiver")
st.caption(
    f"{n_states} states, {n_signals} signals and {n_states} acts, {priors_text(priors)}. "
    f"Urn learning for "
    f"{n_rounds:,} rounds. Seed {seed}."
)

result = run_single(n_states, n_signals, tuple(float(p) for p in priors), n_rounds,
                    float(balls), int(seed))
game = result.game
checkpoints = result.checkpoints
sender_hist = result.sender_urns[:, 0]      # (C, S, M)
receiver_hist = result.receiver_urns[:, 0]  # (C, M, A)
exp_success = expected_payoff(sender_hist, receiver_hist, game)  # (C,)

state_names = [state_label(i) for i in range(n_states)]
signal_names = [signal_label(i) for i in range(n_signals)]
act_names = [act_label(i) for i in range(n_states)]

# --- time scrubber ----------------------------------------------------------

t = st.select_slider(
    "Show the urns after round",
    options=list(checkpoints),
    value=int(checkpoints[-1]),
    format_func=lambda x: f"{x:,}",
    help="Drag to replay learning. Snapshots are dense early on, where most of the change happens.",
)
ci = int(np.searchsorted(checkpoints, t))
S_now, R_now = sender_hist[ci], receiver_hist[ci]
e_now = float(exp_success[ci])
outcome_now = str(classify(e_now, game))

state_entropy = float(-(game.priors * np.log2(game.priors)).sum())
m1, m2, m3, m4 = st.columns(4)
m1.metric("Expected success", f"{e_now:.1%}", help="Chance of success next round if both draw from these urns.")
m2.metric("Closest outcome", outcome_now)
m3.metric(
    "Information in signals",
    f"{information_bits(S_now, game):.2f} bits",
    help=("Mutual information between state and signal. The most it can be is the "
          f"uncertainty about the state: {state_entropy:.2f} bits for these state probabilities."),
)
m4.metric("Balls added so far", f"{S_now.sum() - n_states * n_signals * balls:,.0f}",
          help="One per success, for each player.")
if not priors_equal(game.priors):
    st.caption(unequal_note(game))

# --- urns ---------------------------------------------------------------------

st.subheader("Sender's urns", help="One urn per state. Ball colours are signals.")
st.html(urn_row_html(S_now, [f"{s}" for s in state_names], SIGNAL_COLORS, signal_names))

st.subheader("Receiver's urns", help="One urn per signal. Ball colours are acts.")
st.html(urn_row_html(R_now, [f"{m}" for m in signal_names], ACT_COLORS, act_names))

# --- learning curve ----------------------------------------------------------

st.subheader("Learning curve")
log_x = st.toggle("Log scale for rounds", value=True)

fig = go.Figure()
window = max(10, n_rounds // 50)
rounds_axis = np.arange(1, n_rounds + 1)
roll = rolling_mean(result.success_rate, window)
step = max(1, n_rounds // 2000)  # thin the per-round line for drawing speed
fig.add_trace(go.Scatter(
    x=rounds_axis[::step], y=roll[::step], name=f"Actual success (last {window:,} rounds)",
    line=dict(color="#9ec5f4", width=2),
    hovertemplate="%{y:.1%}<extra>Actual</extra>",
))
x_cp = np.maximum(checkpoints, 1)
fig.add_trace(go.Scatter(
    x=x_cp, y=exp_success, name="Expected success",
    line=dict(color="#2a78d6", width=2),
    hovertemplate="%{y:.1%}<extra>Expected</extra>",
))
level_values = outcome_levels(game)
levels = {best_label(game): level_values[-1], "Total pooling": level_values[0]}
if len(level_values) > 2:
    levels["Partial pooling (best)"] = level_values[-2]
for name, y in levels.items():
    fig.add_hline(y=y, line=dict(color=MUTED, width=1, dash="dot"),
                  annotation_text=name, annotation_position="bottom right",
                  annotation_font=dict(color=INK_2, size=11))
fig.add_vline(x=max(t, 1), line=dict(color=INK_2, width=1))
base_layout(fig, x_title="Round", y_title="Success rate")
fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
fig.update_xaxes(type="log" if log_x else "linear")
fig.update_layout(hovermode="x unified")
st.plotly_chart(fig, width="stretch")
st.caption(
    "**Expected** success is what the current urns would give on average. **Actual** "
    "success is the share of recent rounds that really succeeded, so it is noisier. "
    "The vertical line marks the round shown in the urns."
)

# --- strategy tables ----------------------------------------------------------

st.subheader("Strategies at this round")
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("**Sender:** P(signal | state)")
    df = prob_table(strategies(S_now), state_names, signal_names)
    st.dataframe(df, column_config=prob_column_config(signal_names), width="content")
with c2:
    st.markdown("**Receiver:** P(act | signal)")
    df = prob_table(strategies(R_now), signal_names, act_names)
    st.dataframe(df, column_config=prob_column_config(act_names), width="content")
with c3:
    st.markdown("**Meaning:** P(state | signal)")
    df = prob_table(signal_meaning(S_now, game), signal_names, state_names)
    st.dataframe(df, column_config=prob_column_config(state_names), width="content")
st.caption(
    "A signal *means* a state when P(state | signal) is close to 100%. In a signaling "
    "system every row of the meaning table points to a single state."
)
