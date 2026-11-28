import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from signaling.analysis import (
    INFO_HIGH,
    INFO_LOW,
    best_label,
    deception_table,
    expected_cost,
    expected_payoff,
    information_bits,
    information_share,
    label_runs,
    max_information_bits,
    outcome_levels,
    sender_net_payoff,
    signal_meaning,
    strategies,
)
from signaling.game import CUSTOM, payoff_game
from signaling.learning import simulate
from signaling.ui import (
    ACT_COLORS,
    INK_2,
    MAX_N,
    MUTED,
    SIGNAL_COLORS,
    act_label,
    base_layout,
    cost_note,
    cost_table,
    payoff_preset_select,
    payoff_tables,
    prior_sliders,
    priors_equal,
    priors_text,
    prob_column_config,
    prob_table,
    rolling_mean,
    signal_label,
    state_label,
    signals_control,
    states_control,
    unequal_note,
    urn_row_html,
)

ROUND_CHOICES = [100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000]


@st.cache_data(show_spinner="Simulating…")
def run_single(sender_pay: tuple, receiver_pay: tuple, cost: tuple, n_signals: int,
               priors: tuple[float, ...], n_rounds: int, balls: float, seed: int):
    game = payoff_game(np.array(sender_pay), np.array(receiver_pay), n_signals=n_signals,
                       priors=list(priors), signal_cost=np.array(cost))
    return simulate(game, n_rounds, n_runs=1, initial_balls=balls, seed=seed, n_checkpoints=300)


def as_key(table: np.ndarray) -> tuple:
    return tuple(tuple(float(v) for v in row) for row in table)


# --- controls --------------------------------------------------------------

if "seed" not in st.session_state:
    st.session_state.seed = 1

with st.sidebar:
    st.header("Setup")
    preset = payoff_preset_select()
    n_states = states_control(preset, default=2)
    n_signals = signals_control(preset, default=2)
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
summary = st.empty()  # filled in below, once we know whether the payoffs were edited
sender_pay, receiver_pay, payoff_name = payoff_tables(preset, n_states)
cost, cost_changed = cost_table(preset, n_states, n_signals)
if cost_changed:
    payoff_name = CUSTOM
cost_text = " with signal costs" if np.any(cost > 0) else ""
summary.caption(
    f"{payoff_name} payoffs{cost_text}. {n_states} states, {n_signals} signals and {n_states} acts, "
    f"{priors_text(priors)}. Urn learning for {n_rounds:,} rounds. Seed {seed}."
)

result = run_single(as_key(sender_pay), as_key(receiver_pay), as_key(cost), n_signals,
                    tuple(float(p) for p in priors), n_rounds, float(balls), int(seed))
game = result.game
lewis = game.is_lewis
checkpoints = result.checkpoints
sender_hist = result.sender_urns[:, 0]      # (C, S, M)
receiver_hist = result.receiver_urns[:, 0]  # (C, M, A)
exp_success = expected_payoff(sender_hist, receiver_hist, game)  # (C,) receiver's payoff
exp_sender = sender_net_payoff(sender_hist, receiver_hist, game)  # after signal costs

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
outcome_now = str(label_runs(S_now, R_now, game))
bits_now = float(information_bits(S_now, game))
info_help = (
    "Mutual information between state and signal. The most it can be here is "
    f"{max_information_bits(game):.2f} bits."
)

m1, m2, m3, m4 = st.columns(4)
if lewis:
    m1.metric("Expected success", f"{exp_success[ci]:.1%}",
              help="Chance of success next round if both draw from these urns.")
    m2.metric("Closest outcome", outcome_now)
    m3.metric("Information in signals", f"{bits_now:.2f} bits", help=info_help)
    if game.has_costs:
        m4.metric("Average cost paid", f"{expected_cost(S_now, game):.2f}",
                  help="Signal cost the sender pays per round with these urns.")
    else:
        m4.metric("Balls added so far", f"{S_now.sum() - n_states * n_signals * balls:,.0f}",
                  help="One per success, for each player.")
    if not priors_equal(game.priors):
        st.caption(unequal_note(game))
else:
    deception_now = deception_table(S_now, R_now, game)
    m1.metric("Sender's expected payoff", f"{exp_sender[ci]:.2f}",
              f"after paying {expected_cost(S_now, game):.2f} in costs" if game.has_costs else None,
              delta_color="off",
              help="Average payoff per round to the sender if both draw from these urns, "
                   "minus the average signal cost.")
    m2.metric("Receiver's expected payoff", f"{exp_success[ci]:.2f}",
              help="Average payoff per round to the receiver if both draw from these urns.")
    m3.metric("Information in signals", f"{bits_now:.2f} bits",
              f"{outcome_now} ({information_share(S_now, game):.0%} of max)",
              delta_color="off", help=info_help)
    m4.metric("Rounds with a deceptive signal", f"{deception_now['rate']:.0%}",
              help="Chance that a round involves a deceptive signal. See the table at the bottom.")

if game.has_costs:
    st.caption(cost_note(game))

# --- urns ---------------------------------------------------------------------

st.subheader("Sender's urns", help="One urn per state. Ball colours are signals.")
st.html(urn_row_html(S_now, [f"{s}" for s in state_names], SIGNAL_COLORS, signal_names))

st.subheader("Receiver's urns", help="One urn per signal. Ball colours are acts.")
st.html(urn_row_html(R_now, [f"{m}" for m in signal_names], ACT_COLORS, act_names))

# --- learning curve ----------------------------------------------------------

st.subheader("Learning curve")
log_x = st.toggle("Log scale for rounds", value=True)
x_cp = np.maximum(checkpoints, 1)


def finish(fig: go.Figure, y_title: str, percent: bool) -> None:
    fig.add_vline(x=max(t, 1), line=dict(color=INK_2, width=1))
    base_layout(fig, x_title="Round", y_title=y_title)
    if percent:
        fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
    fig.update_xaxes(type="log" if log_x else "linear")
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(fig, width="stretch")


if lewis:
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
    finish(fig, "Success rate", percent=True)
    st.caption(
        "**Expected** success is what the current urns would give on average. **Actual** "
        "success is the share of recent rounds that really succeeded, so it is noisier. "
        "The vertical line marks the round shown in the urns."
    )
else:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_cp, y=exp_sender, name="Sender", line=dict(color="#2a78d6", width=2),
                             hovertemplate="%{y:.2f}<extra>Sender</extra>"))
    fig.add_trace(go.Scatter(x=x_cp, y=exp_success, name="Receiver", line=dict(color="#eb6834", width=2),
                             hovertemplate="%{y:.2f}<extra>Receiver</extra>"))
    finish(fig, "Expected payoff per round", percent=False)

    info_hist = information_share(sender_hist, game)
    deception_hist = np.array([
        deception_table(sender_hist[i], receiver_hist[i], game)["rate"] for i in range(len(checkpoints))
    ])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_cp, y=info_hist, name="Information (share of max)",
                             line=dict(color="#2a78d6", width=2),
                             hovertemplate="%{y:.0%}<extra>Information</extra>"))
    fig.add_trace(go.Scatter(x=x_cp, y=deception_hist, name="Rounds with a deceptive signal",
                             line=dict(color="#eb6834", width=2),
                             hovertemplate="%{y:.0%}<extra>Deception</extra>"))
    for y, name in [(INFO_HIGH, "Informative"), (INFO_LOW, "Uninformative")]:
        fig.add_hline(y=y, line=dict(color=MUTED, width=1, dash="dot"),
                      annotation_text=name, annotation_position="bottom right",
                      annotation_font=dict(color=INK_2, size=11))
    finish(fig, "Share", percent=True)
    st.caption(
        "With conflicting interests, success means different things to each player, so runs "
        f"are labelled by **information**: informative at {INFO_HIGH:.0%} or more of the "
        f"maximum, uninformative at {INFO_LOW:.0%} or less. The vertical line marks the "
        "round shown in the urns."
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

# --- deception ------------------------------------------------------------------

if not lewis:
    st.subheader("Deception at this round")
    rows = []
    for s in range(n_states):
        for m in range(n_signals):
            use = deception_now["use"][s, m]
            if use < 0.01:
                continue
            rows.append({
                "State": state_names[s],
                "Signal": signal_names[m],
                "Sent in this state": use,
                "Misleading": "Yes" if deception_now["misleading"][s, m] else "No",
                "Sender gains": deception_now["sender_gain"][s, m],
                "Receiver loses": deception_now["receiver_loss"][s, m],
                "Deceptive": "Yes" if deception_now["deceptive"][s, m] else "No",
            })
    st.dataframe(
        pd.DataFrame(rows), hide_index=True, width="stretch",
        column_config={
            "Sent in this state": st.column_config.NumberColumn(format="percent"),
            "Sender gains": st.column_config.NumberColumn(format="%.2f"),
            "Receiver loses": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    st.caption(
        "Following Skyrms (2010), a signal sent in a state is **deceptive** when it is "
        "**misleading** (it raises the probability of some false state) *and* the acts it "
        "leads to give the sender more, and the receiver less, than the receiver would get "
        "by acting on the true state. Gains and losses are in payoff per round, compared "
        "with the receiver acting on the truth. Signals sent less than 1% of the time are hidden."
    )
    if payoff_name == "Total conflict":
        st.caption(
            "With total conflict, signals carry little information on average, but they drift: "
            "whenever a signal briefly correlates with the state, the sender can exploit it, so "
            "short bursts of deception show up even though nothing stable is being communicated."
        )
