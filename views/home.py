import streamlit as st

st.title("Lewis signaling game")

st.markdown(
    """
A **sender** sees a state of the world and sends a signal. A **receiver** sees
only the signal and picks an act. Both get paid when the act fits the state.

At the start, no signal means anything: both players choose at random. The
question is whether, and when, simple reinforcement learning makes the
signals come to *mean* something, and when it gets **stuck**.
"""
)

c1, c2 = st.columns(2)
with c1:
    st.subheader("The game")
    st.markdown(
        """
1. Nature picks one of *n* states, each equally likely by default.
2. The sender sees the state and sends one of *n* signals.
3. The receiver sees the signal and does one of *n* acts.
4. If the act matches the state, both get a payoff of 1. Otherwise both get 0.

This is David Lewis's signaling game, as studied by Skyrms (2010).
"""
    )
with c2:
    st.subheader("Urn learning")
    st.markdown(
        """
- The sender has **one urn per state**, holding balls for each signal.
- The receiver has **one urn per signal**, holding balls for each act.
- Each player draws a ball at random from the relevant urn and does what it says.
- **On success**, each player puts the ball back and adds another of the same
  colour. **On failure**, the ball just goes back.
- Every urn starts with one ball of each color, so all choices start out
  equally likely.

This is Roth–Erev reinforcement in its simplest form: what worked becomes
more likely.
"""
    )

st.subheader("Possible outcomes")
st.markdown(
    """
| Outcome | What it looks like | Success rate (equal states) |
|---|---|---|
| **Signaling** | Each state gets its own signal, and the receiver decodes it correctly. | 100% |
| **Partial pooling** | Some states share a signal, so the receiver can only guess between them. | e.g. 2/3 with 3 states |
| **Total pooling** | Signals carry no information, so the receiver ignores them. | 1/*n* |

A run is labelled by its **expected success rate**, the chance of success if
both players drew from their current urns, using whichever level above it is
closest to.

With **fewer signals than states**, a full signaling system is impossible.
With *m* signals the best the players can do is separate the states into *m*
groups, which gives *m*/*n* success when the states are equally likely. That
outcome is labelled **Best possible**.
"""
)

st.subheader("What to check")
st.markdown(
    """
- **Two equally likely states:** urn learners reach a signaling system with
  probability 1. This is a theorem: Argiento, Pemantle, Skyrms & Volkov (2009).
  The theorem is about the limit, though, and a few runs can take a very long
  time to get there.
- **Three equally likely states:** about one run in ten gets stuck in partial
  pooling. This comes from simulations, not a theorem.

Use **One sender, one receiver** to watch a single run's urns change, and
**Many runs** to estimate how often each outcome happens.
"""
)

st.subheader("Unequal state probabilities")
st.markdown(
    """
Both pages have sliders for **how often each state occurs**. When one state is
much more common, a receiver that ignores the signal and always guesses that
state already does well, so there is less to gain from learning to signal.
The two-state theorem only covers equally likely states.
"""
)

st.subheader("Conflicting interests and deception")
st.markdown(
    """
Choose **Payoffs** in the sidebar to give the sender and receiver different
interests:

- **Partial conflict** (3 states): the sender agrees with the receiver, except
  in state 1, where it wants act 2. The sender learns to send state 2's signal
  in state 1.
- **Total conflict** (2 states): the sender always wants the receiver to be wrong.
- **Your own game:** the payoff tables are always editable. Pick a preset as a
  starting point and change any cell; an edited game is labelled **Custom**.

With conflict, "success" means different things to each player, so runs are
labelled by how much **information** the signals carry instead. Following
Skyrms (2010), a signal is **deceptive** when it is misleading (it raises the
probability of a false state) *and* it benefits the sender at the receiver's
expense.
"""
)

st.subheader("Costly signals")
st.markdown(
    """
Both pages have a **signal costs** table: what the sender pays to send each
signal in each state. Costs can depend on the state.

- **Handicap** preset (2 states): the sender always wants act 2, but the
  receiver only wants it in state 2. Signal B costs 1.2 in state 1 (more than
  act 2 is worth) and 0.2 in state 2. Only a high-quality sender can afford B,
  so B can become an honest signal. Without the costs, the signal carries no
  information.
- In any other game, enter costs to see whether learning steers around an
  expensive signal.

Urn learning cannot add a negative number of balls, so with costs the sender
adds *payoff − cost + the largest cost*. This keeps the better choice better,
but narrows the gap, so learning is slower.
"""
)

with st.expander("Coming later"):
    st.markdown(
        """
- Inventing new signals
- A population version
"""
    )

with st.expander("Reading"):
    st.markdown(
        """
- Skyrms, B. (2010). *Signals: Evolution, Learning, and Information*. Oxford University Press. Chapters 1, 6 and 8.
- Argiento, R., Pemantle, R., Skyrms, B., & Volkov, S. (2009). Learning to signal: Analysis of a micro-level reinforcement model. *Stochastic Processes and their Applications*, 119(2), 373–390.
- Huttegger, S., Skyrms, B., Smead, R., & Zollman, K. (2010). Evolutionary dynamics of Lewis signaling games: signaling systems vs. partial pooling. *Synthese*, 172(1), 177–191.
"""
    )
