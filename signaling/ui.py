"""Shared Streamlit helpers: labels, colours, urn drawings and charts."""

from __future__ import annotations

import html
import string

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# Validated categorical palette (light theme). Signals and acts take separate
# halves so a sender's urn is never confused with a receiver's.
SIGNAL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # blue, orange, aqua, yellow
ACT_COLORS = ["#e87ba4", "#008300", "#6250d6", "#e34948"]      # magenta, green, violet, red
OUTCOME_COLORS = {
    "Signaling": "#2a78d6",
    "Partial pooling": "#eb6834",
    "Total pooling": "#1baf7a",
    # information-based labels for games with conflicting interests
    "Informative": "#2a78d6",
    "Partly informative": "#eb6834",
    "Uninformative": "#1baf7a",
}

INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

MAX_N = 4  # palette supports four signals and four acts


def state_label(i: int) -> str:
    return f"State {i + 1}"


def signal_label(i: int) -> str:
    return f"Signal {string.ascii_uppercase[i]}"


def act_label(i: int) -> str:
    return f"Act {i + 1}"


# --- sidebar controls ------------------------------------------------------

def prior_sliders(n_states: int) -> np.ndarray:
    """One slider per state for how often it occurs; returns normalised probabilities.

    Sliders set relative weights (1 to 100), so they never have to add up to
    anything. The resulting probabilities are shown underneath.
    """
    import streamlit as st

    st.markdown("**How often each state occurs**")
    weights = np.array([
        st.slider(state_label(i), 1, 100, 50, key=f"prior_weight_{i}",
                  help="Relative weight. Equal weights mean equally likely states.")
        for i in range(n_states)
    ], dtype=float)
    priors = weights / weights.sum()
    st.caption(" · ".join(f"{state_label(i)}: {p:.0%}" for i, p in enumerate(priors)))
    return priors


PAYOFF_HELP = (
    "Who gets paid for which act in which state. Common interest is the Lewis game. "
    "With conflict, the sender sometimes wants the receiver to do the wrong act."
)


def payoff_preset_select() -> str:
    import streamlit as st

    from .game import PAYOFF_PRESETS

    return st.selectbox("Payoffs", list(PAYOFF_PRESETS), help=PAYOFF_HELP)


def states_control(preset: str, default: int) -> int:
    """States slider, or a fixed number when the payoff preset needs one."""
    import streamlit as st

    from .game import PAYOFF_PRESETS

    fixed = PAYOFF_PRESETS.get(preset, (None, None))[0]
    if fixed is not None:
        st.caption(f"States (and acts): **{fixed}**, set by the {preset.lower()} payoffs")
        return fixed
    return st.slider("States (and acts)", 2, MAX_N, default)


def signals_control(preset: str, default: int) -> int:
    """Signals slider, or a fixed number when the payoff preset needs one."""
    import streamlit as st

    from .game import PRESET_SIGNALS

    fixed = PRESET_SIGNALS.get(preset)
    if fixed is not None:
        st.caption(f"Signals: **{fixed}**, set by the {preset.lower()} payoffs")
        return fixed
    return st.slider("Signals", 2, MAX_N, default)


def payoff_tables(preset: str, n_states: int) -> tuple[np.ndarray, np.ndarray, str]:
    """Show editable payoff tables, filled in from the chosen preset.

    Returns (sender, receiver, name). ``name`` is the preset's name while the
    tables still match it, and "Custom" once either table has been edited.
    """
    import streamlit as st

    from .game import CUSTOM, PAYOFF_PRESETS

    rows = [state_label(i) for i in range(n_states)]
    cols = [act_label(i) for i in range(n_states)]
    preset_tables = PAYOFF_PRESETS[preset][1](n_states)

    st.caption(
        "Rows are states, columns are acts. Each number is how many balls that player "
        "adds after that act in that state, so payoffs are whole numbers from 0 to 5. "
        "The preset fills in the tables; edit any cell to make your own game."
    )
    c1, c2 = st.columns(2)
    out = []
    for col, who, start in zip((c1, c2), ("Sender", "Receiver"), preset_tables):
        with col:
            st.markdown(f"**{who}'s payoff**")
            edited = st.data_editor(
                pd.DataFrame(start.astype(int), index=rows, columns=cols),
                # A new key per preset, so switching presets reloads its values.
                key=f"payoff_{who.lower()}_{preset}_{n_states}",
                width="stretch",
                column_config={
                    c: st.column_config.NumberColumn(c, min_value=0, max_value=5, step=1)
                    for c in cols
                },
            )
            out.append(edited.fillna(0).to_numpy(dtype=float).clip(0, 5))

    unchanged = all(np.array_equal(a, b) for a, b in zip(out, preset_tables))
    name = preset if unchanged else CUSTOM
    if not unchanged:
        st.caption(f"Edited from the {preset.lower()} preset, so this game is labelled **Custom**.")
    return out[0], out[1], name


def cost_table(preset: str, n_states: int, n_signals: int) -> tuple[np.ndarray, bool]:
    """Editable signal costs (states x signals), filled in from the preset.

    Returns (costs, changed), where ``changed`` says whether they differ from
    the preset's starting costs.
    """
    import streamlit as st

    from .game import preset_costs

    rows = [state_label(i) for i in range(n_states)]
    cols = [signal_label(i) for i in range(n_signals)]
    start = preset_costs(preset, n_states, n_signals)

    st.markdown("**Signal costs** (paid by the sender)")
    edited = st.data_editor(
        pd.DataFrame(start, index=rows, columns=cols),
        key=f"cost_{preset}_{n_states}_{n_signals}",
        width="stretch",
        column_config={
            c: st.column_config.NumberColumn(c, min_value=0.0, max_value=5.0, step=0.1, format="%.1f")
            for c in cols
        },
    )
    cost = edited.fillna(0).to_numpy(dtype=float).clip(0, 5)
    st.caption(
        "Rows are states, columns are signals: what the sender pays to send that signal in "
        "that state. A cost can depend on the state, as in the handicap game."
    )
    return cost, not np.allclose(cost, start)


def cost_note(game) -> str:
    """Explains the learning-rule adjustment that costs require."""
    return (
        f"**With signal costs,** the sender adds payoff − cost + {game.cost_baseline:.1f} balls "
        "after each round. The extra amount (the largest cost) keeps the number of balls added "
        "from going negative without changing which choices are better, but it narrows the "
        "gap between them, so learning is slower than without costs."
    )


def priors_equal(priors: np.ndarray | tuple) -> bool:
    return bool(np.allclose(priors, np.mean(priors)))


def priors_text(priors: np.ndarray | tuple) -> str:
    """Short description for captions, e.g. 'equally likely' or '70% / 30%'."""
    if priors_equal(priors):
        return "equally likely states"
    return "state probabilities " + " / ".join(f"{p:.0%}" for p in priors)


def unequal_note(game) -> str:
    """Caution shown when states are not equally likely: outcome levels crowd together."""
    from .analysis import outcome_levels

    levels = outcome_levels(game)
    return (
        "**States are not equally likely.** Ignoring the signal and always guessing the "
        f"most common state already gives {levels[0]:.0%} success, against "
        f"{levels[-1]:.0%} at best. Outcome labels are based on success, so with the "
        "levels this close a run that is still learning can be labelled as pooling. "
        "Check the information in the signals too."
    )


# --- urn drawings ----------------------------------------------------------

MAX_DOTS = 60  # beyond this, each drawn ball stands for several real balls


def _apportion(counts: np.ndarray, n_dots: int) -> np.ndarray:
    """Split ``n_dots`` across categories in proportion to ``counts`` (largest remainder)."""
    share = counts / counts.sum() * n_dots
    dots = np.floor(share).astype(int)
    remainder = n_dots - dots.sum()
    if remainder > 0:
        dots[np.argsort(-(share - dots))[:remainder]] += 1
    return dots


def urn_svg(counts: np.ndarray, colors: list[str], ball_labels: list[str], title: str) -> str:
    """Draw one urn as an SVG: a vase holding coloured balls, layered by colour."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    exact = total <= MAX_DOTS and np.allclose(counts, np.round(counts))
    n_dots = int(round(total)) if exact else MAX_DOTS
    dots = _apportion(counts, n_dots) if total > 0 else np.zeros_like(counts, dtype=int)

    w, h = 150, 170
    cols, r, gap = 8, 4.5, 1.2
    pitch = 2 * r + gap
    x0 = (w - cols * pitch) / 2 + r
    y_bottom = 150

    circles = []
    k = 0
    for kind, n in enumerate(dots):
        for _ in range(n):
            row, col = divmod(k, cols)
            cx = x0 + col * pitch + (r if row % 2 else 0) * 0.5
            cy = y_bottom - r - row * (pitch - 1)
            circles.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{colors[kind]}" '
                f'stroke="{SURFACE}" stroke-width="1"/>'
            )
            k += 1

    # A simple vase: narrow neck, wide belly, flat foot.
    vase = (
        "M 48 14 L 102 14 L 100 26 C 98 34 132 44 136 72 "
        "C 140 106 132 140 118 156 L 32 156 C 18 140 10 106 14 72 "
        "C 18 44 52 34 50 26 Z"
    )
    scale_note = "" if exact else f"each ball ≈ {total / MAX_DOTS:,.0f} balls"
    legend = "".join(
        f'<div style="display:flex;align-items:center;gap:6px;">'
        f'<span style="width:10px;height:10px;border-radius:50%;background:{colors[i]};'
        f'display:inline-block;flex:none;"></span>'
        f'<span>{html.escape(ball_labels[i])}</span>'
        f'<span style="margin-left:auto;font-variant-numeric:tabular-nums;color:{INK};">'
        f"{counts[i]:,.0f} · {counts[i] / total:.0%}</span></div>"
        for i in range(len(counts))
    )
    return f"""
<div style="width:170px;font-family:{FONT};font-size:12px;color:{INK_2};">
  <div style="font-weight:600;color:{INK};font-size:13px;margin-bottom:2px;">{html.escape(title)}</div>
  <svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img"
       aria-label="{html.escape(title)} urn">
    <path d="{vase}" fill="{SURFACE}" stroke="{AXIS}" stroke-width="2"/>
    {''.join(circles)}
  </svg>
  <div style="display:flex;flex-direction:column;gap:2px;">{legend}</div>
  <div style="color:{MUTED};font-size:11px;margin-top:2px;min-height:14px;">{scale_note}</div>
</div>"""


def urn_row_html(urns: np.ndarray, titles: list[str], colors: list[str], ball_labels: list[str]) -> str:
    items = "".join(urn_svg(u, colors, ball_labels, t) for u, t in zip(urns, titles))
    return f'<div style="display:flex;flex-wrap:wrap;gap:20px;">{items}</div>'


# --- tables ----------------------------------------------------------------

def prob_table(probs: np.ndarray, row_labels: list[str], col_labels: list[str]) -> pd.DataFrame:
    return pd.DataFrame(probs, index=row_labels, columns=col_labels)


def prob_column_config(columns: list[str]) -> dict:
    """Show each probability as a percentage."""
    import streamlit as st

    return {
        c: st.column_config.NumberColumn(format="percent", help=f"Probability of {c}")
        for c in columns
    }


# --- charts ----------------------------------------------------------------

def base_layout(fig: go.Figure, *, x_title: str, y_title: str, height: int = 340) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=INK_2, size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        hoverlabel=dict(bgcolor="white", font=dict(family=FONT, color=INK)),
    )
    fig.update_xaxes(title=x_title, gridcolor=GRID, linecolor=AXIS, zeroline=False,
                     tickfont=dict(color=MUTED))
    fig.update_yaxes(title=y_title, gridcolor=GRID, linecolor=AXIS, zeroline=False,
                     tickfont=dict(color=MUTED))
    return fig


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    window = max(1, min(window, len(x)))
    c = np.cumsum(np.insert(x.astype(float), 0, 0.0))
    out = np.empty(len(x))
    out[window - 1:] = (c[window:] - c[:-window]) / window
    # shorter windows at the start
    out[: window - 1] = c[1:window] / np.arange(1, window)
    return out
