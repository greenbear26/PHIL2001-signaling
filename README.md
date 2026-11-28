# Signaling games simulator

A Streamlit app for exploring how meaning can emerge in Lewis signaling games.
A sender sees a state and sends a signal, a receiver sees the signal and acts,
and both learn by urn (Roth–Erev) reinforcement.

The app has three pages:

- **Overview**: the game, the learning rule, and what to look for.
- **One sender, one receiver**: follow a single run, with drawings of every urn.
- **Many runs**: run many games at once and count how often each outcome happens.

Both simulation pages support unequal state probabilities, conflicting interests
(with a deception check), and costly signals.

### Cloud page
This page is hosted with Streamlit Community Cloud [here](https://phil2001-signaling-simulation.streamlit.app/). If the app is down, click the button to restart it and it will pop up in a few seconds.

## Run it locally

Requires Python 3.10 or newer (developed on 3.13).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Run the tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Project layout

```
app.py              entry point and page navigation
views/              one file per page
signaling/
  game.py           games, payoff presets, signal costs
  learning.py       urn learning, simulated for many runs at once
  analysis.py       expected payoffs, outcome labels, information, deception
  ui.py             shared Streamlit controls, urn drawings, chart styling
tests/              pytest checks of the model
```

## Reading

- Skyrms, B. (2010). *Signals: Evolution, Learning, and Information*. Oxford University Press.
- Argiento, R., Pemantle, R., Skyrms, B., & Volkov, S. (2009). Learning to signal: Analysis of a micro-level reinforcement model. *Stochastic Processes and their Applications*, 119(2), 373–390.
- Huttegger, S., Skyrms, B., Smead, R., & Zollman, K. (2010). Evolutionary dynamics of Lewis signaling games: signaling systems vs. partial pooling. *Synthese*, 172(1), 177–191.
