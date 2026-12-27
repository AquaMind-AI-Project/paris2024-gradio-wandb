"""Tab 5: AI Prediction.

The user describes an athlete (age, gender, sport, country, optional height) and gets:
  - the estimated probability of winning a medal at Paris 2024,
  - an explanation: how much each input pushes the estimate up or down
    (exact Shapley values, computed here without any extra library),
  - a "what if" curve: the estimate when only the age or the height changes,
  - two feedback buttons.

Every prediction and every feedback can be logged to Weights & Biases (latency,
inputs, predicted probability) to monitor the live app. Logging is OFF by default and
is switched on with the environment variable LOG_TO_WANDB=1 (see the notes at the end).

app.py only calls build_ai_tab().
"""
import hashlib
import os
import threading
import time
import uuid
from datetime import datetime
from math import factorial
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.tab_athletes import ATHLETES  # the cleaned athletes table (height 0 -> missing)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "medal_model.joblib"
FEATURES = ["age", "gender", "sport", "country_code", "height"]
BACKGROUND_ROWS = 300          # reference athletes used by the explanation
LOG_TO_WANDB = os.getenv("LOG_TO_WANDB") == "1"
WANDB_PROJECT = os.getenv("WANDB_PROJECT", "paris2024-olympics")

# Scores measured once on the held-out test part (see the W&B run "Final evaluation")
MODEL_FACTS = {"roc_auc": 0.892, "brier": 0.082}
# Cross-validation that keeps each team (country + sport + gender) in one fold: python -m src.evaluate
GROUPED_FACTS = {"roc_auc": 0.639, "brier": 0.160, "baseline_brier": 0.151}


# --------------------------------------------------------------------------
# Data and model
# --------------------------------------------------------------------------
def _prepare_table():
    df = ATHLETES.copy()
    df["sport"] = df["disciplines_list"].str[0]          # same rule as in training: first sport
    return df.dropna(subset=["sport", "gender", "country_code"])


TABLE = _prepare_table()
SPORTS = sorted(TABLE["sport"].unique())
GENDERS = sorted(TABLE["gender"].unique())
_countries = (TABLE[["country", "country_code"]].drop_duplicates()
              .sort_values("country"))
COUNTRY_CHOICES = [(f"{c} ({code})", code) for c, code in zip(_countries["country"], _countries["country_code"])]
COUNTRY_NAME = dict(zip(_countries["country_code"], _countries["country"]))

# The dataset does not say which unit the heights use: detect it from the values.
_heights = TABLE["height"].dropna()
HEIGHT_IN_METERS = bool(len(_heights)) and float(_heights.median()) < 3
HEIGHT_UNIT = "m" if HEIGHT_IN_METERS else "cm"
HEIGHT_RANGE = (1.2, 2.3) if HEIGHT_IN_METERS else (120.0, 230.0)


def _load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


MODEL = _load_model()
MODEL_SHA = hashlib.sha1(MODEL_PATH.read_bytes()).hexdigest()[:8] if MODEL is not None else None

def _pick_background(rows=BACKGROUND_ROWS, tries=40):
    """A reference group of athletes that is representative of all athletes.

    A small random sample can have an average prediction a few points away from the
    average of all athletes. Among a few random samples we keep the one whose average
    prediction is the closest to the average over all athletes.
    """
    everyone = TABLE[FEATURES].reset_index(drop=True)
    all_pred = MODEL.predict_proba(everyone)[:, 1]
    best = None
    for seed in range(tries):
        idx = np.random.default_rng(seed).choice(len(everyone), size=min(rows, len(everyone)), replace=False)
        gap = abs(all_pred[idx].mean() - all_pred.mean())
        if best is None or gap < best[0]:
            best = (gap, idx)
    return everyone.iloc[best[1]].reset_index(drop=True), all_pred


if MODEL is not None:
    # REFERENCE = what the model predicts for all athletes of these Games (used for monitoring)
    BACKGROUND, REFERENCE = _pick_background()
else:
    BACKGROUND, REFERENCE = None, None


# --------------------------------------------------------------------------
# Explanation: exact Shapley values (no extra library)
# --------------------------------------------------------------------------
def shapley(x):
    """How much does each input move the estimate, compared with the average athlete?

    v(S) = average prediction when the inputs in S take the user's values and the
    other inputs are taken from reference athletes. The Shapley value of an input is
    its average marginal effect over all the ways of adding the inputs one by one.
    With 5 inputs this is only 32 coalitions, so it is computed exactly, in one batch.
    The values add up to: prediction - average prediction.
    """
    n = len(FEATURES)
    blocks = []
    for mask in range(1 << n):
        block = BACKGROUND.copy()
        for j, col in enumerate(FEATURES):
            if mask & (1 << j):
                block[col] = x[col]
        blocks.append(block)
    proba = MODEL.predict_proba(pd.concat(blocks, ignore_index=True))[:, 1]
    v = proba.reshape(1 << n, len(BACKGROUND)).mean(axis=1)

    phi = np.zeros(n)
    for i in range(n):
        for mask in range(1 << n):
            if mask & (1 << i):
                continue
            s = bin(mask).count("1")
            weight = factorial(s) * factorial(n - s - 1) / factorial(n)
            phi[i] += weight * (v[mask | (1 << i)] - v[mask])
    return phi, float(v[0])          # contributions, and the average prediction


# --------------------------------------------------------------------------
# Monitoring in Weights & Biases (never allowed to break the app)
# --------------------------------------------------------------------------
_run = None
_run_lock = threading.Lock()


def _get_run():
    global _run
    if not LOG_TO_WANDB:
        return None
    with _run_lock:
        if _run is None:
            try:
                import wandb
                _run = wandb.init(
                    project=WANDB_PROJECT,
                    name=f"live-app-{datetime.now():%Y%m%d-%H%M%S}",
                    group="live-app",
                    job_type="inference",
                    config={"model_sha": MODEL_SHA, "background_rows": BACKGROUND_ROWS,
                            "height_unit": HEIGHT_UNIT},
                )
                # what the model predicts for the Games' athletes: compare live queries to it
                _run.log({"reference/prediction": wandb.Histogram(REFERENCE)})
            except Exception as error:      # no key, no network...: the app keeps working
                print("[AI tab] W&B logging disabled:", error)
                _run = False
    return _run or None


_live_predictions = []


def log_event(data):
    run = _get_run()
    if run is None:
        return False
    try:
        with _run_lock:
            if "prediction" in data:
                _live_predictions.append(data["prediction"])
                fig = go.Figure()
                for name, values in [("All athletes", REFERENCE),
                                     ("Live queries", _live_predictions)]:
                    fig.add_histogram(
                        x=values, name=name, opacity=0.6,
                        histnorm="percent",
                        xbins=dict(start=0, end=1, size=0.05))
                fig.update_layout(
                    barmode="overlay",
                    xaxis_title="Predicted chance of a medal",
                    yaxis_title="Share of predictions (%)")
                data = {**data, "drift/reference_vs_live": fig}
            run.log(data)
        return True
    except Exception as error:
        print("[AI tab] could not log to W&B:", error)
        return False

# --------------------------------------------------------------------------
# The prediction
# --------------------------------------------------------------------------
def _label(col, x):
    if col == "age":
        return f"Age: {x['age']:.0f}"
    if col == "gender":
        return f"Gender: {x['gender']}"
    if col == "sport":
        return f"Sport: {x['sport']}"
    if col == "country_code":
        return f"Country: {COUNTRY_NAME.get(x['country_code'], x['country_code'])}"
    if pd.isna(x["height"]):
        return "Height: not given"
    return f"Height: {x['height']:g} {HEIGHT_UNIT}"


def _figure(x, phi):
    order = np.argsort(np.abs(phi))                      # largest bar ends up on top
    labels = [_label(FEATURES[i], x) for i in order]
    values = phi[order] * 100
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h",
        marker_color=["#2ca02c" if v > 0 else "#d62728" for v in values],
        text=[f"{v:+.1f}" for v in values], textposition="outside", cliponaxis=False))
    fig.update_layout(
        title="What moves this estimate up (green) or down (red)<br>"
              "<sup>compared with the average athlete</sup>",
        xaxis_title="Change in the chance of a medal (percentage points)",
        height=340, margin=dict(l=10, r=30, t=60, b=40))
    return fig


def _empty_fig():
    fig = go.Figure()
    fig.update_layout(height=340)
    return fig


def _parse_height(raw):
    """Returns (height or None, error message or None). Empty, 0 or 'nan' mean: unknown."""
    if raw is None:
        return None, None
    if isinstance(raw, (int, float)):
        value = float(raw)
    else:
        text = str(raw).strip().replace(",", ".")
        if not text:
            return None, None
        try:
            value = float(text)
        except ValueError:
            return None, "The height must be a number, or empty if unknown."
    if np.isnan(value) or value <= 0:
        return None, None
    if not (HEIGHT_RANGE[0] <= value <= HEIGHT_RANGE[1]):
        return None, (f"The height should be between {HEIGHT_RANGE[0]:g} and "
                      f"{HEIGHT_RANGE[1]:g} {HEIGHT_UNIT}, or empty if unknown.")
    return value, None


WHAT_IF = {"Age": "age", "Height": "height"}
MIN_KNOWN_HEIGHTS = 10         # below this, a height curve would have nothing to rely on
WHAT_IF_NOTE = ("Only this input changes, the others stay as you entered them. The curve covers the "
                "values seen in this sport and gender. **Sudden jumps are noise in the model**, "
                "not a real effect of one more year or centimetre.")


def what_if_curve(x, col):
    """The estimate for each value of `col`, everything else being equal.

    The values stay within what the data contains for this sport and gender (plus the
    user's own value). Returns None when too few heights are known to draw a curve.
    """
    peers = TABLE.loc[(TABLE["sport"] == x["sport"]) & (TABLE["gender"] == x["gender"]), col].dropna()
    if peers.empty or (col == "height" and len(peers) < MIN_KNOWN_HEIGHTS):
        return None
    step = 0.01 if col == "height" and HEIGHT_IN_METERS else 1.0
    values = np.arange(np.ceil(peers.min() / step), np.floor(peers.max() / step) + 1) * step
    if not pd.isna(x[col]):
        values = np.union1d(values, [x[col]])
    rows = pd.DataFrame([{**x, col: v} for v in values])[FEATURES]
    return pd.DataFrame({"value": values, "chance": MODEL.predict_proba(rows)[:, 1] * 100})


def what_if(choice, state):
    """Figure for the last prediction. Empty until there is one."""
    x = (state or {}).get("inputs")
    if not x:
        return _empty_fig()
    col = WHAT_IF[choice]
    curve = what_if_curve(x, col)
    who = f"{x['sport']}, {x['gender']}, {COUNTRY_NAME.get(x['country_code'], x['country_code'])}"
    if curve is None:
        fig = _empty_fig()
        fig.update_layout(title=f"No height curve: the data has almost no heights for<br>{x['sport']}, {x['gender']}")
        return fig

    unit = "years" if col == "age" else HEIGHT_UNIT
    fig = go.Figure(go.Scatter(
        x=curve["value"], y=curve["chance"], mode="lines", line=dict(width=2), showlegend=False,
        hovertemplate=f"{choice}: %{{x:g}} {unit}<br>Chance: %{{y:.1f}}%<extra></extra>"))
    if not pd.isna(x[col]):
        mine = curve.loc[curve["value"] == x[col], "chance"].iloc[0]
        fig.add_scatter(x=[x[col]], y=[mine], mode="markers", marker=dict(size=11, color="#E4570C"),
                        cliponaxis=False, showlegend=False, hoverinfo="skip")
        who += f"<br>Orange point: you entered {x[col]:g} ({mine:.1f}%)"
    fig.update_layout(
        title=f"What if the {choice.lower()} were different?<br><sup>{who}</sup>",
        xaxis_title=f"{choice} ({unit})", yaxis_title="Chance of a medal (%)",
        yaxis_range=[0, min(105, max(10, curve["chance"].max() * 1.1))],
        height=360, margin=dict(l=10, r=30, t=85, b=40))
    return fig


def predict(age, gender, sport, country_code, height):
    if MODEL is None:
        return ("⚠️ The model file `models/medal_model.joblib` was not found. "
                "Train and save the model, or pull the `models/` folder from GitHub."), _empty_fig(), {}, ""
    if not (gender and sport and country_code):
        return "Please choose a gender, a sport and a country.", _empty_fig(), {}, ""

    h, height_error = _parse_height(height)
    if height_error:
        return height_error, _empty_fig(), {}, ""

    x = {"age": float(age), "gender": gender, "sport": sport, "country_code": country_code,
         "height": np.nan if h is None else h}

    t0 = time.perf_counter()
    p = float(MODEL.predict_proba(pd.DataFrame([x])[FEATURES])[0, 1])
    t1 = time.perf_counter()
    phi, base = shapley(x)
    t2 = time.perf_counter()

    top = int(np.argmax(np.abs(phi)))
    relative = ("about the same as" if abs(p - base) < 0.03
                else "higher than" if p > base else "lower than")
    text = (
        f"## 🏅 {p * 100:.1f}% estimated chance of a medal\n"
        f"The average athlete in this data has **{base * 100:.1f}%**, so this profile is "
        f"**{relative}** average.\n\n"
        f"**Biggest influence:** {_label(FEATURES[top], x)} ({phi[top] * 100:+.1f} points)."
    )

    query_id = uuid.uuid4().hex[:8]
    state = {"query_id": query_id, "prediction": p, "feedback_given": False, "inputs": x}
    record = {
        "query_id": query_id, "prediction": p,
        "latency_ms": (t1 - t0) * 1000, "explain_ms": (t2 - t1) * 1000,
        "age": x["age"], "gender": gender, "sport": sport, "country": country_code,
        "height_given": int(h is not None),
    }
    if h is not None:
        record["height"] = h
    log_event(record)
    return text, _figure(x, phi), state, ""


def _feedback(value, state):
    if not state:
        return "Make a prediction first.", state
    if state.get("feedback_given"):
        return "Your feedback was already recorded for this prediction. Thank you!", state
    logged = log_event({"feedback": value, "feedback_query_id": state["query_id"],
                        "feedback_prediction": state["prediction"]})
    state = {**state, "feedback_given": True}
    note = "" if logged else " (monitoring is switched off in this session, so it was not stored)"
    return "Thank you for your feedback!" + note, state


def thumbs_up(state):
    return _feedback(1, state)


def thumbs_down(state):
    return _feedback(0, state)


# --------------------------------------------------------------------------
# The tab itself
# --------------------------------------------------------------------------
ABOUT = f"""
**What is this model?** A gradient boosting model trained on the 8,890 athletes of the
training part of the Paris 2024 data. On athletes it had never seen it reached a ROC-AUC of
**{MODEL_FACTS['roc_auc']}** and a Brier score of **{MODEL_FACTS['brier']}** (lower is better).

**How to read the estimate.** It describes how athletes with a similar profile fared at
**these** Games. It is not a forecast of future Games. The probabilities are approximate: on
test athletes they matched reality within a few points in most ranges, but were somewhat
too high around 50% and too low above 80%.

**Known limit.** Those scores come from a random split, where team-mates of a test athlete can
be in the training part. When every team (country + sport + gender) is kept on one side only,
the ROC-AUC falls to **{GROUPED_FACTS['roc_auc']}** and the Brier score rises to
**{GROUPED_FACTS['brier']:.3f}**, no better than always answering the average
({GROUPED_FACTS['baseline_brier']}). The model mostly recognises which teams won in Paris.

**Why does the country weigh so much?** In team sports every team member is a medallist,
so the model learns which country-and-sport pairs won medals in Paris.

**Reading the bars.** The inputs work together, so a bar can carry the credit of a
combination. For example "Gender: Male" may reflect men in that country's team in that sport,
not men in general. The bars describe the model, they do not prove a cause.

**Height** is optional: about half of the athletes have no height in the data.
"""


def build_ai_tab():
    """Call this inside `with gr.Tab("AI Prediction"):`."""
    if MODEL is None:
        gr.Markdown("⚠️ The model file `models/medal_model.joblib` was not found. "
                    "Train and save the model, or pull the `models/` folder from GitHub.")
        return

    default_sport = "Swimming" if "Swimming" in SPORTS else SPORTS[0]
    default_country = "FRA" if "FRA" in COUNTRY_NAME else COUNTRY_CHOICES[0][1]
    default_gender = "Male" if "Male" in GENDERS else GENDERS[0]

    gr.Markdown("Describe an athlete and get the model's estimate of their chance of winning "
                "a medal at Paris 2024, with an explanation. "
                "*The filters at the top of the page do not apply to this tab.*")
    state = gr.State({})
    with gr.Row():
        with gr.Column(scale=1):
            age = gr.Slider(12, 75, value=25, step=1, label="Age at the opening ceremony")
            gender = gr.Radio(GENDERS, value=default_gender, label="Gender")
            sport = gr.Dropdown(SPORTS, value=default_sport, label="Sport")
            country = gr.Dropdown(COUNTRY_CHOICES, value=default_country, label="Country")
            height = gr.Textbox(label=f"Height in {HEIGHT_UNIT} (optional)",
                                placeholder="e.g. " + ("1.80" if HEIGHT_IN_METERS else "180"),
                                info="Leave empty if unknown")
            go_button = gr.Button("Predict", variant="primary")
        with gr.Column(scale=2):
            result = gr.Markdown("Press **Predict**.")
            chart = gr.Plot()
            what_if_input = gr.Radio(list(WHAT_IF), value="Age", label="What if I change...")
            what_if_chart = gr.Plot()
            gr.Markdown(WHAT_IF_NOTE)
    with gr.Row():
        up = gr.Button("👍 Useful")
        down = gr.Button("👎 Not useful")
        feedback_status = gr.Markdown("")
    with gr.Accordion("About this prediction", open=False):
        gr.Markdown(ABOUT)

    go_button.click(predict, [age, gender, sport, country, height],
                    [result, chart, state, feedback_status]
                    ).then(what_if, [what_if_input, state], what_if_chart)
    what_if_input.change(what_if, [what_if_input, state], what_if_chart)
    up.click(thumbs_up, state, [feedback_status, state])
    down.click(thumbs_down, state, [feedback_status, state])
