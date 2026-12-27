import os
import threading
import time
import uuid
from datetime import datetime

import gradio as gr
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import ks_2samp

from src.country_model import (
    FEATURES,
    FEATURE_LABELS,
    build_country_dataset,
    explain_country_prediction,
    load_country_metrics,
    load_country_model,
    predict_country_medals,
)

LOG_TO_WANDB = os.getenv("LOG_TO_WANDB") == "1"
WANDB_PROJECT = os.getenv("WANDB_PROJECT", "paris2024-olympics")
WANDB_ENTITY = os.getenv("WANDB_ENTITY") or None

COUNTRY_DF = build_country_dataset()
COUNTRY_BY_CODE = COUNTRY_DF.set_index("country_code").to_dict("index")
COUNTRY_CHOICES = [
    (f"{row.country} ({row.country_code})", row.country_code)
    for row in COUNTRY_DF.itertuples(index=False)
]
CONTINENT_CHOICES = ["All"] + sorted(COUNTRY_DF["continent"].dropna().unique().tolist())

MODEL = load_country_model()
METRICS = load_country_metrics()

if MODEL is not None:
    REFERENCE_PREDS = np.maximum(0.0, MODEL.predict(COUNTRY_DF[FEATURES]))
    AVG_DELEGATION_MEDALS = float(COUNTRY_DF["total_medals"].mean())
else:
    REFERENCE_PREDS = np.array([], dtype=float)
    AVG_DELEGATION_MEDALS = 0.0

MAE_BAND = (
    float(METRICS["best_metrics"]["mae"])
    if METRICS and "best_metrics" in METRICS
    else 0.0
)

_run = None
_run_lock = threading.Lock()
_session_records = []
_session_preds = []
_session_latencies = []


def _get_run():
    global _run
    if not LOG_TO_WANDB:
        return None
    with _run_lock:
        if _run is None:
            try:
                import wandb

                kwargs = {
                    "project": WANDB_PROJECT,
                    "name": f"live-country-app-{datetime.now():%Y%m%d-%H%M%S}",
                    "group": "live-app-country",
                    "job_type": "inference",
                    "config": {
                        "features": FEATURES,
                        "selected_alpha": METRICS.get("selected_alpha") if METRICS else None,
                    },
                }
                if WANDB_ENTITY:
                    kwargs["entity"] = WANDB_ENTITY
                _run = wandb.init(**kwargs)
                _run.log({"country_reference/prediction": wandb.Histogram(REFERENCE_PREDS)})
            except Exception as error:
                print("[Country AI tab] W&B logging disabled:", error)
                _run = False
    return _run or None


def _log_event(payload, table_snapshot=None):
    run = _get_run()
    if run is None:
        return False
    try:
        with _run_lock:
            log_data = dict(payload)
            if table_snapshot is not None:
                import wandb

                log_data["country_live_queries"] = wandb.Table(
                    dataframe=pd.DataFrame(table_snapshot)
                )
            run.log(log_data)
        return True
    except Exception as error:
        print("[Country AI tab] could not log to W&B:", error)
        return False


def _compute_drift():
    if len(_session_preds) < 2 or len(REFERENCE_PREDS) == 0:
        return None, None
    res = ks_2samp(REFERENCE_PREDS, np.asarray(_session_preds, dtype=float))
    return float(res.statistic), float(res.pvalue)


def _session_summary_md():
    n = len(_session_preds)
    avg_lat = float(np.mean(_session_latencies)) if _session_latencies else 0.0
    ks_stat, ks_p = _compute_drift()
    if ks_stat is None:
        drift_text = "Need at least 2 predictions"
    else:
        drift_text = f"KS = {ks_stat:.3f} (p = {ks_p:.3f})"
    status = "ON" if LOG_TO_WANDB else "OFF (set LOG_TO_WANDB=1 to store)"
    return (
        f"**Session monitoring:** {n} predictions · Avg latency: {avg_lat:.2f} ms · "
        f"Drift vs reference: {drift_text} · W&B logging: {status}"
    )


def _empty_fig(title="No data available"):
    fig = go.Figure()
    fig.update_layout(title=title, height=340)
    return fig


def _bar_range(values):
    """Leave room on both sides for the value printed at the end of each bar."""
    low, high = min(0.0, float(np.min(values))), max(0.0, float(np.max(values)))
    pad = 0.15 * ((high - low) or 1.0)
    return [low - pad, high + pad]


def _contribution_figure(row_dict, contributions):
    order = np.argsort(np.abs(contributions))
    labels = [
        f"{FEATURE_LABELS[FEATURES[i]]}: {row_dict[FEATURES[i]]:.2f}"
        if FEATURES[i] in ("female_share", "mean_age", "std_age")
        else f"{FEATURE_LABELS[FEATURES[i]]}: {int(round(row_dict[FEATURES[i]]))}"
        for i in order
    ]
    vals = contributions[order]
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=["#2ca02c" if v >= 0 else "#d62728" for v in vals],
            text=[f"{v:+.2f}" for v in vals],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        title="Feature contribution to expected medals<br><sup>relative to the average delegation</sup>",
        xaxis_title="Impact on expected medal count",
        xaxis_range=_bar_range(vals),
        height=340,
        margin=dict(l=10, r=40, t=60, b=40),
    )
    return fig


def load_preset(country_code):
    row = COUNTRY_BY_CODE.get(country_code)
    if row is None:
        return 10, 5, 10, 1, 1, 0.5, 26.0, 4.5
    return (
        int(row["num_athletes"]),
        int(row["num_sports"]),
        int(row["num_events"]),
        int(row["num_teams"]),
        int(row["num_coaches"]),
        round(float(row["female_share"]), 2),
        round(float(row["mean_age"]), 1),
        round(float(row["std_age"]), 1),
    )


def predict_country(
    num_athletes,
    num_sports,
    num_events,
    num_teams,
    num_coaches,
    female_share,
    mean_age,
    std_age,
    country_code=None,
):
    if MODEL is None:
        return (
            "The model file `models/country_medal_model.joblib` was not found. "
            "Run `python -m src.train_country_model` to train it.",
            _empty_fig(),
            {},
            "",
            _session_summary_md(),
        )

    row = {
        "num_athletes": float(num_athletes),
        "num_sports": float(num_sports),
        "num_events": float(num_events),
        "num_teams": float(num_teams),
        "num_coaches": float(num_coaches),
        "female_share": float(female_share),
        "mean_age": float(mean_age),
        "std_age": float(std_age),
    }

    t0 = time.perf_counter()
    pred, _ = predict_country_medals(MODEL, row)
    t1 = time.perf_counter()
    contributions, base, _ = explain_country_prediction(MODEL, row)
    latency_ms = (t1 - t0) * 1000.0

    low = max(0.0, pred - MAE_BAND)
    high = pred + MAE_BAND
    cmp_text = (
        "about equal to"
        if abs(pred - AVG_DELEGATION_MEDALS) < 0.5
        else "above"
        if pred > AVG_DELEGATION_MEDALS
        else "below"
    )
    lines = [
        f"## Expected medals: **{pred:.1f}**",
        f"Typical CV error band (±MAE): **{low:.1f} to {high:.1f}** medals.",
        f"Average delegation at Paris 2024 won **{AVG_DELEGATION_MEDALS:.1f}** medals, so this profile is **{cmp_text}** average.",
    ]

    if country_code and country_code in COUNTRY_BY_CODE:
        ref = COUNTRY_BY_CODE[country_code]
        actual = int(ref["total_medals"])
        gap = actual - pred
        lines.append(
            f"**{ref['country']} actual Paris 2024 total:** {actual} medals "
            f"(gap: **{gap:+.1f}** vs current estimate)."
        )

    query_id = uuid.uuid4().hex[:8]
    _session_preds.append(pred)
    _session_latencies.append(latency_ms)
    ks_stat, ks_p = _compute_drift()

    record = {
        "query_id": query_id,
        "country_preset": country_code or "custom",
        "prediction": round(pred, 3),
        "latency_ms": round(latency_ms, 3),
        **row,
    }
    _session_records.append(record)
    log_payload = {
        "country_prediction": pred,
        "country_latency_ms": latency_ms,
        **{f"country_input/{k}": v for k, v in row.items()},
    }
    if ks_stat is not None:
        log_payload["country_drift/ks_stat"] = ks_stat
        log_payload["country_drift/ks_pvalue"] = ks_p
    _log_event(log_payload, table_snapshot=_session_records[-50:])

    state = {
        "query_id": query_id,
        "prediction": pred,
        "feedback_given": False,
        "base_intercept": base,
    }
    return (
        "\n\n".join(lines),
        _contribution_figure(row, contributions),
        state,
        "",
        _session_summary_md(),
    )


def country_feedback(value, state):
    if not state:
        return "Make a prediction first.", state
    if state.get("feedback_given"):
        return "Your feedback was already recorded for this prediction.", state
    logged = _log_event(
        {
            "country_feedback": int(value),
            "country_feedback_query_id": state["query_id"],
            "country_feedback_prediction": state["prediction"],
        }
    )
    updated = {**state, "feedback_given": True}
    note = "" if logged else " (W&B monitoring is switched off in this session)"
    return "Thank you for your feedback!" + note, updated


def _country_thumbs_up(state):
    return country_feedback(1, state)


def _country_thumbs_down(state):
    return country_feedback(0, state)


def _filtered_oof(continent):
    if not METRICS or "country_oof" not in METRICS:
        return pd.DataFrame()
    df = pd.DataFrame(METRICS["country_oof"])
    if continent and continent != "All":
        df = df[df["continent"] == continent]
    return df


def make_over_under_scatter(continent):
    df = _filtered_oof(continent)
    if df.empty:
        return _empty_fig("No delegations match this continent")
    max_val = float(max(df["total_medals"].max(), df["oof_pred"].max(), 1.0)) * 1.08
    fig = px.scatter(
        df,
        x="oof_pred",
        y="total_medals",
        color="continent",
        size="num_athletes",
        hover_name="country",
        hover_data={
            "num_athletes": True,
            "num_sports": True,
            "oof_pred": ":.1f",
            "total_medals": True,
            "residual": ":+.1f",
        },
        title="Actual vs expected medals (5-fold out-of-fold predictions)",
        labels={
            "oof_pred": "Expected medals (OOF)",
            "total_medals": "Actual medals",
        },
    )
    fig.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=max_val,
        y1=max_val,
        line=dict(color="gray", dash="dash"),
    )
    fig.update_layout(height=420, margin=dict(l=20, r=20, t=55, b=40))
    return fig


def make_residuals_bar(continent):
    df = _filtered_oof(continent)
    if df.empty:
        return _empty_fig("No delegations match this continent")
    over = df[df["residual"] > 0].nlargest(8, "residual")
    under = df[df["residual"] < 0].nsmallest(8, "residual")
    combined = pd.concat([under, over], ignore_index=True).sort_values("residual")
    if combined.empty:
        return _empty_fig("No residuals to display")
    fig = go.Figure(
        go.Bar(
            x=combined["residual"],
            y=combined["country"],
            orientation="h",
            marker_color=["#2ca02c" if v >= 0 else "#d62728" for v in combined["residual"]],
            text=[f"{v:+.1f}" for v in combined["residual"]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        title="Top overachievers (green) vs underachievers (red)",
        xaxis_title="Actual minus expected medals (OOF)",
        xaxis_range=_bar_range(combined["residual"]),
        height=420,
        margin=dict(l=10, r=40, t=55, b=40),
    )
    return fig


def _metrics_markdown():
    if not METRICS or "cv_results" not in METRICS:
        return "Metrics file `models/country_medal_metrics.json` not found."
    rows = [
        "| Model | MAE | RMSE | R2 | Spearman |",
        "| ----- | ---: | ---: | ---: | ---: |",
    ]
    for r in METRICS["cv_results"]:
        name = f"**{r['model']}**" if r["model"] == "Ridge (positive, tuned)" else r["model"]
        rows.append(
            f"| {name} | {r['mae']:.2f} | {r['rmse']:.2f} | {r['r2']:.3f} | {r['spearman']:.3f} |"
        )
    alpha = METRICS.get("selected_alpha")
    n_del = METRICS.get("n_delegations")
    table = "\n".join(rows)
    return (
        f"Delegation-level regression trained on all **{n_del}** delegations using only "
        f"pre-Games inputs (`athletes.csv`, `teams.csv`, `coaches.csv`, and `results/*.csv` entries). "
        f"No athlete outcome or teammate target is included, avoiding the team-leakage issue of "
        f"the individual athlete classifier.\n\n"
        f"Selected model: **Positive Ridge regression** (`alpha = {alpha}`), enforcing monotonic "
        f"non-negative weights across delegation scale and demographic features. The tree models "
        f"below have a lower error, but with Ridge every bar of the explanation is exact and easy "
        f"to read. Inputs whose weight is zero (sports entered and the two age inputs) do not "
        f"change the estimate.\n\n{table}"
    )


def build_country_ai_tab():
    if MODEL is None or METRICS is None:
        gr.Markdown(
            "The country medal model artifacts were not found. "
            "Run `python -m src.train_country_model` to generate them."
        )
        return

    default_code = "ALG" if "ALG" in COUNTRY_BY_CODE else COUNTRY_CHOICES[0][1]
    defaults = load_preset(default_code)
    init_text, init_fig, init_state, init_fb, init_mon = predict_country(
        *defaults, country_code=default_code
    )

    gr.Markdown(
        "Simulate a delegation's pre-Games profile to estimate its expected total medal count "
        "at Paris 2024. *The global filters at the top of the page do not apply to this tab.*"
    )

    state = gr.State(init_state)

    with gr.Row():
        with gr.Column(scale=1):
            preset = gr.Dropdown(
                COUNTRY_CHOICES,
                value=default_code,
                label="Load delegation preset",
            )
            num_athletes = gr.Slider(1, 700, value=defaults[0], step=1, label="Athletes")
            num_sports = gr.Slider(1, 45, value=defaults[1], step=1, label="Sports entered")
            num_events = gr.Slider(1, 329, value=defaults[2], step=1, label="Events entered")
            num_teams = gr.Slider(0, 200, value=defaults[3], step=1, label="Team entries")
            num_coaches = gr.Slider(0, 80, value=defaults[4], step=1, label="Registered coaches")
            female_share = gr.Slider(0.0, 1.0, value=defaults[5], step=0.01, label="Female share")
            mean_age = gr.Slider(15.0, 45.0, value=defaults[6], step=0.1, label="Mean age")
            std_age = gr.Slider(0.0, 15.0, value=defaults[7], step=0.1, label="Age std dev")
            predict_btn = gr.Button("Predict Medals", variant="primary")
        with gr.Column(scale=2):
            summary_md = gr.Markdown(init_text)
            contrib_plot = gr.Plot(init_fig)
            with gr.Row():
                up_btn = gr.Button("👍 Useful")
                down_btn = gr.Button("👎 Not useful")
                fb_md = gr.Markdown(init_fb)
            monitor_md = gr.Markdown(init_mon)

    gr.Markdown("### Overachievers vs Underachievers (5-fold Out-of-Fold)")
    continent_dd = gr.Dropdown(
        CONTINENT_CHOICES,
        value="All",
        label="Filter performance explorer by continent",
    )
    with gr.Row():
        scatter_plot = gr.Plot(make_over_under_scatter("All"))
        residuals_plot = gr.Plot(make_residuals_bar("All"))

    with gr.Accordion("About this model & CV results", open=False):
        gr.Markdown(_metrics_markdown())

    feature_inputs = [
        num_athletes,
        num_sports,
        num_events,
        num_teams,
        num_coaches,
        female_share,
        mean_age,
        std_age,
    ]
    preset.change(load_preset, preset, feature_inputs)
    predict_btn.click(
        predict_country,
        feature_inputs + [preset],
        [summary_md, contrib_plot, state, fb_md, monitor_md],
    )
    up_btn.click(_country_thumbs_up, state, [fb_md, state])
    down_btn.click(_country_thumbs_down, state, [fb_md, state])
    continent_dd.change(
        lambda c: (make_over_under_scatter(c), make_residuals_bar(c)),
        continent_dd,
        [scatter_plot, residuals_plot],
    )
