import numpy as np

import app as main_app
from src.country_model import (
    FEATURES,
    build_country_dataset,
    explain_country_prediction,
    load_country_model,
    predict_country_medals,
)
from src.data_loader import IOC_TO_ISO3, load_medals
from src.tab_ai import MODEL as ATHLETE_MODEL
from src.tab_ai import _parse_height, predict as predict_athlete, shapley
from src.tab_country_ai import (
    country_feedback,
    load_preset,
    make_over_under_scatter,
    make_residuals_bar,
    predict_country,
)


def test_medals_and_kpis():
    medals = load_medals()
    assert len(medals) == 1044
    assert main_app.count_events(medals) == 329
    assert len(main_app.COUNTRIES) == 206
    assert IOC_TO_ISO3["BRN"] == "BHR"
    assert IOC_TO_ISO3["KOS"] == "XKX"


def test_global_filters_and_sorted_grouped_bars():
    n_ath, n_med, n_cty, n_sp, n_ev, donut, bar = main_app.update_overview([], [], [])
    assert n_med == 1044
    assert n_ev == 329
    assert n_ath == 11113
    assert n_cty > 0
    assert n_sp > 0
    assert len(donut.data) >= 1
    assert len(bar.data) >= 1

    world, sun, grouped = main_app.update_global([], [], [])
    assert len(world.data) >= 1
    assert len(sun.data) >= 1
    expected_top = list(
        main_app.filter_medals([], [], [])
        .groupby("country")
        .size()
        .nlargest(10)
        .index
    )
    assert list(grouped.layout.xaxis.categoryarray) == expected_top

    alg = main_app.update_overview(["Algeria"], [], [])
    assert alg[1] == 3
    assert alg[2] == 1

    empty = main_app.update_overview(["Algeria"], ["Surfing"], [])
    assert empty[1] == 0
    assert empty[2] == 0


def test_athlete_model_and_shapley_additivity():
    assert ATHLETE_MODEL is not None
    h, err = _parse_height("5.0")
    assert h is None
    assert err is not None

    x = {
        "age": 25.0,
        "gender": "Female",
        "sport": "Judo",
        "country_code": "FRA",
        "height": np.nan,
    }
    import pandas as pd

    p = float(ATHLETE_MODEL.predict_proba(pd.DataFrame([x]))[0, 1])
    phi, base = shapley(x)
    assert abs(float(phi.sum()) - (p - base)) < 1e-6

    text, fig, state, _ = predict_athlete(25, "Female", "Judo", "FRA", "")
    assert "estimated chance" in text
    assert len(fig.data) == 1
    assert "query_id" in state


def test_country_dataset_integrity():
    df = build_country_dataset()
    assert len(df) == 206
    assert int(df.isna().sum().sum()) == 0
    assert int(df["total_medals"].sum()) == 1044
    for col in FEATURES:
        assert col in df.columns


def test_country_model_monotonicity_and_attribution():
    model = load_country_model()
    assert model is not None
    df = build_country_dataset()
    sample = df[df["country_code"] == "ALG"].iloc[0].to_dict()

    pred_base, _ = predict_country_medals(model, sample)
    assert pred_base >= 0.0

    larger = dict(sample)
    larger["num_athletes"] = sample["num_athletes"] + 50
    pred_larger, _ = predict_country_medals(model, larger)
    assert pred_larger >= pred_base

    contrib, base, raw_pred = explain_country_prediction(model, sample)
    assert abs(float(contrib.sum()) - (raw_pred - base)) < 1e-6


def test_country_tab_callbacks():
    vals = load_preset("ALG")
    assert len(vals) == len(FEATURES)

    summary, fig, state, fb, mon = predict_country(*vals, country_code="ALG")
    assert "Expected medals" in summary
    assert "Algeria" in summary
    assert len(fig.data) == 1
    assert "query_id" in state
    assert fb == ""
    assert "Session monitoring" in mon

    fb_msg, new_state = country_feedback(1, state)
    assert "Thank you" in fb_msg
    assert new_state["feedback_given"] is True

    scatter = make_over_under_scatter("All")
    assert len(scatter.data) >= 1

    bars = make_residuals_bar("All")
    assert len(bars.data) == 1
