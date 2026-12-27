"""Country model: its inputs describe Paris 2024, and they matter."""
import pytest

from src.country_model import (
    FEATURES,
    build_country_dataset,
    load_country_metrics,
    load_country_model,
    predict_country_medals,
)

COUNTRIES = build_country_dataset().set_index("country_code")


def test_only_the_paris_teams_are_counted():
    assert COUNTRIES["num_teams"].sum() == 1342       # 1,698 with the older line-ups
    assert COUNTRIES.loc["USA", "num_teams"] == 77    # 171 with the older line-ups


@pytest.mark.parametrize("feature", ["num_athletes", "num_events", "num_teams"])
def test_a_larger_delegation_gets_a_higher_estimate(feature):
    model, row = load_country_model(), COUNTRIES.loc["FRA", FEATURES].to_dict()
    larger = {**row, feature: row[feature] + 20}
    assert predict_country_medals(model, larger)[0] > predict_country_medals(model, row)[0]


def test_saved_metrics_match_the_saved_model():
    assert load_country_metrics()["selected_alpha"] == load_country_model()["model"].alpha
