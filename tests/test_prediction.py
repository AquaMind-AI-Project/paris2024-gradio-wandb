"""AI tab: prediction, explanation and "what if" curve."""
import numpy as np
import pytest

from src import tab_ai

JUDO = (25, "Female", "Judo", "FRA", "")


def test_prediction_is_a_probability():
    text, _, state, _ = tab_ai.predict(*JUDO)
    assert "estimated chance of a medal" in text
    assert 0 <= state["prediction"] <= 1


def test_explanation_adds_up_to_the_prediction():
    state = tab_ai.predict(*JUDO)[2]
    phi, average = tab_ai.shapley(state["inputs"])
    assert average + phi.sum() == pytest.approx(state["prediction"])


@pytest.mark.parametrize("height", ["900", "abc"])
def test_wrong_height_is_refused(height):
    text, _, state, _ = tab_ai.predict(25, "Female", "Judo", "FRA", height)
    assert "height" in text.lower() and state == {}


def test_missing_choice_is_refused():
    assert tab_ai.predict(25, "Female", None, "FRA", "")[2] == {}


@pytest.mark.parametrize("choice, inputs", [
    ("Age", JUDO),
    ("Age", (75, "Female", "Judo", "FRA", "")),           # older than anyone in this sport
    ("Height", (25, "Male", "Basketball", "USA", "200.5")),
])
def test_what_if_curve_passes_through_the_prediction(choice, inputs):
    state = tab_ai.predict(*inputs)[2]
    col = tab_ai.WHAT_IF[choice]
    curve = tab_ai.what_if_curve(state["inputs"], col)
    mine = curve.loc[curve["value"] == state["inputs"][col], "chance"]
    assert len(curve) > 5 and mine.tolist() == pytest.approx([state["prediction"] * 100])
    assert len(tab_ai.what_if(choice, state).data) == 2     # the curve and the user's point


def test_what_if_height_not_given_draws_only_the_curve():
    state = tab_ai.predict(25, "Male", "Basketball", "USA", "")[2]
    assert np.isnan(state["inputs"]["height"])
    assert len(tab_ai.what_if("Height", state).data) == 1


def test_what_if_says_when_the_heights_are_unknown():
    fig = tab_ai.what_if("Height", tab_ai.predict(*JUDO)[2])
    assert len(fig.data) == 0 and "No height curve" in fig.layout.title.text


def test_what_if_before_any_prediction_is_empty():
    assert len(tab_ai.what_if("Age", {}).data) == 0
