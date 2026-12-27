"""Key figures and global filters."""
import app
from src.tab_arena import SCHEDULES, filter_sessions

ALL_MEDALS = app.MEDAL_TYPES


def test_key_figures_without_filters():
    athletes, medals, countries, sports, events = app.update_overview([], [], ALL_MEDALS)[:5]
    assert (athletes, medals, countries, sports) == (11113, 1044, 92, 45)
    assert events == 329      # 288 if "Men's Team" is counted once for all sports


def test_country_filter_lists_every_delegation():
    assert len(app.COUNTRIES) == 206


def test_filters_combine():
    df = app.filter_medals(["Algeria"], [], ["Gold Medal"])
    assert set(df["country"]) == {"Algeria"} and set(df["medal_type"]) == {"Gold Medal"}
    assert len(df) == 2


def test_selection_without_medals_does_not_fail():
    athletes, medals = app.update_overview(["Afghanistan"], [], ALL_MEDALS)[:2]
    assert medals == 0 and athletes >= 0
    assert len(app.update_global(["Afghanistan"], [], ALL_MEDALS)) == 3


def test_arena_without_filters_shows_every_session():
    assert len(filter_sessions([], [], ALL_MEDALS)) == len(SCHEDULES)


def test_arena_follows_the_country_and_the_medal_type():
    algeria = filter_sessions(["Algeria"], [], ALL_MEDALS)
    gold = filter_sessions(["Algeria"], [], ["Gold Medal"])
    assert 0 < len(gold) < len(algeria) < len(SCHEDULES)
    assert set(gold["discipline"]) == {"Boxing", "Artistic Gymnastics"}


def test_every_country_has_sessions():
    assert [c for c in app.COUNTRIES if filter_sessions([c], [], ALL_MEDALS).empty] == []


def test_typing_a_name_cannot_send_an_athlete_who_left_the_list():
    """The results list must not trigger its own event while a search is updating it."""
    config = app.demo.get_config_file()
    picker = next(c["id"] for c in config["components"]
                  if str(c["props"].get("label", "")).startswith("Results (max"))
    events = [event for d in config["dependencies"] for target, event in d["targets"] if target == picker]
    assert events == ["input"]
