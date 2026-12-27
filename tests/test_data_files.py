"""Files built by the team, next to the original dataset."""
from src.tab_arena import COORDS, SCHEDULES
from src.tab_athletes import ATHLETES, PHOTOS, make_card


def test_every_venue_has_coordinates():
    assert set(SCHEDULES["venue_clean"]) <= set(COORDS["venue"])


def test_every_photo_belongs_to_an_athlete_and_has_a_licence():
    assert len(PHOTOS) > 5000
    assert set(PHOTOS) <= set(ATHLETES["code"])
    assert all(photo["license"] for photo in PHOTOS.values())


def test_card_with_and_without_photo():
    without = next(code for code in ATHLETES["code"] if code not in PHOTOS)
    assert "<img" in make_card(next(iter(PHOTOS)))
    assert "<img" not in make_card(without)
