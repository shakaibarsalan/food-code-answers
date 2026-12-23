"""The reader's own rules, on made-up lines."""

import pytest

pytest.importorskip("pdfplumber")

from foodcode import parse  # noqa: E402


@pytest.mark.parametrize(
    ("printed", "wanted"),
    [("FOOD", "food"), ("HACCP PLAN", "HACCP plan"), ("PH", "pH")],
)
def test_small_caps_become_ordinary_words(printed, wanted):
    assert parse._lower(printed) == wanted


@pytest.mark.parametrize(
    ("raw", "wanted"),
    [("5oC (41oF)", "5°C (41°F)"), ("( 3) Rinse", "(3) Rinse")],
)
def test_tidy(raw, wanted):
    assert parse._tidy(raw) == wanted
