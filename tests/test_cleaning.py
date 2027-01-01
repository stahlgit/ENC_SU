"""Checks of the cleaning rules on small hand-made examples."""

import numpy as np
import pandas as pd
import pytest

from enc_su import cleaning
from enc_su.data import load_data


def listing(**changes) -> dict:
    """Return one valid listing, with the given fields replaced."""
    base = {
        "source": "sreality", "listing_id": "1", "scraped_at": "2026-11-01", "title": "Pronájem bytu 2+kk 50 m²",
        "price": 18000.0, "area_m2": 50.0, "disposition": "2+kk", "locality": "Veveří, Brno - Veveří",
        "lat": 49.2, "lon": 16.6, "price_unit": "za měsíc", "currency": "CZK",
    }
    return base | changes


def frame(*rows: dict) -> pd.DataFrame:
    """Build listings with the parsed location, as the cleaning steps expect them."""
    return cleaning.add_location(pd.DataFrame(rows))


@pytest.mark.parametrize(("text", "expected"), [
    ("Veveří, Brno - Veveří", ("Veveří", "Brno", "Veveří")),
    ("Pekařská, Brno - Staré Brno, Jihomoravský kraj", ("Pekařská", "Brno", "Staré Brno")),
    ("nám. 1. května, Kuřim, okres Brno-venkov", ("nám. 1. května", "Kuřim", None)),
    ("Milešovice, okres Vyškov", (None, "Milešovice", None)),
    ("Dominikánské náměstí, Brno", ("Dominikánské náměstí", "Brno", None)),
    ("Kobližná, Brno - Brno-město", ("Kobližná", "Brno", "Brno-město")),
])
def test_locality_of_every_portal_is_parsed(text, expected):
    assert cleaning.parse_locality(text) == expected


def test_hidden_missing_values_become_nan():
    values = pd.Series(["- nezadáno", "- vyber třídu", "UNDEFINED", "Ano"])
    assert cleaning.placeholders_to_nan(values).isna().tolist() == [True, True, True, False]


def test_impossible_floor_becomes_nan():
    details = dict.fromkeys(["condition", "building_type", "furnished", "elevator", "energy_class", "energy_certificate",
                             "transport_m", "shop_m", "balcony", "terrace", "cellar", "parking"])
    flats = frame(*(listing(floor=floor, **details) for floor in [-1, 28, 2315, None]))
    np.testing.assert_equal(cleaning.unify_attributes(flats).floor.tolist(), [-1, 28, np.nan, np.nan])


def test_invalid_listings_are_dropped():
    flats = frame(
        listing(listing_id="ok"),
        listing(listing_id="room", title="Pronájem bytu pokoje 16 m²", disposition=None),
        listing(listing_id="sale", price=6_893_000.0),
        listing(listing_id="typo", price=29.0),
        listing(listing_id="per-day", price_unit="za den"),
        listing(listing_id="euro", currency="EUR"),
        listing(listing_id="no-price", price=np.nan),
    )
    assert cleaning.drop_invalid(flats).listing_id.tolist() == ["ok"]


def test_large_flat_with_many_rooms_is_not_mistaken_for_a_room():
    flats = frame(listing(title="Pronájem bytu 6 pokojů a více 400 m²", area_m2=400.0, price=90000.0, disposition=None))
    assert len(cleaning.drop_invalid(flats)) == 1


def test_same_flat_is_kept_once_from_the_richer_portal():
    flats = frame(
        listing(source="idnes", listing_id="copy", price=18200.0, area_m2=51.0),
        listing(source="sreality", listing_id="original"),
        listing(source="sreality", listing_id="other-flat", price=25000.0),
    )
    assert set(cleaning.drop_same_flats(flats).listing_id) == {"original", "other-flat"}


def test_missing_gps_is_filled_from_street_then_town():
    flats = frame(
        listing(listing_id="known", locality="Dlouhá, Kuřim", lat=49.3, lon=16.5),
        listing(listing_id="same-street", locality="Dlouhá, Kuřim, okres Brno-venkov", lat=np.nan, lon=np.nan),
        listing(listing_id="same-town", locality="Jiná, Kuřim", lat=np.nan, lon=np.nan),
        listing(listing_id="unknown-town", locality="Nikde", lat=np.nan, lon=np.nan),
    )
    filled = cleaning.fill_location(flats).set_index("listing_id")
    assert filled.loc["same-street", ["lat", "lon"]].tolist() == [49.3, 16.5]
    assert filled.loc["same-town", ["lat", "lon"]].tolist() == [49.3, 16.5]
    assert np.isnan(filled.loc["unknown-town", "lat"])
    assert filled.loc["same-street", "building_id"] == filled.loc["known", "building_id"]
    assert filled.loc["unknown-town", "building_id"] != filled.loc["known", "building_id"]


def test_reference_rent_uses_quarter_and_falls_back_to_town():
    rent_map = pd.DataFrame({
        "city": ["Brno", "Brno", "Kuřim"], "quarter": ["Veveří", "Lesná", None],
        "size_class": [2, 2, 2], "mf_rent_m2": [400.0, 300.0, 250.0],
    })
    flats = pd.DataFrame({"city": ["Brno", "Brno", "Kuřim", "Jinde"], "quarter": ["Veveří", None, None, None],
                          "rooms": [2.0, 2.0, 2.0, 2.0]})
    result = cleaning.add_reference_rent(flats, rent_map).mf_rent_m2
    assert result.iloc[:3].tolist() == [400.0, 350.0, 250.0]
    assert np.isnan(result.iloc[3])


@pytest.mark.parametrize(("text", "rooms", "kitchenette"), [
    ("2+kk", 2, 1), ("3+1", 3, 0), ("6+kk", 6, 1), ("GARSONIERA", 1, 1), ("atypický", np.nan, np.nan), (None, np.nan, np.nan),
])
def test_disposition_is_split_into_numbers(text, rooms, kitchenette):
    result = cleaning.split_disposition(pd.Series([text], dtype=object)).iloc[0]
    np.testing.assert_equal(result.tolist(), [rooms, kitchenette])


def test_missing_database_says_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="pull.py"):
        load_data(db_path=tmp_path / "nothing.sqlite")
