"""Step 2: turn raw listings into one clean row per flat.

Every rule here is fixed in advance and looks at a single listing or at its location. Nothing is
learned from prices, so the cleaning may run before the split into training and test data.
Imputation, scaling and encoding are learned, therefore they live in the model pipeline.
"""

import numpy as np
import pandas as pd

from enc_su.config import BRNO_CENTER
from enc_su.data import RawData
from enc_su.plots import show

# Rent outside this range is not a rent of a whole flat: typing errors, sale prices, price per bed.
PRICE_M2_LIMITS = (100, 1000)

# Two listings are the same flat if they differ at most by this much.
SAME_AREA_M2 = 1.0
SAME_PRICE_SHARE = 0.03

# Portal with more attributes wins when the same flat is advertised on several portals.
PORTAL_PRIORITY = {"sreality": 0, "bezrealitky": 1, "idnes": 2}

NOTHING_NEARBY_M = 100_000  # Sreality uses this distance when there is nothing around

# Tallest residential building in Brno has about 30 floors, higher number is a typing error (e.g. 2315).
MAX_FLOOR = 40

BEZREALITKY_CONDITION = {
    "VERY_GOOD": "Velmi dobrý",
    "NEW": "Novostavba",
    "GOOD": "Dobrý",
    "AFTER_RECONSTRUCTION": "Po rekonstrukci",
    "AFTER_PARTIAL_RECONSTRUCTION": "Po rekonstrukci",
}

# Portals and the rent map write some quarters of Brno differently (portal name: rent map name).
QUARTER_NAMES = {"Brno-město": "Město Brno", "Útěchov": "Útěchov u Brna", "Brno-střed": None, "Brno-sever": None, "Brno-jih": None}


def clean(raw: RawData) -> pd.DataFrame:
    """Return one row per real flat, with unified attributes and filled location.

    Prints how many listings are left after every step.
    """
    flats = unify_attributes(add_location(raw.listings))
    counts = {"Inzeráty na prenájom bytov": len(flats)}
    flats = drop_invalid(flats)
    counts["Bez izieb, zlých jednotiek a nemožných cien"] = len(flats)
    flats = drop_same_flats(flats)
    counts["Bez duplicít medzi portálmi"] = len(flats)

    flats = fill_location(flats)
    flats[["rooms", "kitchenette"]] = split_disposition(flats.disposition)
    flats = add_reference_rent(flats, raw.rent_map)
    flats["center_km"] = distance_km(flats.lat, flats.lon, *BRNO_CENTER)
    flats["in_brno"] = (flats.city == "Brno").astype(int)
    flats["price_m2"] = flats.price / flats.area_m2

    show(pd.DataFrame({"Počet": counts}), "Čistenie: koľko riadkov ostalo po každom kroku")
    return flats.reset_index(drop=True)


def parse_locality(text: str) -> tuple[str | None, str | None, str | None]:
    """Split a locality such as 'Pekařská, Brno - Staré Brno' into street, town and quarter."""
    parts = [part.strip() for part in text.split(",")]
    parts = [part for part in parts if part and not part.startswith("okres ") and not part.endswith(" kraj")]
    if not parts:
        return None, None, None
    city, _, quarter = parts[-1].partition(" - ")
    street = parts[0] if len(parts) > 1 else None
    return street, city.strip(), quarter.strip() or None


def add_location(listings: pd.DataFrame) -> pd.DataFrame:
    """Add columns street, city and quarter parsed from the locality text."""
    parsed = [parse_locality(text) for text in listings.locality.fillna("")]
    location = pd.DataFrame(parsed, columns=["street", "city", "quarter"], index=listings.index, dtype=object)

    # Few listings give a quarter of Brno in place of the town.
    is_quarter = location.city == "Staré Brno"
    location.loc[is_quarter, ["city", "quarter"]] = ["Brno", "Staré Brno"]
    location["quarter"] = [QUARTER_NAMES.get(name, name) for name in location.quarter]
    location["quarter"] = location.quarter.str.removeprefix("Brno-")
    return listings.assign(**{column: location[column] for column in location})


def placeholders_to_nan(values: pd.Series) -> pd.Series:
    """Replace texts that only mean 'not filled in' by NaN, e.g. '- nezadáno' or 'UNDEFINED'."""
    text = values.astype("string")
    hidden = text.str.startswith("- ") | text.isin(["", "UNDEFINED", "Nedefinováno"])
    return values.astype(object).where(~hidden.fillna(True).astype(bool), np.nan)


def unify_attributes(flats: pd.DataFrame) -> pd.DataFrame:
    """Give attributes of all portals the same names of categories and mark hidden missing values."""
    flats = flats.copy()
    for column in ["condition", "building_type", "furnished", "elevator", "energy_class", "energy_certificate"]:
        flats[column] = placeholders_to_nan(flats[column])
    flats["condition"] = flats.condition.replace(BEZREALITKY_CONDITION)

    # Class G is filled in by law when the owner has no certificate. G without a certificate
    # therefore means 'unknown', not 'extremely wasteful building'.
    flats["energy_class"] = flats.energy_class.str[0]
    unknown = (flats.source == "sreality") & (flats.energy_class == "G") & flats.energy_certificate.isna()
    flats.loc[unknown, "energy_class"] = np.nan

    for column in ["transport_m", "shop_m"]:
        flats[column] = pd.to_numeric(flats[column]).where(lambda distance: distance < NOTHING_NEARBY_M)
    for column in ["floor", "balcony", "terrace", "cellar", "parking"]:
        flats[column] = flats[column].astype(float)
    flats["floor"] = flats.floor.where(flats.floor <= MAX_FLOOR)
    return flats


def drop_invalid(flats: pd.DataFrame) -> pd.DataFrame:
    """Drop single rooms, prices in other units or currencies and impossible prices."""
    is_room = flats.title.str.contains(r"\bpokoje\b", case=False, regex=True)
    monthly = flats.price_unit.isna() | (flats.price_unit == "za měsíc")
    in_czk = flats.currency.isna() | (flats.currency == "CZK")
    possible = (flats.price / flats.area_m2).between(*PRICE_M2_LIMITS)
    return flats[~is_room & monthly & in_czk & possible]


def drop_same_flats(flats: pd.DataFrame) -> pd.DataFrame:
    """Keep every flat once, although it is advertised on several portals or repeatedly.

    Copy left in the data could end up in training and test at once and the model would look better
    than it is (data leakage).
    """
    ordered = flats.assign(priority=flats.source.map(PORTAL_PRIORITY))
    ordered = ordered.sort_values(["priority", "scraped_at"], ascending=[True, False])
    place = ordered.street.fillna(ordered.quarter).fillna("").str.lower()

    kept = []
    for _, group in ordered.groupby([ordered.city, place, ordered.disposition.fillna("")], sort=False):
        unique: list[tuple[float, float]] = []
        for index, area, price in zip(group.index, group.area_m2, group.price):
            is_copy = any(abs(area - other_area) <= SAME_AREA_M2 and abs(price - other_price) <= SAME_PRICE_SHARE * other_price
                          for other_area, other_price in unique)
            if not is_copy:
                unique.append((area, price))
                kept.append(index)
    return flats.loc[kept]


def fill_location(flats: pd.DataFrame) -> pd.DataFrame:
    """Fill missing GPS and add building_id, the group that must stay together in every split.

    iDNES publishes no GPS. Such flat takes the most common coordinates of its street, otherwise
    the middle of its quarter or town.
    """
    flats = flats.copy()
    known = flats.dropna(subset=["lat", "lon"])

    by_street = known.dropna(subset="street").groupby(["city", "street", "lat", "lon"]).agg(count=("price", "size"), quarter=("quarter", "first"))
    by_street = by_street.reset_index().sort_values("count", ascending=False).drop_duplicates(["city", "street"])
    match = flats[["city", "street"]].merge(by_street, on=["city", "street"], how="left").set_index(flats.index)
    for column in ["lat", "lon", "quarter"]:
        flats[column] = flats[column].fillna(match[column])

    # Rows located by their own GPS or by the street belong to one building; the rest shares the place name.
    place = flats[["city", "quarter", "street"]].fillna("").agg("|".join, axis=1)
    coordinates = flats.lat.map("{:.4f}".format) + "_" + flats.lon.map("{:.4f}".format)
    flats["building_id"] = coordinates.where(flats.lat.notna(), place)

    for keys in (["city", "quarter"], ["city"]):
        middle = known.groupby(keys)[["lat", "lon"]].median().reset_index()
        match = flats[keys].merge(middle, on=keys, how="left").set_index(flats.index)
        flats[["lat", "lon"]] = flats[["lat", "lon"]].fillna(match[["lat", "lon"]])
    return flats


def split_disposition(disposition: pd.Series) -> pd.DataFrame:
    """Split '2+kk' into the number of rooms and a flag of a kitchenette; unusual types give NaN."""
    text = disposition.astype("string").str.lower().replace("garsoniera", "1+kk")
    parts = text.str.extract(r"^(\d)\+(kk|1)$")
    return pd.DataFrame({
        "rooms": pd.to_numeric(parts[0]).astype(float),
        "kitchenette": parts[1].map({"kk": 1.0, "1": 0.0}).astype(float),
    }, index=disposition.index)


def add_reference_rent(flats: pd.DataFrame, rent_map: pd.DataFrame) -> pd.DataFrame:
    """Add reference rent per m² for the quarter and size of the flat; fall back to the whole town."""
    keys = pd.DataFrame({
        "city": flats.city,
        "quarter": flats.quarter,
        "size_class": flats.rooms.clip(1, 4),
    })
    rent_map = rent_map.astype({"size_class": float})
    rent = pd.Series(np.nan, index=flats.index)
    for columns in (["city", "quarter", "size_class"], ["city", "size_class"], ["city"]):
        reference = rent_map.dropna(subset=columns).groupby(columns).mf_rent_m2.median().reset_index()
        rent = rent.fillna(keys[columns].merge(reference, on=columns, how="left").set_index(flats.index).mf_rent_m2)
    return flats.assign(mf_rent_m2=rent)


def distance_km(lat: pd.Series, lon: pd.Series, center_lat: float, center_lon: float) -> pd.Series:
    """Return the straight-line distance to one point, precise enough within one region."""
    km_per_degree = 111.2
    north = (lat - center_lat) * km_per_degree
    east = (lon - center_lon) * km_per_degree * np.cos(np.radians(center_lat))
    return np.hypot(north, east)
