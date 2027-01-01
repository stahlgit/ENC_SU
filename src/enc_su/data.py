"""Step 1: load raw listings and the reference rent map, without changing any value."""

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import openpyxl
import pandas as pd

from enc_su.config import DB_PATH, REGION, RENT_MAP_PATH

RENT_LISTINGS = "offer_type = 'pronajem' AND estate_type = 'byt'"

# Rent map has one block of columns per size class (1 to 4+ rooms); these are the block starts.
RENT_MAP_BLOCKS = (4, 14, 24, 34)


@dataclass(frozen=True)
class RawData:
    """Raw inputs of the project.

    Attributes:
        listings: One row per listing (its last known state) from all three portals.
        rent_map: Reference rent per m² by town, quarter and size class (Ministry of Finance).
    """

    listings: pd.DataFrame
    rent_map: pd.DataFrame

    def __repr__(self) -> str:
        portals = self.listings.source.value_counts().to_dict()
        return f"RawData({len(self.listings)} inzerátov {portals}, cenová mapa {len(self.rent_map)} riadkov)"


def load_data(db_path: Path = DB_PATH, rent_map_path: Path = RENT_MAP_PATH) -> RawData:
    """Load rental listings and the reference rent map from local files.

    Args:
        db_path: SQLite database with nightly snapshots of the portals.
        rent_map_path: Excel file with the rent map of the Ministry of Finance.

    Raises:
        FileNotFoundError: If either file has not been downloaded yet.
    """
    for path in (db_path, rent_map_path):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Chýba súbor {path}. Stiahni dáta: python src/utils/pull.py --data src/data/bids-data")

    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        listings = _load_listings(con)
        details = pd.concat([_load_sreality_details(con), _load_bezrealitky_details(con)], ignore_index=True)
    finally:
        con.close()
    return RawData(listings.merge(details, on=["source", "listing_id"], how="left"), _load_rent_map(rent_map_path))


def _load_listings(con: sqlite3.Connection) -> pd.DataFrame:
    """Return the newest snapshot of every rental flat; the table has one row per listing and night."""
    snapshots = pd.read_sql(f"SELECT * FROM listing_snapshot WHERE {RENT_LISTINGS}", con)
    newest = snapshots.sort_values("scraped_at").groupby(["source", "listing_id"]).tail(1)
    columns = ["source", "listing_id", "scraped_at", "title", "price", "area_m2", "disposition", "locality", "lat", "lon"]
    return newest[columns].reset_index(drop=True)


def _load_payloads(con: sqlite3.Connection, table: str, time_column: str, source: str) -> dict[str, dict]:
    """Return the newest JSON payload of every rental flat of one portal, keyed by listing id."""
    query = f"""
        SELECT listing_id, payload FROM {table}
        WHERE source = ? AND listing_id IN (SELECT listing_id FROM listing_snapshot WHERE source = ? AND {RENT_LISTINGS})
        ORDER BY {time_column}
    """
    # Rows are ordered by time, so newer payload overwrites the older one.
    return {listing_id: json.loads(payload) for listing_id, payload in con.execute(query, (source, source))}


def _name(value):
    """Return the label of a Sreality code list value, which is stored as {'name': ..., 'value': ...}."""
    return value.get("name") if isinstance(value, dict) else value


def _load_sreality_details(con: sqlite3.Connection) -> pd.DataFrame:
    """Return equipment of the flats from the detail page and distances from the search results."""
    distances = _load_payloads(con, "listing_payload", "first_seen", "sreality")
    rows = []
    for listing_id, detail in _load_payloads(con, "listing_detail", "fetched_at", "sreality").items():
        nearby = distances.get(listing_id, {})
        rows.append({
            "source": "sreality",
            "listing_id": listing_id,
            "price_unit": _name(detail.get("price_unit_cb")),
            "floor": detail.get("floor_number"),
            "balcony": bool(detail.get("balcony") or detail.get("loggia")),
            "terrace": bool(detail.get("terrace")),
            "cellar": bool(detail.get("cellar")),
            "parking": bool(detail.get("garage") or detail.get("parking_lots")),
            "condition": _name(detail.get("building_condition")),
            "building_type": _name(detail.get("building_type")),
            "furnished": _name(detail.get("furnished")),
            "elevator": _name(detail.get("elevator")),
            "energy_class": _name(detail.get("energy_efficiency_rating_cb")),
            "energy_certificate": _name(detail.get("energy_performance_certificate")),
            "transport_m": nearby.get("poi_bus_public_transport_distance"),
            "shop_m": nearby.get("poi_small_shop_distance"),
        })
    return pd.DataFrame(rows)


def _load_bezrealitky_details(con: sqlite3.Connection) -> pd.DataFrame:
    """Return the few attributes that Bezrealitky publish in the search results."""
    payloads = _load_payloads(con, "listing_payload", "first_seen", "bezrealitky")
    return pd.DataFrame([{
        "source": "bezrealitky",
        "listing_id": listing_id,
        "currency": item.get("currency"),
        "floor": item.get("etage"),
        "condition": item.get("condition"),
        "energy_class": item.get("penb"),
    } for listing_id, item in payloads.items()])


def _load_rent_map(path: Path) -> pd.DataFrame:
    """Return the reference rent of the region in long format: town, quarter, size class, Kč/m²."""
    sheet = openpyxl.load_workbook(path, read_only=True).worksheets[1]
    rows = []
    for row in sheet.iter_rows(min_row=2, values_only=True):
        if row[0] != REGION:
            continue
        for size_class, start in enumerate(RENT_MAP_BLOCKS, start=1):
            rows.append({"city": row[2], "quarter": row[1], "size_class": size_class, "mf_rent_m2": row[start + 1]})
    rent_map = pd.DataFrame(rows)
    rent_map["mf_rent_m2"] = pd.to_numeric(rent_map.mf_rent_m2, errors="coerce")
    return rent_map.dropna(subset="mf_rent_m2").reset_index(drop=True)
