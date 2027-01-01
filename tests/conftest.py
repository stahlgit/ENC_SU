"""Small synthetic data set with a known pricing rule, so the tests need no database."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from enc_su.dataset import split_data


@pytest.fixture(scope="session")
def flats() -> pd.DataFrame:
    """Return 240 flats in 80 buildings; rent grows with area and falls with distance from Brno."""
    rng = np.random.default_rng(0)
    n = 240
    building = np.repeat(np.arange(n // 3), 3)
    in_brno = (building % 3 > 0).astype(int)
    area = rng.uniform(20, 110, n)
    center_km = np.where(in_brno, 2.0, 40.0) + building % 7 / 10
    price = 9000 + 220 * area + 4000 * in_brno + rng.normal(0, 800, n)
    return pd.DataFrame({
        "source": "sreality", "title": "Pronájem bytu", "price": price, "price_m2": price / area, "area_m2": area,
        "rooms": np.clip(area // 25 + 1, 1, 5), "kitchenette": rng.integers(0, 2, n).astype(float),
        "city": np.where(in_brno, "Brno", "Znojmo"), "quarter": np.where(in_brno, "Veveří", None), "street": None,
        "disposition": "2+kk",
        "lat": np.where(in_brno, 49.2, 48.86) + building / 1e4, "lon": np.where(in_brno, 16.6, 16.05) + building / 1e4,
        "center_km": center_km, "in_brno": in_brno, "mf_rent_m2": np.where(in_brno, 350.0, 230.0),
        "floor": rng.integers(0, 8, n).astype(float),
        **{column: rng.integers(0, 2, n).astype(float) for column in ["balcony", "terrace", "cellar", "parking"]},
        "transport_m": rng.uniform(50, 900, n), "shop_m": np.where(rng.random(n) < 0.2, np.nan, 300.0),
        "condition": rng.choice(["Novostavba", "Velmi dobrý", None], n), "building_type": rng.choice(["Cihlová", "Panelová"], n),
        "furnished": rng.choice(["Ano", "Ne", None], n), "elevator": rng.choice(["Ano", "Ne", None], n),
        "energy_class": rng.choice(["B", "G", None], n),
        "building_id": [f"building-{number}" for number in building],
    })


@pytest.fixture(scope="session")
def data(flats):
    """Return the synthetic flats split into training and test part."""
    return split_data(flats)
