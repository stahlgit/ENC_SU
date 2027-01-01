"""Paths and constants shared by all steps of the project."""

import os
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "bids-data"
DB_PATH = DATA_DIR / "collector.sqlite"

# Listings were collected from 31 October 2026. Newer edition of the map (November) could already
# contain the very rents we want to predict, so the last edition before the collection is used.
RENT_MAP_PATH = DATA_DIR / "files" / "mf_cenova_mapa_najemneho" / "2026-08-15_Cenova-mapa.xlsx"

REGION = "Jihomoravský kraj"
BRNO_CENTER = (49.1951, 16.6068)  # latitude, longitude of náměstí Svobody

SEED = 42
N_FOLDS = 5
TEST_SIZE = 0.2
N_JOBS = min(8, max(1, (os.cpu_count() or 2) // 2))  # leaves half of the computer free
