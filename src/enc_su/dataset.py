"""Step 3: split flats into training and test data and define how features enter the models."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures, StandardScaler

from enc_su.config import N_FOLDS, SEED, TEST_SIZE
from enc_su.plots import show

# Skewed quantities: logarithm brings them closer to the normal distribution (lecture 3).
SKEWED = ["area_m2", "mf_rent_m2", "center_km", "transport_m", "shop_m"]
NUMERIC = ["rooms", "floor", "lat", "lon"]
BINARY = ["kitchenette", "in_brno", "balcony", "terrace", "cellar", "parking"]
CATEGORICAL = ["condition", "building_type", "furnished", "elevator", "energy_class"]
FEATURES = SKEWED + NUMERIC + BINARY + CATEGORICAL
TARGET = "price"

MISSING_CATEGORY = "neuvedené"


@dataclass(frozen=True)
class DataSplit:
    """Training and test flats; every building is only in one of them.

    Attributes:
        train: Flats for exploration, training, cross-validation and tuning.
        test: Flats set aside for the final evaluation.
        places: Typical location and reference rent of towns and quarters in the training data.
    """

    train: pd.DataFrame
    test: pd.DataFrame
    places: pd.DataFrame

    @property
    def X_train(self) -> pd.DataFrame:
        return self.train[FEATURES]

    @property
    def y_train(self) -> pd.Series:
        return self.train[TARGET]

    @property
    def groups(self) -> pd.Series:
        return self.train["building_id"]

    @property
    def X_test(self) -> pd.DataFrame:
        return self.test[FEATURES]

    @property
    def y_test(self) -> pd.Series:
        return self.test[TARGET]

    def folds(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return the same cross-validation folds for every model, so their errors are comparable."""
        splitter = GroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
        return list(splitter.split(self.train, groups=self.groups))

    def __repr__(self) -> str:
        return f"DataSplit(tréning {len(self.train)}, test {len(self.test)}, {len(FEATURES)} príznakov)"


def split_data(flats: pd.DataFrame) -> DataSplit:
    """Set aside about 20 % of buildings as the test set, which is used only at the very end."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_rows, test_rows = next(splitter.split(flats, groups=flats.building_id))
    train = flats.iloc[train_rows].reset_index(drop=True)
    test = flats.iloc[test_rows].reset_index(drop=True)

    summary = pd.DataFrame({
        name: {"Byty": len(part), "Budovy": part.building_id.nunique(), "Medián nájmu (Kč)": part.price.median(),
               "Podiel Brna (%)": 100 * part.in_brno.mean()}
        for name, part in {"Tréning": train, "Test": test}.items()
    })
    show(summary, "Rozdelenie dát: celá budova je vždy len v jednej časti")
    return DataSplit(train, test, _typical_places(train))


def build_preprocessor(degree: int = 1) -> ColumnTransformer:
    """Return the preprocessing learned inside every model: impute, transform, scale and encode.

    It is part of the model pipeline, so medians, means and categories come only from the
    training folds and nothing leaks from validation or test data.

    Args:
        degree: Degree of polynomial terms of the skewed quantities (area, distances, reference rent).
    """
    skewed = make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
        StandardScaler(),
        PolynomialFeatures(degree, include_bias=False),
    )
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    binary = SimpleImputer(strategy="most_frequent")
    # Missing category is information on its own: agents tend to leave out what does not help the price.
    categorical = make_pipeline(
        FunctionTransformer(_name_missing, feature_names_out="one-to-one"),
        OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False),
    )
    return ColumnTransformer([
        ("skewed", skewed, SKEWED),
        ("numeric", numeric, NUMERIC),
        ("binary", binary, BINARY),
        ("categorical", categorical, CATEGORICAL),
    ], verbose_feature_names_out=False)


def _name_missing(categories: pd.DataFrame) -> pd.DataFrame:
    """Turn missing categories into a category of their own."""
    return categories.astype(object).where(categories.notna(), MISSING_CATEGORY)


def _typical_places(train: pd.DataFrame) -> pd.DataFrame:
    """Return location features of every town and quarter, needed to predict rent of a new flat.

    Reference rent differs by size of the flat, so it has one column per size class (rent_1 to rent_4).
    """
    columns = ["lat", "lon", "center_km", "in_brno", "transport_m", "shop_m"]
    train = train.assign(size_class=train.rooms.clip(1, 4))
    places = []
    for keys in (["city"], ["city", "quarter"]):
        rows = train.dropna(subset=keys)
        location = rows.groupby(keys)[columns].median()
        overall = rows.groupby(keys).mf_rent_m2.median()
        by_size = rows.pivot_table(index=keys, columns="size_class", values="mf_rent_m2", aggfunc="median")
        for size_class in (1, 2, 3, 4):
            known = by_size[size_class].reindex(location.index) if size_class in by_size else overall
            location[f"rent_{size_class}"] = known.fillna(overall)
        places.append(location.reset_index())
    return pd.concat(places, ignore_index=True)
