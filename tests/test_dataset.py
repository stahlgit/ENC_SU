"""Checks that no information leaks between training and test data."""

import numpy as np

from enc_su.dataset import FEATURES, build_preprocessor


def test_building_is_never_on_both_sides_of_the_split(data, flats):
    assert set(data.train.building_id).isdisjoint(data.test.building_id)
    assert len(data.train) + len(data.test) == len(flats)


def test_building_is_never_on_both_sides_of_a_fold(data):
    folds = data.folds()
    assert len(folds) == 5
    for train, valid in folds:
        assert set(data.groups.iloc[train]).isdisjoint(data.groups.iloc[valid])


def test_nothing_derived_from_the_target_is_a_feature(data):
    assert {"price", "price_m2", "title", "source", "building_id"}.isdisjoint(FEATURES)
    assert list(data.X_train.columns) == FEATURES


def test_preprocessor_handles_missing_and_unseen_values(data):
    preprocessor = build_preprocessor().fit(data.X_train)
    row = data.X_test.head(1).assign(condition="Zámok", floor=np.nan, area_m2=np.nan, elevator=None)
    transformed = preprocessor.transform(row)
    assert transformed.shape == (1, len(preprocessor.get_feature_names_out()))
    assert not np.isnan(transformed).any()
