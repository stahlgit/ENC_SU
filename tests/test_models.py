"""Checks of segments, regression, prediction of a new flat and classification on synthetic data."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from enc_su import classification, regression, segments
from enc_su.explore import explore


@pytest.fixture(autouse=True)
def no_windows(monkeypatch):
    """Close charts at once, tests only check that they are drawn without errors."""
    monkeypatch.setattr(plt, "show", lambda: plt.close("all"))


@pytest.fixture(scope="module")
def model(data) -> regression.TunedModel:
    """Return a quickly trained ridge regression."""
    pipeline = regression.build_model("Ridge").fit(data.X_train, data.y_train)
    return regression.TunedModel("Ridge", pipeline, cv_mae=800.0, places=data.places)


def test_exploration_runs(data):
    explore(data)


def test_segments_ignore_price_and_cover_all_flats(data):
    assert not any("price" in column for column in segments.INPUTS)
    profile = segments.find_segments(data)
    assert profile["Byty"].sum() == len(data.train)


def test_comparison_beats_the_baseline(data, monkeypatch):
    names = [regression.BASELINE, "Lineárna regresia", "Rozhodovací strom"]
    monkeypatch.setattr(regression, "MODELS", {name: regression.MODELS[name] for name in names})
    results = regression.compare_regressors(data)
    assert set(results.index) == set(names)
    assert results.cv_mae["Lineárna regresia"] < results.cv_mae[regression.BASELINE] / 2


def test_tuning_returns_the_model_with_the_lowest_error(data, monkeypatch):
    grids = {"Ridge": {"alpha": [0.1, 1e6]}, "Rozhodovací strom": {"max_depth": [1]}}
    monkeypatch.setattr(regression, "SEARCH_SPACE", grids)
    results = pd.DataFrame({"cv_mae": [5000.0, 5000.0]}, index=list(grids))
    best = regression.tune(results, data)
    assert best.name == "Ridge"
    assert best.pipeline.named_steps["model"].regressor_.alpha == 0.1


def test_evaluation_reports_the_whole_region_and_brno(model, data):
    metrics = regression.evaluate(model, data)
    assert {"Celý kraj", "Brno", "Mimo Brna", regression.BASELINE} == set(metrics.index)
    assert metrics.MAE["Celý kraj"] < metrics.MAE[regression.BASELINE]


def test_larger_flat_costs_more(model):
    small = regression.predict_rent(model, area=40, disposition="2+kk", city="Brno")
    large = regression.predict_rent(model, area=80, disposition="2+kk", city="Brno")
    assert 0 < small < large


def test_town_is_found_without_accents_and_case(model):
    exact = regression.predict_rent(model, 50, "2+kk", "Brno", quarter="Veveří")
    assert regression.predict_rent(model, 50, "2+kk", "brno", quarter="veveri") == exact


@pytest.mark.parametrize(("changes", "error", "message"), [
    ({"city": "Znojm"}, ValueError, "Znojmo"),
    ({"quarter": "Nikde"}, ValueError, "Nikde"),
    ({"disposition": "garáž"}, ValueError, "garáž"),
    ({"area": 0}, ValueError, "plocha"),
    ({"condition": "Zámok"}, ValueError, "Novostavba"),
    ({"bazen": True}, TypeError, "bazen"),
])
def test_wrong_input_is_explained(model, changes, error, message):
    with pytest.raises(error, match=message):
        regression.predict_rent(model, **({"area": 50, "disposition": "2+kk", "city": "Brno"} | changes))


def test_price_classes_follow_limits():
    limits = classification.class_limits(pd.Series(np.arange(1, 10, dtype=float)))
    classes = classification.price_classes(pd.Series([0.0, 5.0, 100.0]), limits)
    assert classes.tolist() == ["lacný", "bežný", "drahý"]


def test_class_limits_come_from_training_data_only(data, monkeypatch):
    seen = []
    original = classification.class_limits
    monkeypatch.setattr(classification, "class_limits", lambda price: seen.append(len(price)) or original(price))
    names = [classification.BASELINE, "Logistická regresia", "Naive Bayes"]
    monkeypatch.setattr(classification, "MODELS", {name: classification.MODELS[name] for name in names})
    results = classification.compare_classifiers(data)
    assert seen == [len(data.train)]
    assert results.cv_f1.drop(classification.BASELINE).min() > results.cv_f1[classification.BASELINE]
