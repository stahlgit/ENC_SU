"""Steps 6 to 8: compare regression models, tune them, evaluate the best one and use it."""

import difflib
import unicodedata
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, median_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, cross_validate, validation_curve
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from enc_su.cleaning import split_disposition
from enc_su.config import N_JOBS, SEED
from enc_su.dataset import CATEGORICAL, FEATURES, MISSING_CATEGORY, DataSplit, build_preprocessor
from enc_su.explore import SLOVAK_NAMES
from enc_su.plots import BLUE, MUTED, ORANGE, THOUSANDS, number, plain_axis, show

BASELINE = "Medián (základ)"
POLYNOMIAL = "Polynomiálna regresia"

# Default settings of scikit-learn, so tuning has something to improve.
MODELS: dict[str, RegressorMixin] = {
    BASELINE: DummyRegressor(strategy="median"),
    "Lineárna regresia": LinearRegression(),
    POLYNOMIAL: LinearRegression(),
    "Ridge": Ridge(),
    "k-NN": KNeighborsRegressor(),
    "Rozhodovací strom": DecisionTreeRegressor(random_state=SEED),
    "SVM": SVR(),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=SEED),
    "Gradient Boosting": GradientBoostingRegressor(random_state=SEED),
}

SEARCH_SPACE: dict[str, dict[str, list]] = {
    "Ridge": {"alpha": [0.1, 0.3, 1, 3, 10, 30, 100, 300]},
    "k-NN": {"n_neighbors": [3, 5, 8, 12, 16, 24], "weights": ["uniform", "distance"], "p": [1, 2]},
    "Rozhodovací strom": {"max_depth": [3, 5, 7, 10, None], "min_samples_leaf": [1, 5, 10, 20, 40], "ccp_alpha": [0, 0.0003, 0.001]},
    "SVM": {"C": [1, 3, 10, 30, 100], "gamma": [0.001, 0.003, 0.01, 0.03], "epsilon": [0.03, 0.1]},
    "Random Forest": {"max_features": [0.2, 0.35, 0.5, 1.0], "min_samples_leaf": [1, 2, 4]},
    "Gradient Boosting": {"n_estimators": [200, 400, 800], "learning_rate": [0.02, 0.05, 0.1], "max_depth": [2, 3, 4, 5],
                          "subsample": [0.6, 0.8], "max_features": [0.2, 0.4], "min_samples_leaf": [3, 8]},
}
MAX_CANDIDATES = 30  # random search tries at most this many settings of one model

# Details of a new flat that predict_rent accepts next to area, disposition and place.
DETAILS = ["floor", "balcony", "terrace", "cellar", "parking", *CATEGORICAL]


@dataclass(frozen=True)
class TunedModel:
    """Best model after tuning, trained on all training flats.

    Attributes:
        name: Name of the algorithm.
        pipeline: Preprocessing and model together, input are raw features.
        cv_mae: Mean absolute error from cross-validation in Kč.
        places: Location features of towns and quarters for predictions of new flats.
    """

    name: str
    pipeline: Pipeline
    cv_mae: float
    places: pd.DataFrame

    def __repr__(self) -> str:
        return f"TunedModel({self.name}, chyba pri krížovej validácii {number(self.cv_mae)} Kč)"


def build_model(name: str) -> Pipeline:
    """Return preprocessing and model in one pipeline, trained on the logarithm of rent.

    Error of 2 000 Kč matters more for a cheap flat than for an expensive one. Logarithm makes the
    models minimise relative errors; predictions are converted back to Kč automatically.
    """
    return Pipeline([
        ("preprocess", build_preprocessor(degree=2 if name == POLYNOMIAL else 1)),
        ("model", TransformedTargetRegressor(clone(MODELS[name]), func=np.log, inverse_func=np.exp)),
    ])


def compare_regressors(data: DataSplit) -> pd.DataFrame:
    """Compare all models with default settings by cross-validation on the training data.

    Returns:
        Training and validation error of every model, best model first.
    """
    scoring = {"mae": "neg_mean_absolute_error", "mape": "neg_mean_absolute_percentage_error", "r2": "r2"}
    folds = data.folds()
    rows = {}
    for name in MODELS:
        scores = cross_validate(build_model(name), data.X_train, data.y_train, cv=folds, scoring=scoring,
                                return_train_score=True, n_jobs=N_JOBS)
        rows[name] = {
            "train_mae": -scores["train_mae"].mean(),
            "cv_mae": -scores["test_mae"].mean(),
            "cv_std": scores["test_mae"].std(),
            "cv_mape": -100 * scores["test_mape"].mean(),
            "cv_r2": scores["test_r2"].mean(),
        }
    results = pd.DataFrame(rows).T.sort_values("cv_mae")

    table = results.set_axis(["MAE tréning (Kč)", "MAE validácia (Kč)", "± medzi foldmi", "MAPE (%)", "R²"], axis=1)
    show(table, "Regresné modely s predvolenými nastaveniami (5-násobná krížová validácia)", decimals=2)
    _plot_comparison(results)
    return results


def tune(results: pd.DataFrame, data: DataSplit) -> TunedModel:
    """Search for the best hyperparameters of every model and return the overall winner.

    Args:
        results: Output of compare_regressors, used to show what tuning has improved.
        data: Training data; the test set is not used.
    """
    folds = data.folds()
    searches, rows = {}, {}
    for name, space in SEARCH_SPACE.items():
        candidates = int(np.prod([len(values) for values in space.values()]))
        search = RandomizedSearchCV(
            build_model(name), {f"model__regressor__{key}": values for key, values in space.items()},
            n_iter=min(candidates, MAX_CANDIDATES), cv=folds, scoring="neg_mean_absolute_error", n_jobs=N_JOBS, random_state=SEED,
        ).fit(data.X_train, data.y_train)
        searches[name] = search
        settings = {key.rsplit("__", 1)[1]: value for key, value in search.best_params_.items()}
        rows[name] = {"before": results.cv_mae[name], "after": -search.best_score_,
                      "settings": ", ".join(f"{key}={value}" for key, value in settings.items())}
    tuned = pd.DataFrame(rows).T.sort_values("after")

    show(tuned.set_axis(["MAE pred ladením (Kč)", "MAE po ladení (Kč)", "Najlepšie nastavenie"], axis=1), "Ladenie hyperparametrov")
    _plot_tuning(tuned, data, folds)
    best = tuned.index[0]
    return TunedModel(best, searches[best].best_estimator_, float(tuned.after[best]), data.places)


def evaluate(best: TunedModel, data: DataSplit) -> pd.DataFrame:
    """Measure the final model once on test flats that no previous step has seen.

    Returns:
        Errors for the whole region, for Brno, for the rest and for the baseline.
    """
    test = data.test
    predicted = pd.Series(best.pipeline.predict(data.X_test), index=test.index)
    baseline = pd.Series(data.y_train.median(), index=test.index)
    in_brno = test.in_brno == 1
    metrics = pd.DataFrame({
        "Celý kraj": _errors(test.price, predicted),
        "Brno": _errors(test.price[in_brno], predicted[in_brno]),
        "Mimo Brna": _errors(test.price[~in_brno], predicted[~in_brno]),
        BASELINE: _errors(test.price, baseline),
    }).T
    show(metrics, f"Výsledok na testovacích dátach: {best.name}", decimals=2)

    low, high = _bootstrap_interval((test.price - predicted).abs())
    print(f"95 % interval spoľahlivosti pre MAE celého kraja: {number(low)} až {number(high)} Kč")

    _plot_evaluation(best, data, predicted)
    _show_worst_errors(test, predicted)
    return metrics


def predict_rent(best: TunedModel, area: float, disposition: str, city: str, quarter: str | None = None, **details) -> float:
    """Estimate monthly rent of a new flat.

    Args:
        best: Output of tune.
        area: Usable area in m².
        disposition: For example '2+kk'.
        city: Town of the South Moravian Region that occurs in the training data.
        quarter: Quarter of the town, for example 'Veveří'.
        details: Any of DETAILS, for example floor=3, balcony=True, condition='Novostavba'.

    Raises:
        ValueError: If the place, disposition, area or category is not known.
        TypeError: If there is no such detail.
    """
    if unknown := set(details) - set(DETAILS):
        raise TypeError(f"Neznámy údaj {', '.join(sorted(unknown))}. Možnosti: {', '.join(DETAILS)}")
    if not area > 0:
        raise ValueError("Obytná plocha musí byť kladná")
    size = split_disposition(pd.Series([disposition])).iloc[0]
    if size.isna().any():
        raise ValueError(f"Neznáma dispozícia {disposition!r}, zadaj napríklad '2+kk' alebo '3+1'")
    _check_categories(best, details)

    place = _find_place(best.places, city, quarter)
    flat = {name: np.nan for name in FEATURES} | place.to_dict() | size.to_dict() | {"area_m2": area} | details
    flat["mf_rent_m2"] = place[f"rent_{int(min(size.rooms, 4))}"]
    row = pd.DataFrame([flat])[FEATURES]
    numeric = [name for name in FEATURES if name not in CATEGORICAL]
    rent = float(best.pipeline.predict(row.astype({name: float for name in numeric}))[0])

    where = f"{place.city} - {place.quarter}" if isinstance(place.quarter, str) else place.city
    print(f"{disposition}, {number(area)} m², {where}: {number(rent)} Kč/mesiac (priemerná chyba ±{number(best.cv_mae)} Kč)")
    return rent


def _errors(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    """Return the usual regression metrics."""
    return {
        "Byty": len(actual),
        "MAE": mean_absolute_error(actual, predicted),
        "Medián chyby": median_absolute_error(actual, predicted),
        "RMSE": root_mean_squared_error(actual, predicted),
        "MAPE (%)": 100 * mean_absolute_percentage_error(actual, predicted),
        "R²": r2_score(actual, predicted),
    }


def _bootstrap_interval(errors: pd.Series, repeats: int = 2000) -> np.ndarray:
    """Return a 95 % interval of the mean error, from repeated sampling of test flats."""
    rng = np.random.default_rng(SEED)
    means = rng.choice(errors.to_numpy(), size=(repeats, len(errors))).mean(axis=1)
    return np.quantile(means, [0.025, 0.975])


def _check_categories(best: TunedModel, details: dict) -> None:
    """Refuse a category the model has never seen; the encoder would silently ignore it."""
    encoder = best.pipeline.named_steps["preprocess"].named_transformers_["categorical"][-1]
    for column, known in zip(CATEGORICAL, encoder.categories_):
        if column in details and details[column] not in known:
            options = ", ".join(value for value in known if value != MISSING_CATEGORY)
            raise ValueError(f"Neznáma hodnota {column}={details[column]!r}. Možnosti: {options}")


def _simplify(name: str) -> str:
    """Return the name in lower case without accents."""
    return unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower().strip()


def _find_place(places: pd.DataFrame, city: str, quarter: str | None) -> pd.Series:
    """Return the row of the given town or quarter; accents and case do not matter."""
    towns = places[places.quarter.isna()]
    chosen = towns[towns.city.map(_simplify) == _simplify(city)]
    if chosen.empty:
        raise ValueError(f"Obec {city!r} nie je v dátach.{_suggest(city, towns.city)}")
    if quarter is None:
        return chosen.iloc[0]
    quarters = places[(places.city == chosen.iloc[0].city) & places.quarter.notna()]
    chosen = quarters[quarters.quarter.map(_simplify) == _simplify(quarter)]
    if chosen.empty:
        raise ValueError(f"Časť {quarter!r} obce {city} nie je v dátach.{_suggest(quarter, quarters.quarter)}")
    return chosen.iloc[0]


def _suggest(name: str, options: pd.Series) -> str:
    """Return a hint with similar names, or nothing if there are none."""
    original = {_simplify(option): option for option in options}
    matches = difflib.get_close_matches(_simplify(name), original, n=3)
    return f" Myslel si: {', '.join(original[match] for match in matches)}?" if matches else ""


def _plot_comparison(results: pd.DataFrame) -> None:
    """Draw training and validation error; large gap between them means overfitting."""
    ordered = results.iloc[::-1]
    _, ax = plt.subplots(figsize=(10, 4.2))
    ax.hlines(ordered.index, ordered.train_mae, ordered.cv_mae, color="#c4c4c4", linewidth=2, zorder=1)
    ax.scatter(ordered.train_mae, ordered.index, s=55, color=ORANGE, label="tréning", zorder=3)
    ax.errorbar(ordered.cv_mae, ordered.index, xerr=ordered.cv_std, fmt="o", markersize=7.5, color=BLUE, capsize=3, linewidth=1.5,
                label="validácia (± smer. odchýlka)", zorder=2)
    ax.set(title="Veľká medzera medzi tréningom a validáciou = preučenie", xlabel="priemerná absolútna chyba (Kč)")
    ax.set_xlim(left=0)
    ax.xaxis.set_major_formatter(THOUSANDS)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper right")
    plt.show()


def _plot_tuning(tuned: pd.DataFrame, data: DataSplit, folds: list) -> None:
    """Draw errors before and after tuning, and how depth of a tree leads to overfitting."""
    _, axes = plt.subplots(1, 2, figsize=(14, 4))
    ordered = tuned.iloc[::-1]
    axes[0].hlines(ordered.index, ordered.after.astype(float), ordered.before.astype(float), color="#c4c4c4", linewidth=2, zorder=1)
    axes[0].scatter(ordered.before, ordered.index, s=55, color=ORANGE, label="pred ladením", zorder=2)
    axes[0].scatter(ordered.after, ordered.index, s=55, color=BLUE, label="po ladení", zorder=3)
    axes[0].set(title="Čo prinieslo ladenie", xlabel="MAE pri krížovej validácii (Kč)")
    axes[0].xaxis.set_major_formatter(THOUSANDS)
    axes[0].grid(axis="y", visible=False)
    axes[0].legend(loc="upper right")

    depths = list(range(1, 16))
    train_scores, valid_scores = validation_curve(
        build_model("Rozhodovací strom"), data.X_train, data.y_train, param_name="model__regressor__max_depth", param_range=depths,
        cv=folds, scoring="neg_mean_absolute_error", n_jobs=N_JOBS)
    axes[1].plot(depths, -train_scores.mean(axis=1), color=ORANGE, label="tréning")
    axes[1].plot(depths, -valid_scores.mean(axis=1), color=BLUE, label="validácia")
    axes[1].set(title="Rozhodovací strom: podučenie vľavo, preučenie vpravo", xlabel="maximálna hĺbka stromu", ylabel="MAE (Kč)")
    axes[1].set_ylim(bottom=0)
    axes[1].yaxis.set_major_formatter(THOUSANDS)
    axes[1].legend()
    plt.show()


def _plot_evaluation(best: TunedModel, data: DataSplit, predicted: pd.Series) -> None:
    """Draw predictions against reality, error by level of rent and importance of features."""
    test = data.test
    _, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    limit = max(test.price.max(), predicted.max()) * 1.03
    axes[0].plot([0, limit], [0, limit], color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    axes[0].scatter(test.price, predicted, s=16, alpha=0.6, color=BLUE, linewidths=0)
    axes[0].set(title="Predikcia a skutočnosť", xlabel="skutočný nájom (Kč)", ylabel="predpovedaný nájom (Kč)", xlim=(0, limit), ylim=(0, limit))
    axes[0].xaxis.set_major_formatter(THOUSANDS)
    axes[0].yaxis.set_major_formatter(THOUSANDS)

    bands = pd.cut(test.price, [0, 12000, 16000, 20000, 25000, np.inf], labels=["do 12", "12–16", "16–20", "20–25", "nad 25"])
    bias = (100 * (predicted - test.price) / test.price).groupby(bands, observed=True).median()
    bars = axes[1].bar(bias.index.astype(str), bias, width=0.55, color=BLUE)
    axes[1].bar_label(bars, labels=[f"{number(value)} %" for value in bias], padding=3, color=MUTED, fontsize=9)
    axes[1].axhline(0, color=MUTED, linewidth=1)
    axes[1].set(title="Odchýlka podľa výšky nájmu (medián)", xlabel="skutočný nájom (tis. Kč)")
    axes[1].yaxis.set_visible(False)
    axes[1].margins(y=0.15)
    plain_axis(axes[1])

    importance = permutation_importance(best.pipeline, data.X_test, data.y_test, scoring="neg_mean_absolute_error",
                                        n_repeats=10, random_state=SEED, n_jobs=N_JOBS)
    top = pd.Series(importance.importances_mean, index=FEATURES).sort_values().tail(10).rename(index=SLOVAK_NAMES)
    bars = axes[2].barh(top.index, top, height=0.6, color=BLUE)
    axes[2].bar_label(bars, labels=[number(value) for value in top], padding=4, color=MUTED, fontsize=9)
    axes[2].set_title("Nárast chyby po premiešaní príznaku (Kč)")
    axes[2].xaxis.set_visible(False)
    axes[2].margins(x=0.15)
    plain_axis(axes[2])
    plt.show()


def _show_worst_errors(test: pd.DataFrame, predicted: pd.Series, count: int = 5) -> None:
    """List the flats with the largest errors; they show what the model cannot know."""
    worst = test.assign(predicted=predicted, error=predicted - test.price)
    worst = worst.reindex(worst.error.abs().sort_values(ascending=False).index).head(count)
    columns = {"city": "Obec", "disposition": "Dispozícia", "area_m2": "Plocha (m²)", "condition": "Stav", "price": "Skutočnosť (Kč)",
               "predicted": "Predikcia (Kč)", "error": "Rozdiel (Kč)"}
    show(worst[list(columns)].rename(columns=columns).reset_index(drop=True), "Najväčšie chyby na testovacích dátach")
