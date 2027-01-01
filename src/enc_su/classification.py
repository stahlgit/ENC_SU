"""Step 9: the same data as a classification task. Is the flat cheap, usual or expensive per m²?"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, classification_report, confusion_matrix, roc_curve
from sklearn.model_selection import cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from enc_su.config import N_JOBS, SEED
from enc_su.dataset import DataSplit, build_preprocessor
from enc_su.plots import AQUA, BLUE, MUTED, ORANGE, SEQUENTIAL, number, plain_axis, show

BASELINE = "Najčastejšia trieda (základ)"
CLASSES = ["lacný", "bežný", "drahý"]

MODELS: dict[str, ClassifierMixin] = {
    BASELINE: DummyClassifier(strategy="most_frequent"),
    "Logistická regresia": LogisticRegression(max_iter=2000),
    "Naive Bayes": GaussianNB(),
    "k-NN": KNeighborsClassifier(n_neighbors=15),
    "Rozhodovací strom": DecisionTreeClassifier(min_samples_leaf=15, random_state=SEED),
    # SVM gives no probabilities by itself, calibration adds them for the ROC curve.
    "SVM": CalibratedClassifierCV(SVC(), ensemble=False),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=SEED),
}


def class_limits(price_m2: pd.Series) -> tuple[float, float]:
    """Return the limits that split rents per m² into three equally large classes."""
    low, high = price_m2.quantile([1 / 3, 2 / 3])
    return float(low), float(high)


def price_classes(price_m2: pd.Series, limits: tuple[float, float]) -> pd.Series:
    """Assign every rent per m² to one of CLASSES."""
    return pd.cut(price_m2, [-np.inf, *limits, np.inf], labels=CLASSES).astype(str)


def compare_classifiers(data: DataSplit) -> pd.DataFrame:
    """Compare classifiers by cross-validation and check the best one on the test data.

    Limits of the classes come from the training data only. Macro F1 gives all three classes
    the same weight.

    Returns:
        Macro F1, accuracy and AUC of every model, best model first.
    """
    limits = class_limits(data.train.price_m2)
    y_train = price_classes(data.train.price_m2, limits)
    print(f"Hranice tried: lacný do {number(limits[0])} Kč/m², drahý nad {number(limits[1])} Kč/m²")

    scoring = {"f1": "f1_macro", "accuracy": "accuracy", "auc": "roc_auc_ovr"}
    rows = {}
    for name in MODELS:
        scores = cross_validate(_build_model(name), data.X_train, y_train, cv=data.folds(), scoring=scoring, n_jobs=N_JOBS)
        rows[name] = {"cv_f1": scores["test_f1"].mean(), "cv_std": scores["test_f1"].std(),
                      "cv_accuracy": scores["test_accuracy"].mean(), "cv_auc": scores["test_auc"].mean()}
    results = pd.DataFrame(rows).T.sort_values("cv_f1", ascending=False)
    show(results.set_axis(["Makro F1", "± medzi foldmi", "Accuracy", "AUC"], axis=1),
         "Klasifikačné modely (5-násobná krížová validácia)", decimals=3)

    best = results.index[0]
    model = _build_model(best).fit(data.X_train, y_train)
    _evaluate_on_test(best, model, data.X_test, price_classes(data.test.price_m2, limits))
    return results


def _build_model(name: str) -> Pipeline:
    """Return preprocessing and classifier in one pipeline."""
    return Pipeline([("preprocess", build_preprocessor()), ("model", clone(MODELS[name]))])


def _evaluate_on_test(name: str, model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    """Show precision, recall, confusion matrix and ROC curves of the best classifier."""
    predicted = model.predict(X_test)
    report = pd.DataFrame(classification_report(y_test, predicted, labels=CLASSES, output_dict=True, zero_division=0)).T
    report = report.loc[[*CLASSES, "macro avg"]].rename(index={"macro avg": "makro priemer"})
    show(report.set_axis(["Precision", "Recall", "F1", "Byty"], axis=1), f"Výsledok na testovacích dátach: {name}", decimals=2)

    _, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    matrix = confusion_matrix(y_test, predicted, labels=CLASSES)
    axes[0].imshow(matrix, cmap=SEQUENTIAL)
    for row, column in np.ndindex(matrix.shape):
        dark = matrix[row, column] > matrix.max() / 2
        axes[0].text(column, row, matrix[row, column], ha="center", va="center", fontsize=13, color="white" if dark else "#191919")
    axes[0].set_xticks(range(3), CLASSES)
    axes[0].set_yticks(range(3), CLASSES)
    axes[0].set(title="Matica zámen", xlabel="predpovedaná trieda", ylabel="skutočná trieda")
    plain_axis(axes[0])

    probabilities = model.predict_proba(X_test)
    for label, color in zip(CLASSES, [BLUE, ORANGE, AQUA]):
        false_positive, true_positive, _ = roc_curve(y_test == label, probabilities[:, list(model.classes_).index(label)])
        axes[1].plot(false_positive, true_positive, color=color, label=f"{label} (AUC {number(auc(false_positive, true_positive), 2)})")
    axes[1].plot([0, 1], [0, 1], color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)), label="náhodný odhad")
    axes[1].set(title="ROC krivky (trieda proti ostatným)", xlabel="podiel falošných poplachov", ylabel="podiel zachytených")
    axes[1].legend(loc="lower right")
    plt.show()
