"""Prediction of flat rents in the South Moravian Region (semester project ENC-SU).

Every step of the project is one function, called in this order from the notebook
src/notebooks/02_projekt.ipynb.
"""

from enc_su.classification import compare_classifiers
from enc_su.cleaning import clean
from enc_su.data import load_data
from enc_su.dataset import split_data
from enc_su.explore import explore
from enc_su.plots import use_style
from enc_su.regression import compare_regressors, evaluate, predict_rent, tune
from enc_su.segments import find_segments

use_style()

__all__ = [
    "clean", "compare_classifiers", "compare_regressors", "evaluate", "explore", "find_segments",
    "load_data", "predict_rent", "split_data", "tune",
]
