"""Step 5: unsupervised learning. Find segments of the market without looking at rent."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from enc_su.config import SEED
from enc_su.dataset import DataSplit
from enc_su.plots import AQUA, BLUE, MUTED, ORANGE, number, show

INPUTS = ["area_m2", "rooms", "center_km", "mf_rent_m2"]
CLUSTER_COUNTS = range(2, 9)
DBSCAN_NEIGHBORS = 10
COLORS = [BLUE, ORANGE, AQUA, "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NOISE_COLOR = "#c4c4c4"


def find_segments(data: DataSplit) -> pd.DataFrame:
    """Cluster training flats by size and location with three algorithms and describe the segments.

    Number of clusters is the one with the best silhouette. Rent is not an input, it only
    helps to interpret the result. PCA is used to draw the clusters in two dimensions.

    Returns:
        Profile of K-means clusters, one row per segment.
    """
    # Distances mix metres, rooms and kilometres, so all inputs must be on the same scale.
    scale = make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(np.log1p), StandardScaler())
    X = scale.fit_transform(data.train[INPUTS])

    models = {k: KMeans(k, n_init=10, random_state=SEED).fit(X) for k in CLUSTER_COUNTS}
    silhouettes = {k: silhouette_score(X, model.labels_) for k, model in models.items()}
    best_k = max(silhouettes, key=silhouettes.get)
    _plot_choice_of_k(X, {k: model.inertia_ for k, model in models.items()}, silhouettes, best_k)

    labels = {
        "K-means": models[best_k].labels_,
        "Hierarchické (Ward)": AgglomerativeClustering(best_k).fit_predict(X),
        "DBSCAN": DBSCAN(eps=_dbscan_radius(X), min_samples=DBSCAN_NEIGHBORS).fit_predict(X),
    }
    _plot_clusters(X, labels)
    show(_compare_algorithms(X, labels), "Porovnanie algoritmov zhlukovania", decimals=2)

    profile = _profile(data.train, labels["K-means"])
    show(profile, "Segmenty trhu podľa K-means (mediány)")
    return profile


def _dbscan_radius(X: np.ndarray) -> float:
    """Return a radius in which 90 % of flats have enough neighbors to belong to a cluster."""
    distances, _ = NearestNeighbors(n_neighbors=DBSCAN_NEIGHBORS).fit(X).kneighbors(X)
    return float(np.quantile(distances[:, -1], 0.9))


def _compare_algorithms(X: np.ndarray, labels: dict[str, np.ndarray]) -> pd.DataFrame:
    """Return number of clusters, silhouette and agreement with K-means for every algorithm."""
    rows = {}
    for name, found in labels.items():
        inside = found >= 0  # DBSCAN marks noise as -1
        clusters = len(set(found[inside]))
        rows[name] = {
            "Zhluky": clusters,
            "Šum (%)": 100 * (1 - inside.mean()),
            "Silueta": silhouette_score(X[inside], found[inside]) if clusters > 1 else np.nan,
            "Zhoda s K-means (ARI)": adjusted_rand_score(labels["K-means"], found),
        }
    return pd.DataFrame(rows).T


def _profile(train: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Describe every cluster by medians of its flats, including rent that was not an input."""
    groups = train.groupby(labels)
    profile = pd.DataFrame({
        "Byty": groups.size(),
        "Plocha (m²)": groups.area_m2.median(),
        "Izby": groups.rooms.median(),
        "Do centra Brna (km)": groups.center_km.median(),
        "Podiel Brna (%)": 100 * groups.in_brno.mean(),
        "Nájom (Kč)": groups.price.median(),
        "Nájom (Kč/m²)": groups.price_m2.median(),
    })
    profile.index = [f"Segment {number + 1}" for number in profile.index]
    return profile


def _plot_choice_of_k(X: np.ndarray, inertia: dict[int, float], silhouettes: dict[int, float], best_k: int) -> None:
    """Draw the elbow method, silhouette and dendrogram next to each other."""
    _, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, values, title in [(axes[0], inertia, "Metóda lakťa (WCSS)"), (axes[1], silhouettes, "Silueta (vyššia je lepšia)")]:
        ax.plot(list(values), list(values.values()), color=BLUE, marker="o", markersize=6)
        ax.axvline(best_k, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
        ax.annotate(f"zvolené k = {best_k}", (best_k, max(values.values())), xytext=(6, 0), textcoords="offset points", color=MUTED, va="top")
        ax.set(title=title, xlabel="počet zhlukov k")

    dendrogram(linkage(X, method="ward"), truncate_mode="lastp", p=20, no_labels=True, ax=axes[2],
               color_threshold=0, above_threshold_color=BLUE)
    axes[2].set(title="Dendrogram (Wardova metóda)", ylabel="vzdialenosť pri spojení")
    axes[2].grid(False)
    plt.show()


def _plot_clusters(X: np.ndarray, labels: dict[str, np.ndarray]) -> None:
    """Draw clusters of every algorithm in the plane of the first two principal components."""
    pca = PCA(n_components=2, random_state=SEED)
    points = pca.fit_transform(X)
    explained = 100 * pca.explained_variance_ratio_

    _, axes = plt.subplots(1, len(labels), figsize=(14, 4.2), sharex=True, sharey=True)
    for ax, (name, found) in zip(axes, labels.items()):
        noise = found < 0
        ax.scatter(*points[noise].T, s=12, color=NOISE_COLOR, linewidths=0)
        sizes = pd.Series(found[~noise]).value_counts().sort_index()
        for cluster in sizes.index[:len(COLORS)]:
            members = points[found == cluster]
            ax.scatter(*members.T, s=12, alpha=0.7, color=COLORS[cluster], linewidths=0)
            if sizes[cluster] >= 0.02 * len(found):  # number of a tiny cluster would only add clutter
                ax.text(*np.median(members, axis=0), str(cluster + 1), fontsize=12, fontweight="bold", ha="center", va="center",
                        bbox={"boxstyle": "circle", "facecolor": "white", "edgecolor": "none", "alpha": 0.9})
        ax.set(title=name + (" (sivá = šum)" if noise.any() else ""), xlabel=f"PC1 ({number(explained[0])} % rozptylu)")
    axes[0].set_ylabel(f"PC2 ({number(explained[1])} % rozptylu)")
    plt.show()
