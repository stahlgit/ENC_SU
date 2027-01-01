"""Step 4: explore the training data. Test data stay hidden, so no decision is based on them."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from enc_su.dataset import FEATURES, DataSplit
from enc_su.plots import BLUE, DIVERGING, MUTED, ORANGE, SEQUENTIAL, THOUSANDS, number, plain_axis, show

SLOVAK_NAMES = {
    "price": "nájom", "area_m2": "plocha", "mf_rent_m2": "cenová mapa MF", "center_km": "vzdialenosť do centra Brna",
    "transport_m": "vzdialenosť k zastávke", "shop_m": "vzdialenosť k obchodu", "rooms": "počet izieb", "floor": "poschodie",
    "lat": "zemepisná šírka", "lon": "zemepisná dĺžka", "kitchenette": "kuchynský kút", "in_brno": "Brno",
    "balcony": "balkón/lodžia", "terrace": "terasa", "cellar": "pivnica", "parking": "parkovanie", "condition": "stav",
    "building_type": "typ budovy", "furnished": "vybavenie", "elevator": "výťah", "energy_class": "energetická trieda",
}


def explore(data: DataSplit) -> None:
    """Show summary statistics, distribution of rent, its relation to features and missing values."""
    train = data.train
    summary = train[["price", "price_m2", "area_m2", "rooms", "center_km"]].describe().loc[["mean", "std", "min", "50%", "max"]]
    summary.index = ["priemer", "smer. odchýlka", "minimum", "medián", "maximum"]
    summary.columns = ["Nájom (Kč)", "Nájom (Kč/m²)", "Plocha (m²)", "Izby", "Do centra Brna (km)"]
    show(summary, "Základné štatistiky trénovacích dát", decimals=1)

    _plot_rent(train)
    _plot_location_and_correlations(train)
    _plot_categories_and_missing(train)


def _plot_rent(train: pd.DataFrame) -> None:
    """Draw the distribution of rent before and after the logarithm and its relation to area."""
    _, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    axes[0].hist(train.price, bins=40, color=BLUE, rwidth=0.9)
    axes[0].set(title=f"Nájom je zošikmený (šikmosť {number(train.price.skew(), 1)})", xlabel="Kč/mesiac", ylabel="počet bytov")
    axes[0].xaxis.set_major_formatter(THOUSANDS)

    log_rent = np.log(train.price)
    axes[1].hist(log_rent, bins=40, color=BLUE, rwidth=0.9)
    axes[1].set(title=f"Logaritmus nájmu (šikmosť {number(log_rent.skew(), 1)})", xlabel="ln(Kč/mesiac)", ylabel="počet bytov")

    for in_brno, color, label in [(1, BLUE, "Brno"), (0, ORANGE, "mimo Brna")]:
        part = train[train.in_brno == in_brno]
        axes[2].scatter(part.area_m2, part.price, s=14, alpha=0.6, color=color, linewidths=0, label=label)
    axes[2].set(title="Nájom rastie s plochou, v Brne je vyšší", xlabel="plocha (m²)", ylabel="Kč/mesiac")
    axes[2].yaxis.set_major_formatter(THOUSANDS)
    axes[2].legend()
    plt.show()


def _plot_location_and_correlations(train: pd.DataFrame) -> None:
    """Draw a map of rent per m² and the correlation matrix of numeric features."""
    _, axes = plt.subplots(1, 2, figsize=(14, 5.6), width_ratios=[1, 1.15])
    ordered = train.sort_values("price_m2")
    low, high = train.price_m2.quantile([0.05, 0.95])
    points = axes[0].scatter(ordered.lon, ordered.lat, c=ordered.price_m2, s=16, cmap=SEQUENTIAL, vmin=low, vmax=high, linewidths=0)
    axes[0].set(title="Najdrahšie Kč/m² je v Brne", xlabel="zemepisná dĺžka", ylabel="zemepisná šírka")
    axes[0].set_aspect(1 / np.cos(np.radians(49)))
    plt.colorbar(points, ax=axes[0], label="Kč/m²", shrink=0.75)

    columns = ["price", "area_m2", "rooms", "mf_rent_m2", "center_km", "in_brno", "floor", "balcony", "terrace", "parking", "transport_m"]
    correlations = train[columns].corr(method="spearman")
    names = [SLOVAK_NAMES[column] for column in columns]
    axes[1].imshow(correlations, cmap=DIVERGING, vmin=-1, vmax=1)
    axes[1].set_xticks(range(len(names)), names, rotation=45, ha="right")
    axes[1].set_yticks(range(len(names)), names)
    for row, column in np.ndindex(correlations.shape):
        value = correlations.iloc[row, column]
        axes[1].text(column, row, number(value, 1), ha="center", va="center", fontsize=8, color="white" if abs(value) > 0.75 else "#191919")
    axes[1].set_title("Spearmanova korelácia")
    plain_axis(axes[1])
    plt.show()


def _plot_categories_and_missing(train: pd.DataFrame) -> None:
    """Draw median rent per m² by condition and disposition, and the share of missing values."""
    _, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, column, title in [(axes[0], "condition", "Medián Kč/m² podľa stavu"), (axes[1], "disposition", "Medián Kč/m² podľa dispozície")]:
        groups = train.groupby(column).price_m2.agg(["median", "size"])
        groups = groups[groups["size"] >= 15].sort_values("median")
        _horizontal_bars(ax, groups["median"], decimals=0)
        ax.set_title(title)

    missing = 100 * train[FEATURES].isna().mean().sort_values()
    missing = missing[missing > 1].rename(index=SLOVAK_NAMES)
    _horizontal_bars(axes[2], missing, decimals=0)
    axes[2].set_title("Chýbajúce hodnoty (%)")
    plt.show()


def _horizontal_bars(ax: plt.Axes, values: pd.Series, decimals: int) -> None:
    """Draw labelled bars; values are written at the ends, so the axis is not needed."""
    bars = ax.barh(values.index.astype(str), values, height=0.6, color=BLUE)
    ax.bar_label(bars, labels=[number(value, decimals) for value in values], padding=4, color=MUTED, fontsize=9)
    ax.xaxis.set_visible(False)
    ax.margins(x=0.12)
    plain_axis(ax)
