"""Shared look of charts and tables. Colors come from a palette checked for color blindness."""

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#257de0", "#efefef", "#ec4647"])


def use_style() -> None:
    """Set the common chart style; called once when the package is imported."""
    plt.rcParams.update({
        "figure.dpi": 110, "figure.constrained_layout.use": True, "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED, "axes.titlecolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "lines.linewidth": 2, "legend.frameon": False,
    })


def number(value: float, decimals: int = 0) -> str:
    """Format a number the Slovak way: 12 345,6."""
    value = round(value, decimals) + 0.0  # avoids '-0'
    return f"{value:,.{decimals}f}".replace(",", " ").replace(".", ",")


THOUSANDS = FuncFormatter(lambda value, _: number(value))


def show(table: pd.DataFrame, title: str, decimals: int = 0) -> None:
    """Display a table with a caption in the notebook.

    Counts and values from 100 up are rounded to whole numbers, the rest to the given decimals.
    """
    def text(value) -> str:
        if not isinstance(value, (int, float)):
            return value
        return number(value, 0 if float(value).is_integer() or abs(value) >= 100 else decimals)

    styled = table.style.format(text, na_rep="–")
    display(styled.set_caption(title).set_table_styles([
        {"selector": "caption", "props": "font-weight: bold; text-align: left; padding-bottom: 6px"},
    ]))


def plain_axis(ax: plt.Axes) -> None:
    """Remove grid and ticks from charts where position on the axis is not a value (heatmaps)."""
    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
