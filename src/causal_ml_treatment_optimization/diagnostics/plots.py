"""Static balance and overlap figures from serialized diagnostics."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .balance import BalanceRow, Overlap


def save_balance_plot(rows: list[BalanceRow], path: Path) -> None:
    """Plot up to 20 of the largest defined standardized differences."""
    defined = [(abs(row.smd), abs(row.weighted_smd or 0), row) for row in rows if row.smd is not None]
    visible = sorted(defined, key=lambda item: max(item[0], item[1]))[-20:]
    figure = Figure(figsize=(8, max(3.5, 2 + 0.26 * len(visible))), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    positions = np.arange(len(visible))
    labels = [
        row.feature if row.term == "numeric" else f"{row.feature} · {row.term}"
        for _, _, row in visible
    ]
    ax.scatter([raw for raw, _, _ in visible], positions, color="#355c7d", label="Unweighted")
    ax.scatter(
        [weighted if row.weighted_smd is not None else np.nan for _, weighted, row in visible],
        positions, color="#b54327", marker="x", label="Inverse weighted",
    )
    ax.axvline(0.1, color="0.45", linestyle=":", linewidth=1)
    ax.set(yticks=positions, yticklabels=labels, xlabel="Absolute standardized mean difference")
    ax.set_title(f"Covariate balance · {len(visible)} shown, {len(rows) - len(defined)} undefined")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    figure.savefig(path, dpi=160)


def save_overlap_plot(summary: Overlap, path: Path) -> None:
    """Plot raw propensity distributions on common bins, normalized within arm."""
    figure = Figure(figsize=(7.4, 4.6), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    for name, values, color in (("Control", summary.control, "#355c7d"),
                                ("Treated", summary.treated, "#b54327")):
        ax.stairs(np.asarray(values.histogram) / values.rows, summary.histogram_edges,
                  color=color, linewidth=1.8, label=f"{name} (n={values.rows})")
    threshold = summary.tail_threshold
    ax.axvline(threshold, color="0.45", linestyle=":", linewidth=1)
    ax.axvline(1 - threshold, color="0.45", linestyle=":", linewidth=1)
    ax.set(xlim=(0, 1), ylim=(0, None), xlabel="Probability of treatment",
           ylabel="Share of assignment arm", title="Propensity score overlap")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    figure.savefig(path, dpi=160)
