"""Render experiment figures and the ablation table from saved M10 results."""

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

COLORS = {"point": "#355c7d", "penalized": "#a4452d", "lower_quantile": "#36846c"}
LABELS = {"point": "Point uplift", "penalized": "Tuned spread", "lower_quantile": "Lower quantile"}
PDF_METADATA = {"CreationDate": None, "ModDate": None}


def save_diagnostics(data: dict, path: Path) -> None:
    """Plot diagnostics for the prespecified weak-overlap illustrative replicate."""
    fig = Figure(figsize=(10, 13), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(4, 2).ravel()
    point = np.asarray(data["prediction"])
    truth = np.asarray(data["truth"])
    prop = np.asarray(data["propensity"])
    assignment = np.asarray(data["assignment"])
    lo, hi = min(point.min(), truth.min()), max(point.max(), truth.max())
    bins = np.linspace(lo, hi, 24)
    for values, label, color in ((truth, "True", COLORS["penalized"]), (point, "Estimated", COLORS["point"])):
        axes[0].hist(values, bins=bins, histtype="step", linewidth=1.7, label=label, color=color)
    axes[0].set(title="A. Treatment effect distribution", xlabel="Risk difference", ylabel="Rows")
    axes[0].legend()

    for arm, name, color in ((0, "Control", COLORS["point"]), (1, "Treated", COLORS["penalized"])):
        count, edges = np.histogram(prop[assignment == arm], bins=np.linspace(0, 1, 21))
        axes[1].stairs(count / count.sum(), edges, label=name, linewidth=1.7, color=color)
    axes[1].set(title="B. Assignment overlap", xlabel="True treatment probability", ylabel="Within-arm share", xlim=(0, 1))
    axes[1].legend()

    balance = [item for item in data["balance"] if item["smd"] is not None]
    labels = [str(item["feature"]) if item["term"] == "numeric" else f"{item['feature']} · {item['term']}"
              for item in balance]
    axes[2].barh(labels, [abs(item["smd"]) for item in balance], color=COLORS["point"])
    axes[2].axvline(0.1, linestyle=":", color="0.4")
    axes[2].set(title="C. Covariate balance", xlabel="Absolute unweighted standardized difference")

    axes[3].scatter(truth, point, color=COLORS["point"], s=11, alpha=0.38, edgecolors="none")
    axes[3].plot([lo, hi], [lo, hi], linestyle=":", color="0.4")
    axes[3].set(title="D. Predicted versus true CATE", xlabel="True risk difference", ylabel="Estimated risk difference")

    curves = data["curves"]
    for index, metric, title in ((4, "gain", "E. Uplift curve"), (5, "qini", "F. Centered Qini curve")):
        curve = 1_000 * np.asarray(curves[metric])
        axes[index].plot(curves["fraction"], curve, color=COLORS["point"])
        axes[index].plot([0, 1], [0, curve[-1]], linestyle=":", color="0.4")
        axes[index].set(title=title, xlabel="Fraction targeted", ylabel="DR outcomes per 1,000 eligible")

    cal = data["calibration"]
    pred_bin = [item["mean_prediction"] for item in cal]
    dr_bin = [item["observed_effect"]["value"] for item in cal]
    low, high = min(pred_bin + dr_bin), max(pred_bin + dr_bin)
    axes[6].plot([low, high], [low, high], linestyle=":", color="0.4")
    axes[6].scatter(pred_bin, dr_bin, s=[12 + np.sqrt(item["count"]) for item in cal], color=COLORS["point"])
    axes[6].set(title="G. CATE calibration", xlabel="Mean predicted risk difference", ylabel="Mean held-out DR score")
    axes[7].set_axis_off()
    for ax in axes[:7]:
        ax.grid(alpha=0.18)
    fig.suptitle("Synthetic treatment-effect diagnostics · weak overlap", fontsize=15)
    fig.savefig(path, metadata=PDF_METADATA)


def save_sensitivity(results: dict, path: Path) -> None:
    cases = {row["case"]: row for row in results["cases"]}
    fig = Figure(figsize=(10.5, 11), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 2).ravel()
    for name, color in COLORS.items():
        for index, keys, column, field in (
            (0, ("budget_10", "reference", "budget_35"), "budget_per_row", "mean_value"),
            (1, ("train_200", "reference", "train_1000"), "train_rows", "mean_regret"),
        ):
            rows = [cases[key] for key in keys]
            axes[index].plot([row[column] for row in rows], [1_000 * row["policies"][name][field] for row in rows],
                             marker="o", color=color, label=LABELS[name])
    axes[0].set(title="A. Policy value by budget", xlabel="Budget per eligible row", ylabel="True outcomes per 1,000")
    axes[1].set(title="B. Oracle regret by training size", xlabel="Training rows", ylabel="Lost outcomes per 1,000")
    axes[0].legend(fontsize=8)

    styles = {"reference": "Reference", "train_200": "200 training rows", "train_1000": "1,000 training rows",
              "weak_overlap": "Weak overlap", "linear_model": "Linear model", "subsample": "Subsample"}
    for key, label in styles.items():
        row = cases[key]
        axes[2].scatter(row["width"], row["coverage"], s=28, label=label)
    axes[2].axhline(0.90, color="0.5", linestyle=":")
    axes[2].set(title="C. Refit coverage and width", xlabel="Mean interval width", ylabel="CATE coverage", ylim=(0, 1.02))
    axes[2].legend(fontsize=7, loc="lower right")

    baseline = [row for row in results["runs"] if row["case"] == "reference"]
    fixed_grid = [item["penalty"] for item in baseline[0]["fixed_penalties"]]
    means = [1_000 * np.mean([row["fixed_penalties"][i]["value"] for row in baseline]) for i in range(len(fixed_grid))]
    axes[3].plot(fixed_grid, means, "o-", color=COLORS["penalized"])
    axes[3].set(title="D. Fixed penalty sensitivity", xlabel="Spread penalty", ylabel="Mean true outcomes per 1,000")

    keys = ("reference", "observational", "strong_observed_confounding", "weak_overlap", "hidden_confounding")
    labels = ("Randomized", "Observational", "Stronger confounding", "Weak overlap", "Hidden confounding")
    paired = [cases[key]["paired"] for key in keys]
    means = np.array([row["mean"] for row in paired]) * 1_000
    lower = np.array([row["lower"] for row in paired]) * 1_000
    upper = np.array([row["upper"] for row in paired]) * 1_000
    axes[4].errorbar(means, np.arange(len(labels)), xerr=[means - lower, upper - means],
                     fmt="o", capsize=3, color=COLORS["point"])
    axes[4].axvline(0, color="0.4", linestyle=":")
    axes[4].set(title="E. Confounding and overlap", xlabel="Tuned minus point outcomes per 1,000",
                yticks=np.arange(len(labels)), yticklabels=labels)
    axes[4].invert_yaxis()

    segment = [row for row in results["runs"] if row["case"] == "rare_high_benefit"]
    denominator = sum(row["segment"]["test_rows"] for row in segment)
    names = (*COLORS, "oracle")
    shares = [sum(row["policies"][name]["segment_treated"] for row in segment) / denominator for name in names]
    axes[5].bar([LABELS.get(name, "Oracle") for name in names], shares,
                color=[COLORS.get(name, "#646464") for name in names])
    axes[5].set(title="F. High-benefit rare segment", ylabel="Share of segment treated", ylim=(0, 1.07))
    axes[5].tick_params(axis="x", labelrotation=15)
    for ax in axes:
        ax.grid(alpha=0.18)
    fig.suptitle("Exploratory budgeted policy sensitivity", fontsize=15)
    fig.savefig(path, metadata=PDF_METADATA)


def save_ablation_table(results: dict, path: Path) -> None:
    cols = ["case", "factor", "replicates", "paired_per_1000", "lower_per_1000", "upper_per_1000",
            "equal_count_delta_per_1000", "point_regret_per_1000", "penalized_regret_per_1000", "mean_point_treated",
            "mean_penalized_treated", "coverage", "width", "weak_overlap_fraction"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=cols)
        writer.writeheader()
        for row in results["cases"]:
            paired = row["paired"]
            point, penalized = row["policies"]["point"], row["policies"]["penalized"]
            matched = row["mean_equal_count_delta"]
            writer.writerow({
                "case": row["case"], "factor": row["factor"], "replicates": paired["replicates"],
                "paired_per_1000": 1_000 * paired["mean"], "lower_per_1000": 1_000 * paired["lower"],
                "upper_per_1000": 1_000 * paired["upper"],
                "equal_count_delta_per_1000": None if matched is None else 1_000 * matched,
                "point_regret_per_1000": 1_000 * point["mean_regret"],
                "penalized_regret_per_1000": 1_000 * penalized["mean_regret"],
                "mean_point_treated": point["mean_treated"], "mean_penalized_treated": penalized["mean_treated"],
                "coverage": row["coverage"], "width": row["width"], "weak_overlap_fraction": row["weak_overlap_fraction"],
            })


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render saved exploratory results and the ablation table")
    parser.add_argument("--results", type=Path, default=Path("artifacts/m10/exploratory/results.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/m10/figures"))
    args = parser.parse_args(argv)
    results = json.loads(args.results.read_text())
    if results["study"] != "exploratory":
        parser.error("The figure suite requires a completed exploratory run")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = next(row["diagnostics"] for row in results["runs"] if "diagnostics" in row)
    save_diagnostics(data, args.output_dir / "diagnostics.pdf")
    save_sensitivity(results, args.output_dir / "policy-sensitivity.pdf")
    save_ablation_table(results, args.output_dir / "ablation.csv")
    print(args.output_dir)


if __name__ == "__main__":
    main()
