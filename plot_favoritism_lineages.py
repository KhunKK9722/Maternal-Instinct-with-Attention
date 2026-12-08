"""Plot paired no-bias and favoritism pedigree lineages."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit(f"matplotlib required: {exc}") from exc


CONDITION_STYLE = {
    "no_bias": ("#1565c0", "No bias"),
    "favoritism": ("#ef6c00", "Favoritism"),
}
PATH_STYLE = {
    "left": ("-", "leftmost"),
    "right": ("--", "rightmost"),
}


def _node_id_for_path(generation: int, path: str) -> int:
    if path == "left":
        return (1 << generation) - 1
    return (1 << (generation + 1)) - 2


def _condition_label(condition: str, favoritism: float) -> str:
    _, label = CONDITION_STYLE[condition]
    if condition == "favoritism":
        return f"{label} (f={favoritism:+.2f})"
    return f"{label} (f=0)"


def plot_lineages(csv_path: str, out_path: str | None = None, dpi: int = 150) -> str:
    data = pd.read_csv(csv_path)
    required = {
        "row_type",
        "condition",
        "generation",
        "node_id",
        "favoritism",
        "care_protect_weight_mean",
        "c0_survived",
        "c1_survived",
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise SystemExit(f"CSV is missing required columns: {', '.join(missing)}")

    family_rows = data[data["row_type"] == "family"].copy()
    generation_rows = data[data["row_type"] == "generation"].copy()
    if family_rows.empty or generation_rows.empty:
        raise SystemExit("CSV contains no family and generation rows to plot")

    family_rows["generation"] = pd.to_numeric(family_rows["generation"], errors="coerce")
    family_rows["node_id"] = pd.to_numeric(family_rows["node_id"], errors="coerce")
    generation_rows["generation"] = pd.to_numeric(
        generation_rows["generation"], errors="coerce"
    )
    generation_rows["population_after"] = pd.to_numeric(
        generation_rows["population_after"], errors="coerce"
    )
    family_rows["care_protect_weight_mean"] = pd.to_numeric(
        family_rows["care_protect_weight_mean"], errors="coerce"
    )

    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
    conditions = ("no_bias", "favoritism")

    for condition in conditions:
        condition_rows = family_rows[family_rows["condition"] == condition]
        if condition_rows.empty:
            continue
        favoritism = float(condition_rows["favoritism"].iloc[0])
        color, _ = CONDITION_STYLE[condition]
        condition_label = _condition_label(condition, favoritism)

        for path in ("left", "right"):
            path_generations = sorted(
                int(value)
                for value in condition_rows["generation"].dropna().unique()
            )
            path_rows = []
            for generation in path_generations:
                node_id = _node_id_for_path(generation, path)
                matches = condition_rows[
                    (condition_rows["generation"] == generation)
                    & (condition_rows["node_id"] == node_id)
                ]
                if not matches.empty:
                    path_rows.append(matches.iloc[0])
            if not path_rows:
                continue

            generations = [int(row["generation"]) for row in path_rows]
            gene_values = [
                float(row["care_protect_weight_mean"]) for row in path_rows
            ]
            child_index = 0 if path == "left" else 1
            survival_values = [
                float(row[f"c{child_index}_survived"]) for row in path_rows
            ]
            linestyle, path_label = PATH_STYLE[path]
            label = f"{condition_label}, {path_label}"

            axes[0].plot(
                generations,
                gene_values,
                color=color,
                linestyle=linestyle,
                marker="o",
                markersize=3,
                label=label,
            )
            axes[1].plot(
                generations,
                survival_values,
                color=color,
                linestyle=linestyle,
                marker="o",
                markersize=3,
                label=label,
            )

    for condition in conditions:
        condition_rows = generation_rows[generation_rows["condition"] == condition]
        if condition_rows.empty:
            continue
        favoritism = float(condition_rows["favoritism"].iloc[0])
        color, _ = CONDITION_STYLE[condition]
        label = _condition_label(condition, favoritism)
        condition_rows = condition_rows.sort_values("generation")

        axes[2].plot(
            condition_rows["generation"],
            condition_rows["population_after"],
            color=color,
            marker="o",
            markersize=3,
            label=label,
        )

        if "care_c0_share" in condition_rows.columns:
            care_share = pd.to_numeric(
                condition_rows["care_c0_share"], errors="coerce"
            )
            axes[3].plot(
                condition_rows["generation"],
                care_share,
                color=color,
                marker="o",
                markersize=3,
                label=label,
            )

    axes[0].set_ylabel("Mean Care/Protect\nmotivation weights")
    axes[0].set_title("Maternal-behavior genome along extreme ancestry paths")
    axes[1].set_ylabel("Successor survived")
    axes[1].set_yticks([0, 1], labels=["No", "Yes"])
    axes[1].set_title("Survival of the child continuing each path")
    axes[2].set_ylabel("Surviving mothers")
    axes[2].set_title("Population size after each generation")
    axes[3].set_ylabel("C0 share of completed\ncare actions")
    axes[3].set_ylim(-0.05, 1.05)
    axes[3].set_title("Completed care allocation across all families")
    axes[3].set_xlabel("Generation")

    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)

    fig.suptitle(
        "Favoritism vs no bias: leftmost and rightmost lineages",
        fontsize=13,
    )
    fig.tight_layout()

    if out_path is None:
        out_path = str(Path(csv_path).with_name("lineage_comparison.png"))
    else:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="lineage_population.csv from the paired runner")
    parser.add_argument("--out", "-o", default=None, help="Output PNG path")
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()

    if not os.path.isfile(args.csv):
        parser.error(f"CSV file not found: {args.csv}")
    output = plot_lineages(args.csv, out_path=args.out, dpi=args.dpi)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
