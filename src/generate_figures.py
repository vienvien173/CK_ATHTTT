
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "figure.figsize": (10, 6),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
})

METRICS = ["accuracy", "precision", "recall", "f1", "fpr"]


def load_csv(filename):
    df = pd.read_csv(RESULTS / filename)
    df.columns = df.columns.str.strip().str.lower()
    return df


def save_figure(ax, filename, title, ylabel="Percentage (%)"):
    ax.set_title(title, fontweight="bold", pad=15)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    if ylabel == "Percentage (%)":
        ax.set_ylim(0, 110)

    fig = ax.get_figure()
    fig.tight_layout()

    path = FIGURES / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {path.name}")


def percentage(df):
    df = df.copy()

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

        if df[col].abs().max() <= 1.000001:
            df[col] *= 100

    return df


# 1. Baseline results
baseline = load_csv("results.csv")

for feature in baseline["features"].unique():
    data = baseline[baseline["features"] == feature]

    for metric in ["accuracy", "f1", "fpr"]:
        table = data.pivot_table(
            index="model",
            columns="scenario",
            values=metric
        )

        ax = percentage(table).plot.bar()

        save_figure(
            ax,
            f"baseline_{feature}_{metric}.png",
            f"{feature.title()} - {metric.upper()}"
        )


# 2. Hybrid reproduction and modification
hybrid = load_csv("hybrid_results_all.csv")

if {"scenario", "model", "variant"}.issubset(hybrid.columns):

    for scenario in hybrid["scenario"].unique():
        data = hybrid[hybrid["scenario"] == scenario]

        for metric in ["accuracy", "f1", "fpr_natural"]:

            if metric not in data.columns:
                continue

            table = data.pivot_table(
                index="model",
                columns="variant",
                values=metric
            )

            ax = percentage(table).plot.bar()

            save_figure(
                ax,
                f"hybrid_{scenario}_{metric}.png",
                f"Hybrid {scenario.title()} - {metric.upper()}"
            )
else:
    print("Check hybrid CSV columns:", hybrid.columns.tolist())


# 3. Fine-tuning and cross-dataset comparison
def compare_results(filename, output, title):
    data = load_csv(filename)

    metrics = [m for m in METRICS if m in data.columns]

    if not metrics:
        print(f"No metrics found in {filename}")
        return

    candidates = [
        "experiment", "model", "dataset",
        "test_dataset", "method", "name",
        "scenario", "variant"
    ]

    label_col = next(
        (
            c for c in candidates
            if c in data.columns
            and data[c].nunique() == len(data)
        ),
        None
    )

    if label_col:
        data = data.set_index(label_col)
    else:
        data.index = [
            f"Experiment {i + 1}"
            for i in range(len(data))
        ]

    table = percentage(data[metrics]).T

    ax = table.plot.bar()

    save_figure(ax, output, title)


compare_results(
    "fine_tuning_results.csv",
    "fine_tuning_comparison.png",
    "Random Forest - Fine-tuning"
)

compare_results(
    "cross_dataset_results.csv",
    "cross_dataset_comparison.png",
    "Cross-dataset Evaluation"
)


# 4. Cross-dataset confusion matrices
cross = load_csv("cross_dataset_results.csv")

if {"tn", "fp", "fn", "tp"}.issubset(cross.columns):

    for i, row in cross.iterrows():

        matrix = [
            [row["tn"], row["fp"]],
            [row["fn"], row["tp"]]
        ]

        fig, ax = plt.subplots(figsize=(6, 5))

        image = ax.imshow(matrix, cmap="Blues")
        fig.colorbar(image, ax=ax)

        ax.set_xticks([0, 1], ["Benign", "Attack"])
        ax.set_yticks([0, 1], ["Benign", "Attack"])

        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Actual label")

        name = str(
            row.get(
                "dataset",
                row.get("test_dataset", f"Experiment {i + 1}")
            )
        )

        ax.set_title(f"Confusion Matrix - {name}")

        maximum = max(max(r) for r in matrix)

        for r in range(2):
            for c in range(2):
                value = matrix[r][c]

                ax.text(
                    c, r, f"{int(value):,}",
                    ha="center",
                    va="center",
                    fontsize=14,
                    color="white" if value > maximum / 2 else "black"
                )

        fig.tight_layout()

        path = FIGURES / f"cross_confusion_matrix_{i + 1}.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        print(f"Saved: {path.name}")


print("\n========== FIGURES DONE ==========")
print(f"Output folder: {FIGURES}")
