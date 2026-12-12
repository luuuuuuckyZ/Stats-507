from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

FOLDER = Path(__file__).resolve().parent


def plot_experiment(specifications, x_column, x_label, filename):
    missing = [name for name, *_ in specifications if not (FOLDER / name).is_file()]
    if missing:
        print(f"Skipped {filename}. Missing: {', '.join(missing)}")
        return

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.1), layout="constrained")
    for ax, (name, title, ylabel, tree, mlp) in zip(axes, specifications):
        data = pd.read_csv(FOLDER / name)
        means = data.groupby(x_column)[[tree, mlp]].mean()
        ax.axhline(0, color="0.5", linewidth=0.8)
        for column, label, color, marker in (
            (tree, "Gradient boosting", "#0072B2", "o"),
            (mlp, "MLP", "#D55E00", "s"),
        ):
            ax.scatter(data[x_column], data[column], s=14, color=color, alpha=0.26)
            ax.plot(means.index, means[column], color=color, marker=marker, label=label)
        ax.set(title=title, xlabel=x_label, ylabel=ylabel, xticks=means.index)
        ax.spines[["right", "top"]].set_visible(False)

    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(FOLDER / filename, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {filename}")


if __name__ == "__main__":
    plot_experiment([
        ("credit_rq1_results.csv", "(a) Credit", "Test AUC decrease", "tree_drop", "mlp_drop"),
        ("house_sales_rq1_results.csv", "(b) House sales", "Test log-RMSE increase",
         "tree_increase", "mlp_increase"),
    ], "n_noise", "Number of irrelevant features", "rq1_irrelevant_features.pdf")

    plot_experiment([
        ("credit_rq2_results.csv", "(a) Credit", "Test AUC decrease",
         "tree_degradation", "mlp_degradation"),
        ("house_sales_rq2_results.csv", "(b) House sales", "Test log-RMSE increase",
         "tree_degradation", "mlp_degradation"),
    ], "noise_level", "Measurement noise multiplier", "rq2_measurement_noise.pdf")
