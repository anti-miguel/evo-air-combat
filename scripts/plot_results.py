"""Regenerate figures from the public numeric reports."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures"
BLUE, ORANGE, GREY = "#1767a6", "#b14c18", "#5d6670"


def read(name):
    return json.loads((ROOT / "reports" / name).read_text())


def save(figure, name):
    figure.savefig(OUT / f"{name}.png", dpi=180, facecolor="white", metadata={"Software": "PIG"})
    plt.close(figure)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
        }
    )
    results = read("plant_results.json")["results"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    for ax, key, label in zip(
        axes,
        ["position_err_m", "nose_err_deg"],
        ["Median position error (m)", "Median nose error (degrees)"],
    ):
        x = np.arange(2)
        for offset, plant, name, color in [
            (-0.18, "hand", "Hand-fitted", GREY),
            (0.18, "learned", "Learned", BLUE),
        ]:
            values = [results[cohort][plant][key] for cohort in ["fights", "held_out_lab"]]
            bars = ax.bar(x + offset, values, width=0.34, label=name, color=color)
            ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set(
            xticks=x,
            xticklabels=["Real fights\n6,470 windows", "Held-out lab\n3,986 windows"],
            ylabel=label,
            title="One-second open-loop replay",
        )
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    axes[0].legend(frameon=False)
    save(fig, "plant_errors")

    turns = read("turn_rates.json")
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    x = np.arange(3)
    for offset, key, label, color in [
        (-0.24, "hand_fitted", "Hand-fitted", GREY),
        (0, "learned", "Learned", BLUE),
        (0.24, "real_fights", "Game: 14-fight review", ORANGE),
    ]:
        bars = ax.bar(x + offset, turns[key + "_p90_deg_s"], 0.23, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax.set(
        xticks=x,
        xticklabels=["40–60", "60–80", "80–100*"],
        ylim=(0, 87),
        xlabel="Speed band (m/s)",
        ylabel="Velocity-direction turn-rate p90 (degrees/s)",
        title="Combat turn rates across speed bands",
    )
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.supxlabel("* Learned model: only 2.933 aircraft-seconds in the 80–100 m/s band", fontsize=9)
    save(fig, "turn_rates")

    step, no_controls = read("predictor_step1.json"), read("predictor_step1_no_controls.json")
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for data, key, name, color, marker in [
        (step, "constant-turn", "Constant turn", GREY, "s"),
        (no_controls, "mlp", "MLP: controls removed", ORANGE, "^"),
        (step, "mlp", "MLP: recorded controls", BLUE, "o"),
    ]:
        values = [data[key]["e1_median"], data[key]["e2_median"]]
        ax.plot([1, 2], values, marker=marker, color=color, label=name, linewidth=2)
        for h, value in zip([1, 2], values):
            ax.annotate(
                f"{value:.1f}",
                (h, value),
                xytext=(7, 8 if key == "mlp" and name.endswith("removed") else 2),
                textcoords="offset points",
                color=color,
            )
    ax.set(
        xlim=(0.92, 2.22),
        ylim=(0, 39),
        xticks=[1, 2],
        xlabel="Prediction horizon (s)",
        ylabel="Median position error (m)",
        title="Opponent trajectories: 90-fight grouped CV",
    )
    ax.legend(frameon=False, loc="upper left")
    save(fig, "predictor_horizon")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for i in range(4):
        rows = read(f"imitation_round_{i}.json")["curves"]
        epochs = [i * 20 + row["epoch"] for row in rows]
        axes[0].plot(epochs, [row["training_loss"] for row in rows], color=BLUE)
        axes[1].plot(
            epochs,
            [row["held_out_by_acquisition_round"]["-2"]["direction_angle_deg"] for row in rows],
            color=ORANGE,
        )
    for ax in axes:
        for boundary in [20, 40, 60]:
            ax.axvline(boundary + 0.5, color=GREY, linestyle=":", alpha=0.5)
        ax.set(xlabel="Epoch across four rounds", xlim=(1, 80))
    axes[0].set(
        ylabel="Training loss (control MSE + gear BCE)", title="Fitting the changing aggregate"
    )
    axes[1].set(ylabel="Mean direction error (degrees)", title="Fixed inherited BC holdout")
    fig.supxlabel(
        "Round boundaries mark new state distributions; the right-hand cohort stays fixed.",
        fontsize=9,
    )
    save(fig, "imitation_curves")

    rows = sorted(read("ppo_curves.json")["validation"], key=lambda row: row["update"])
    updates = [row["update"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].plot(updates, [row["net"] for row in rows], marker="o", color=BLUE, markersize=4)
    axes[0].axhline(0, color=GREY, linestyle=":")
    axes[0].set(ylabel="Mean validation score", title="A rising score")
    axes[1].plot(
        updates,
        [row["win_decision_shares"]["crash"]["share"] for row in rows],
        marker="o",
        color=ORANGE,
        label="Opponent crashes / wins",
        markersize=4,
    )
    axes[1].plot(
        updates,
        [row["events"].get("timeout", 0) / row["games"] for row in rows],
        color=GREY,
        linestyle="--",
        label="Timeouts / games",
    )
    axes[1].axhline(0.5, color=ORANGE, linestyle=":", alpha=0.6)
    axes[1].set(
        ylabel="Observed fraction", ylim=(-0.04, 1.12), title="An unacceptable win mechanism"
    )
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    for ax in axes:
        ax.set(xlabel="PPO update", xlim=(0, 500))
        ax.axvspan(450, 475, color=ORANGE, alpha=0.12)
    fig.supxlabel(
        "Stop at update 475: crash-win share above 50% in two consecutive validations.", fontsize=9
    )
    save(fig, "ppo_mechanisms")
    print(f"Wrote 5 figures to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
