"""Regenerate publication figures from committed experiment JSON."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def load(run, file):
    return json.loads((ROOT / "experiments" / run / file).read_text())


def main():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for seed, run in [(42, "native_gated"), (123, "replication")]:
        for opponent, style in [("initial", "-"), ("rollout", "--")]:
            rows = [
                r
                for r in load(run, "evaluation.json")["results"]
                if r["opponent"] == opponent
            ]
            axes[0].plot(
                [r["budget"] for r in rows],
                [100 * r["score"] for r in rows],
                style,
                marker="o",
                label=f"Seed {seed} vs {opponent}",
            )
        metrics = load(run, "metrics.json")
        axes[1].plot(
            [r["iteration"] for r in metrics],
            [r["loss"] for r in metrics],
            label=f"Seed {seed}",
        )
    axes[0].axhline(50, color="gray", linewidth=1)
    axes[0].set(
        xlabel="Simulations per move",
        ylabel="Score (%)",
        ylim=(0, 100),
        title="Paired-opening evaluation",
    )
    axes[1].set(
        xlabel="Training iteration",
        ylabel="Policy + value loss",
        title="Self-play training",
    )
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.savefig(ROOT / "docs" / "results.svg", metadata={"Date": None})


if __name__ == "__main__":
    main()
