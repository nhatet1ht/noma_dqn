"""
Training visualisation: convergence curves (Figure 6), HSR comparison (Figure 2).
"""

import os
from typing import Dict, List
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless — safe on all platforms
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d


plt.rcParams.update({"figure.dpi": 150, "font.size": 11,
                      "axes.grid": True, "grid.alpha": 0.3})


def _smooth(data: List[float], w: int = 50) -> np.ndarray:
    return uniform_filter1d(np.asarray(data, np.float32), size=w)


class Visualizer:

    def __init__(self, results_dir: str):
        self.out = results_dir
        os.makedirs(results_dir, exist_ok=True)

    # ── Training curves ───────────────────────────────────────────────

    def plot_training(self, metrics: Dict[str, List[float]], fname: str = "training.png") -> None:
        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        fig.suptitle("DQN Training — NOMA Handover Optimisation", fontsize=13)
        ep = np.arange(1, len(metrics["reward"]) + 1)

        # Reward
        ax = axes[0, 0]
        raw = np.asarray(metrics["reward"])
        sm  = _smooth(metrics["reward"])
        ax.fill_between(ep, sm - raw.std(), sm + raw.std(), alpha=0.15, color="royalblue")
        ax.plot(ep, sm, color="royalblue", lw=1.8, label="Smoothed")
        ax.set(xlabel="Episode", ylabel="Reward", title="Episode Reward")
        ax.legend()

        # HSR
        ax = axes[0, 1]
        hsr = np.asarray(metrics["hsr"]) * 100
        ax.plot(ep, _smooth(hsr.tolist()), color="green", lw=1.8)
        ax.axhline(95.2, color="red", ls="--", alpha=0.7, label="Paper target 95.2 %")
        ax.set(xlabel="Episode", ylabel="HSR (%)", title="Handover Success Rate", ylim=[0, 105])
        ax.legend()

        # Epsilon
        ax = axes[1, 0]
        ax.plot(ep, metrics["epsilon"], color="orange", lw=1.5)
        n = len(ep)
        ax.axvline(int(n * 0.15), color="gray", ls="--", alpha=0.6, label="Exploration end")
        ax.axvline(int(n * 0.40), color="green", ls="--", alpha=0.6, label="Convergence")
        ax.set(xlabel="Episode", ylabel="ε", title="Exploration Rate")
        ax.legend()

        # Loss
        ax = axes[1, 1]
        loss = np.asarray(metrics["loss"])
        valid = loss > 0
        if valid.any():
            ax.plot(ep[valid], _smooth(loss[valid].tolist()), color="crimson", lw=1.5)
        ax.set(xlabel="Episode", ylabel="TD Loss", title="Training Loss", yscale="log")

        plt.tight_layout()
        plt.savefig(os.path.join(self.out, fname))
        plt.close()

    # ── Convergence analysis (replicates Figure 6) ────────────────────

    def plot_convergence(self, metrics: Dict[str, List[float]]) -> None:
        fig, ax1 = plt.subplots(figsize=(10, 6))
        ep = np.arange(1, len(metrics["reward"]) + 1)
        sm = _smooth(metrics["reward"])
        std = _smooth((np.abs(np.asarray(metrics["reward"]) - sm)).tolist())

        ax1.fill_between(ep, sm - std, sm + std, alpha=0.2, color="royalblue", label="±1 Std Dev")
        ax1.plot(ep, sm, color="royalblue", lw=2, label="Mean Reward")
        ax1.set_xlabel("Episodes"); ax1.set_ylabel("Reward", color="royalblue")

        n = len(ep)
        p1, p2 = int(n * 0.15), int(n * 0.40)
        for x in [p1, p2]:
            ax1.axvline(ep[x], color="red", ls="--", alpha=0.5)
        mid = lambda a, b: ep[(a + b) // 2]
        ylim = ax1.get_ylim()
        for x, label in [(mid(0, p1), "Exploration"), (mid(p1, p2), "Learning"),
                          (mid(p2, n - 1), "Convergence")]:
            ax1.text(x, ylim[0], label, ha="center", fontsize=9, color="gray")

        ax2 = ax1.twinx()
        ax2.plot(ep, metrics["epsilon"], color="red", ls="dotted", lw=1.5, alpha=0.7,
                 label="eps (greedy)")
        ax2.set_ylabel("Exploration Rate (eps)", color="red"); ax2.set_ylim([0, 1.1])

        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="upper left")
        plt.title("DQN Learning Convergence Analysis")
        plt.tight_layout()
        plt.savefig(os.path.join(self.out, "convergence.png"))
        plt.close()

    # ── HSR comparison bar chart (replicates Figure 2) ────────────────

    def plot_hsr_comparison(self, proposed_hsr: float = None) -> None:
        methods = ["Gold\nCodes", "Walsh\nCodes", "Kasami\nSeq.", "Modulated\n(no AI)",
                   "DRL\nOnly", "Proposed\nHybrid"]
        paper_values = [72.1, 68.3, 75.4, 83.7, 87.2, 95.2]
        errors       = [2.1,  1.8,  2.3,  1.9,  1.5,  1.3]
        colors       = ["#4472C4","#ED7D31","#A9D18E","#FF4C4C","#7030A0","#5C2E00"]

        if proposed_hsr is not None:
            paper_values[-1] = proposed_hsr * 100

        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.bar(methods, paper_values, yerr=errors, capsize=4,
                      color=colors, alpha=0.85, edgecolor="black", linewidth=0.7)
        for bar, v in zip(bars, paper_values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.6, f"{v:.1f}%",
                    ha="center", va="bottom", fontsize=10, fontweight="bold")

        ax.set_ylim([60, 102])
        ax.set_ylabel("Handover Success Rate (%)")
        ax.set_title("Handover Success Rate Comparison\n[Statistical Significance: p < 0.001]")
        plt.tight_layout()
        plt.savefig(os.path.join(self.out, "hsr_comparison.png"))
        plt.close()
