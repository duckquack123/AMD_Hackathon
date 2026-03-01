"""
NeuroShield AI — Visualization Utilities
==========================================
Helper functions that produce Matplotlib / Streamlit-compatible charts.
"""

from __future__ import annotations

from typing import Dict, List

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1.  Mastery vs Adversarial bar chart
# ---------------------------------------------------------------------------

def mastery_vs_adversarial_chart(
    concepts: List[str],
    cms_values: List[float],
    ars_values: List[float],
) -> plt.Figure:
    """
    Side-by-side bar chart comparing CMS and ARS per concept.
    """
    x = np.arange(len(concepts))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4))
    bars1 = ax.bar(x - width / 2, cms_values, width, label="Mastery (CMS)", color="#4CAF50")
    bars2 = ax.bar(x + width / 2, ars_values, width, label="Adversarial (ARS)", color="#FF5722")

    ax.set_ylabel("Score")
    ax.set_title("Mastery vs Adversarial Robustness")
    ax.set_xticks(x)
    ax.set_xticklabels(concepts, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.legend()
    ax.bar_label(bars1, fmt="%.2f", fontsize=8)
    ax.bar_label(bars2, fmt="%.2f", fontsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2.  Robustness score gauge / meter
# ---------------------------------------------------------------------------

def robustness_gauge(crs: float, concept_name: str = "") -> plt.Figure:
    """
    Semi-circular gauge chart showing CRS.
    """
    fig, ax = plt.subplots(figsize=(4, 2.5), subplot_kw={"projection": "polar"})

    # Map CRS 0→1 to angle π→0 (left to right sweep)
    theta = np.linspace(np.pi, 0, 300)
    radii = np.ones_like(theta)

    # Background arc (gray)
    ax.bar(theta, radii, width=np.pi / 300, color="#E0E0E0", edgecolor="none")

    # Filled arc
    fill_angle = np.pi * (1 - crs)  # how far to fill from left
    fill_theta = theta[theta >= fill_angle]
    color = "#4CAF50" if crs >= 0.7 else "#FF9800" if crs >= 0.4 else "#F44336"
    ax.bar(fill_theta, np.ones_like(fill_theta), width=np.pi / 300, color=color, edgecolor="none")

    ax.set_ylim(0, 1.5)
    ax.set_axis_off()
    title = f"CRS: {crs:.2f}"
    if concept_name:
        title = f"{concept_name}\n{title}"
    ax.set_title(title, va="bottom", fontsize=12, fontweight="bold", pad=10)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3.  Performance over time
# ---------------------------------------------------------------------------

def performance_over_time(history: List[dict]) -> plt.Figure:
    """
    Line chart of cumulative accuracy over answer events.

    Parameters
    ----------
    history : list of dict
        Each dict must have ``correct`` (bool) and ``adversarial`` (bool).
    """
    if not history:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No history yet", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        return fig

    normal = [h for h in history if not h.get("adversarial")]
    adv = [h for h in history if h.get("adversarial")]

    fig, ax = plt.subplots(figsize=(7, 3.5))

    for series, label, color in [
        (normal, "Normal", "#4CAF50"),
        (adv, "Adversarial", "#FF5722"),
    ]:
        if not series:
            continue
        cum_correct = np.cumsum([int(h["correct"]) for h in series])
        cum_total = np.arange(1, len(series) + 1)
        cum_acc = cum_correct / cum_total
        ax.plot(cum_total, cum_acc, marker="o", label=label, color=color, linewidth=2, markersize=5)

    ax.set_xlabel("Questions Answered")
    ax.set_ylabel("Cumulative Accuracy")
    ax.set_title("Performance Over Time")
    ax.set_ylim(-0.05, 1.1)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4.  Fragility summary table
# ---------------------------------------------------------------------------

def fragility_dataframe(results: List[dict]) -> pd.DataFrame:
    """
    Convert list of RobustnessResult dicts to a styled DataFrame.
    """
    if not results:
        return pd.DataFrame(columns=["Concept", "CMS", "ARS", "CRS", "Fragile?"])

    rows = []
    for r in results:
        rows.append({
            "Concept": r.get("concept", ""),
            "CMS": f"{r['CMS']:.2f}",
            "ARS": f"{r['ARS']:.2f}",
            "CRS": f"{r['CRS']:.2f}",
            "Fragile?": "⚠️ YES" if r.get("fragility_detected") else "✅ No",
        })
    return pd.DataFrame(rows)
