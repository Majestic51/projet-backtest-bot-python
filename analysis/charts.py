"""
Visualisations matplotlib pour les analyses WFA et Monte Carlo.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from .config import (
    CHART_DISTRIBUTION_BINS,
    CHART_MC_DISTRIBUTION_BINS,
    CHART_PF_DISPLAY_CAP,
)
from .monte_carlo import MCResult
from .walk_forward import WFAResult

# Style global
plt.style.use("seaborn-v0_8-darkgrid")
COLORS = {
    "green": "#2ecc71",
    "red": "#e74c3c",
    "blue": "#3498db",
    "orange": "#f39c12",
    "purple": "#9b59b6",
    "dark": "#2c3e50",
    "light_green": "#2ecc7140",
    "light_blue": "#3498db30",
}


def plot_original_equity_curve(
    equity_curve: np.ndarray,
    dates: np.ndarray | None = None,
    title: str = "Equity Curve — DynamicATR Grid EA v2",
) -> plt.Figure:
    """Courbe d'equity réelle avec marquage du peak et du max drawdown."""
    fig, ax = plt.subplots(figsize=(12, 5))

    x = dates if dates is not None else np.arange(len(equity_curve))
    ax.plot(x, equity_curve, color=COLORS["blue"], linewidth=1.5, label="Equity")

    # Peak et max drawdown
    peak = np.maximum.accumulate(equity_curve)
    ax.plot(x, peak, color=COLORS["green"], linewidth=0.8, alpha=0.5, linestyle="--", label="Peak")

    # Zone de drawdown
    ax.fill_between(x, equity_curve, peak, alpha=0.15, color=COLORS["red"], label="Drawdown")

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel("Equity (€)", fontsize=11)
    if dates is not None:
        ax.set_xlabel("Date", fontsize=11)
    else:
        ax.set_xlabel("Trade #", fontsize=11)
    ax.legend(fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("€%.0f"))
    fig.tight_layout()
    return fig


def plot_monte_carlo_fan(
    mc_result: MCResult,
    title: str = "Monte Carlo Simulation",
) -> plt.Figure:
    """Fan chart avec bandes de percentiles et courbe originale."""
    fig, ax = plt.subplots(figsize=(12, 6))
    curves = mc_result.equity_percentile_curves
    x = np.arange(1, mc_result.n_trades + 1)

    # Bandes
    ax.fill_between(x, curves[5], curves[95], alpha=0.12, color=COLORS["blue"], label="P5–P95")
    ax.fill_between(x, curves[25], curves[75], alpha=0.25, color=COLORS["blue"], label="P25–P75")

    # Médiane
    ax.plot(x, curves[50], color=COLORS["blue"], linewidth=1.5, label="Médiane (P50)")

    # Courbe originale
    ax.plot(x, mc_result.original_equity_curve, color=COLORS["orange"], linewidth=1.8, linestyle="--", label="Séquence réelle")

    # Ligne balance initiale
    ax.axhline(y=mc_result.initial_balance, color=COLORS["dark"], linewidth=0.8, linestyle=":", alpha=0.5)

    # Annotations
    ax.annotate(
        f"P(profit) = {mc_result.probability_of_profit:.1f}%\n"
        f"P(ruine) = {mc_result.probability_of_ruin:.1f}%",
        xy=(0.02, 0.95),
        xycoords="axes fraction",
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.8),
    )

    ax.set_title(f"{title} ({mc_result.n_simulations:,} runs)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Trade #", fontsize=11)
    ax.set_ylabel("Equity (€)", fontsize=11)
    ax.legend(fontsize=9, loc="lower right")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("€%.0f"))
    fig.tight_layout()
    return fig


def plot_monte_carlo_distribution(
    mc_result: MCResult,
    title: str = "Distribution des Equity Finales",
) -> plt.Figure:
    """Histogramme des equity finales avec percentiles."""
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        mc_result.all_final_equities,
        bins=CHART_MC_DISTRIBUTION_BINS,
        color=COLORS["blue"],
        alpha=0.7,
        edgecolor="white",
        linewidth=0.3,
    )

    # Lignes de percentiles
    for pct, val, style in [
        (5, mc_result.p5_equity, "--"),
        (25, mc_result.p25_equity, ":"),
        (50, mc_result.p50_equity, "-"),
        (75, mc_result.p75_equity, ":"),
        (95, mc_result.p95_equity, "--"),
    ]:
        ax.axvline(x=val, color=COLORS["orange"], linestyle=style, linewidth=1.2)
        ax.annotate(
            f"P{pct}\n€{val:,.0f}",
            xy=(val, ax.get_ylim()[1] * 0.85),
            fontsize=8,
            ha="center",
            color=COLORS["dark"],
        )

    # Ligne breakeven
    ax.axvline(
        x=mc_result.initial_balance,
        color=COLORS["red"],
        linewidth=1.5,
        linestyle="-",
        label=f"Breakeven (€{mc_result.initial_balance:,.0f})",
    )

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Equity finale (€)", fontsize=11)
    ax.set_ylabel("Fréquence", fontsize=11)
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_wfa_bars(
    wfa_result: WFAResult,
    title: str = "Walk-Forward Analysis — Profit par fenêtre",
) -> plt.Figure:
    """Barres de profit net par fenêtre avec profit factor en overlay."""
    if not wfa_result.windows:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "Pas de données", ha="center", va="center", fontsize=14)
        return fig

    fig, ax1 = plt.subplots(figsize=(14, 5))

    labels = [
        f"{w.start_date.strftime('%b %y')}\n{w.end_date.strftime('%b %y')}"
        for w in wfa_result.windows
    ]
    profits = [w.net_profit for w in wfa_result.windows]
    pf_values = [
        min(w.profit_factor, CHART_PF_DISPLAY_CAP) for w in wfa_result.windows
    ]
    colors = [COLORS["green"] if p > 0 else COLORS["red"] for p in profits]

    x = np.arange(len(labels))
    bars = ax1.bar(x, profits, color=colors, alpha=0.8, width=0.6)
    ax1.set_ylabel("Profit net (€)", fontsize=11, color=COLORS["dark"])
    ax1.axhline(y=0, color=COLORS["dark"], linewidth=0.8)

    # Axe secondaire : Profit Factor
    ax2 = ax1.twinx()
    ax2.plot(x, pf_values, color=COLORS["purple"], marker="o", markersize=5, linewidth=1.5, label="Profit Factor")
    ax2.axhline(y=1.0, color=COLORS["red"], linewidth=0.8, linestyle="--", alpha=0.5)
    ax2.set_ylabel("Profit Factor", fontsize=11, color=COLORS["purple"])

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7, rotation=0)
    ax1.set_title(title, fontsize=14, fontweight="bold")

    # Score de consistance
    ax1.annotate(
        f"Consistance : {wfa_result.consistency_score:.0f}%\n"
        f"Évaluation : {wfa_result.overall_assessment}",
        xy=(0.98, 0.95),
        xycoords="axes fraction",
        fontsize=10,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.8),
    )

    ax2.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    return fig


def plot_trade_distribution(
    pnl: np.ndarray,
    title: str = "Distribution des P/L par cycle",
) -> plt.Figure:
    """Histogramme de la distribution des P/L."""
    fig, ax = plt.subplots(figsize=(10, 5))

    gains = pnl[pnl >= 0]
    losses = pnl[pnl < 0]

    bins = np.linspace(pnl.min(), pnl.max(), CHART_DISTRIBUTION_BINS)
    ax.hist(gains, bins=bins, color=COLORS["green"], alpha=0.7, label=f"Gains ({len(gains)})")
    ax.hist(losses, bins=bins, color=COLORS["red"], alpha=0.7, label=f"Pertes ({len(losses)})")

    ax.axvline(x=0, color=COLORS["dark"], linewidth=1, linestyle="-")
    ax.axvline(x=pnl.mean(), color=COLORS["orange"], linewidth=1.2, linestyle="--", label=f"Moyenne: €{pnl.mean():.2f}")

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("P/L (€)", fontsize=11)
    ax.set_ylabel("Fréquence", fontsize=11)
    ax.legend(fontsize=9)

    # Stats
    stats_text = (
        f"Moyenne: €{pnl.mean():.2f}\n"
        f"Médiane: €{np.median(pnl):.2f}\n"
        f"Écart-type: €{pnl.std():.2f}"
    )
    ax.annotate(
        stats_text,
        xy=(0.98, 0.95),
        xycoords="axes fraction",
        fontsize=9,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8),
    )

    fig.tight_layout()
    return fig


def plot_per_pair_comparison(
    pair_metrics: dict[str, dict[str, float | int]],
    title: str = "Comparaison par paire",
) -> plt.Figure:
    """Barres groupées comparant les paires sur 4 métriques clés.

    Args:
        pair_metrics: dict de la forme {
            "EURGBP": {"net_profit": ..., "profit_factor": ..., "win_rate": ..., "n_cycles": ...},
            ...
        }
    """
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    pairs = list(pair_metrics.keys())
    x = np.arange(len(pairs))
    bar_colors = [COLORS["blue"], COLORS["green"], COLORS["purple"]][:len(pairs)]

    metric_keys = [
        ("net_profit", "Profit net (€)", "€%.0f"),
        ("profit_factor", "Profit Factor", "%.2f"),
        ("win_rate", "Win Rate (%)", "%.1f%%"),
        ("n_cycles", "Nb cycles", "%d"),
    ]

    for ax, (key, label, fmt) in zip(axes, metric_keys):
        values = [pair_metrics[p].get(key, 0) for p in pairs]
        ax.bar(x, values, color=bar_colors, alpha=0.85, width=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(pairs, fontsize=9)
        ax.set_title(label, fontsize=11, fontweight="bold")
        for i, v in enumerate(values):
            ax.annotate(fmt % v, xy=(i, v), ha="center", va="bottom", fontsize=8)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


def show_all() -> None:
    """Affiche toutes les figures ouvertes."""
    plt.show()
