"""
DynamicATR Grid EA v2 — Toolkit d'Analyse
==========================================

Point d'entree CLI pour lancer Walk-Forward Analysis,
Monte Carlo Simulation, ou les deux.

Usage (backtest Python — recommande) :
    python -m analysis --backtest --all
    python -m analysis --backtest --all --pair EURGBP
    python -m analysis --backtest --all --from-date 2022-01-01 --to-date 2025-01-01
    python -m analysis --backtest --all --journal --journal-csv output/journal.csv

Usage (depuis MT5 live/demo) :
    python -m analysis --all

Usage (depuis un fichier backtest exporte) :
    python -m analysis --all --file backtest_report.xml
"""

import argparse
import logging
import os
import sys
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import EA_PARAMS, PAIRS
from .journal import TradeJournal
from .monte_carlo import MCResult, print_mc_report, run_monte_carlo
from .trade_parser import compute_cycle_pnl_series, group_deals_into_cycles
from .walk_forward import WFAResult, print_wfa_report, run_walk_forward_analysis
from . import charts, metrics


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure le logging pour le toolkit."""
    log_format = "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=log_format,
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("analysis")


def parse_args() -> argparse.Namespace:
    """Parse les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(
        description="DynamicATR Grid EA v2 — Toolkit d'Analyse",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Exemples:\n"
            "  python -m analysis --backtest --all\n"
            "  python -m analysis --backtest --all --pair EURGBP\n"
            "  python -m analysis --all --file backtest.xml\n"
            "  python -m analysis --mc --pair EURGBP\n"
        ),
    )
    # Source de donnees
    parser.add_argument(
        "--backtest", "-b",
        action="store_true",
        help="Lancer le backtest Python (recupere les OHLC depuis MT5 et simule la strategie).",
    )
    parser.add_argument(
        "--file", "-f",
        type=str,
        default=None,
        help="Fichier backtest exporte depuis MT5 (XML, HTML, CSV).",
    )

    # Analyses
    parser.add_argument("--wfa", action="store_true", help="Lancer le Walk-Forward Analysis")
    parser.add_argument("--mc", action="store_true", help="Lancer la simulation Monte Carlo")
    parser.add_argument("--all", action="store_true", help="Lancer toutes les analyses")

    # Filtres
    parser.add_argument("--pair", type=str, default=None, help="Analyser une paire specifique")
    parser.add_argument("--from-date", type=str, default="2022-01-01", help="Date de debut (YYYY-MM-DD)")
    parser.add_argument("--to-date", type=str, default=None, help="Date de fin (YYYY-MM-DD)")

    # Parametres
    parser.add_argument("--mc-sims", type=int, default=10_000, help="Nombre de simulations MC (defaut: 10000)")
    parser.add_argument("--wfa-window", type=int, default=3, help="Taille fenetre WFA en mois (defaut: 3)")
    parser.add_argument("--wfa-step", type=int, default=1, help="Pas WFA en mois (defaut: 1)")
    parser.add_argument("--balance", type=float, default=None, help="Balance initiale (defaut: config)")

    # Journal
    parser.add_argument("--journal", "-j", action="store_true",
                        help="Afficher le journal de trading detaille (backtest uniquement)")
    parser.add_argument("--journal-trades", type=int, default=50,
                        help="Nombre max de trades a afficher dans le journal (defaut: 50)")
    parser.add_argument("--journal-csv", type=str, default=None,
                        help="Exporter le journal en CSV (chemin du fichier)")

    # Sortie
    parser.add_argument("--save-charts", action="store_true", help="Sauvegarder les graphiques en PNG")
    parser.add_argument("--no-charts", action="store_true", help="Pas de graphiques (console uniquement)")
    parser.add_argument("--log-level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = setup_logging(args.log_level)

    if not (args.wfa or args.mc or args.all):
        print("Erreur : specifiez --wfa, --mc, ou --all")
        print("Utilisez --help pour voir les options.")
        sys.exit(1)

    initial_balance = args.balance or EA_PARAMS["initial_balance"]

    # ── Source de donnees ─────────────────────────────────────────
    bt_journal = None
    if args.backtest:
        cycles_df, pnl, bt_equity, bt_journal = _run_python_backtest(args, initial_balance)
    elif args.file:
        cycles_df, pnl = _load_and_parse(args, _load_from_file(args.file), initial_balance)
        bt_equity = None
    else:
        cycles_df, pnl = _load_and_parse(args, _load_from_mt5(args), initial_balance)
        bt_equity = None

    # ── Resume des donnees ───────────────────────────────────────
    _print_data_summary(cycles_df, pnl, initial_balance, bt_equity)

    # ── Walk-Forward Analysis ────────────────────────────────────
    wfa_result = None
    if args.wfa or args.all:
        wfa_result = run_walk_forward_analysis(
            cycles_df,
            window_months=args.wfa_window,
            step_months=args.wfa_step,
            initial_balance=initial_balance,
            pair_filter=args.pair,
        )
        print_wfa_report(wfa_result)

    # ── Monte Carlo ──────────────────────────────────────────────
    mc_result = None
    if args.mc or args.all:
        mc_result = run_monte_carlo(
            pnl,
            n_simulations=args.mc_sims,
            initial_balance=initial_balance,
        )
        print_mc_report(mc_result)

    # ── Graphiques ───────────────────────────────────────────────
    if not args.no_charts:
        figures = _generate_charts(
            cycles_df, pnl, initial_balance, wfa_result, mc_result, bt_equity
        )

        if args.save_charts:
            output_dir = os.path.join(
                os.path.dirname(__file__), "..", "output"
            )
            os.makedirs(output_dir, exist_ok=True)
            for name, fig in figures.items():
                path = os.path.join(output_dir, f"{name}.png")
                fig.savefig(path, dpi=150, bbox_inches="tight")
                logger.info("Graphique sauvegarde : %s", path)

        charts.show_all()

    # ── Journal de trading ─────────────────────────────────────────
    if args.journal:
        if bt_journal is None:
            print("\n  --journal est disponible uniquement avec --backtest")
        else:
            bt_journal.print_summary()
            bt_journal.print_trades(max_trades=args.journal_trades)
            if args.journal_csv:
                bt_journal.save_csv(args.journal_csv)


def _run_python_backtest(
    args: argparse.Namespace, initial_balance: float
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, TradeJournal | None]:
    """Lance le backtest Python complet."""
    from .backtester import run_backtest
    from .mt5_connector import initialize_mt5, shutdown_mt5

    if not initialize_mt5():
        print("\nAssurez-vous que MetaTrader 5 est ouvert et connecte.")
        sys.exit(1)

    try:
        date_from = datetime.strptime(args.from_date, "%Y-%m-%d")
        date_to = (
            datetime.strptime(args.to_date, "%Y-%m-%d")
            if args.to_date
            else datetime.now()
        )
        symbols = [args.pair] if args.pair else None

        result = run_backtest(
            symbols=symbols,
            date_from=date_from,
            date_to=date_to,
            params={"initial_balance": initial_balance},
        )
    finally:
        shutdown_mt5()

    if result.cycles.empty:
        print("\nAucun cycle genere par le backtest.")
        sys.exit(1)

    pnl = result.cycles.sort_values("close_time")["net_profit"].values
    return result.cycles, pnl, result.equity_curve, result.journal


def _load_and_parse(
    args: argparse.Namespace, deals_df: pd.DataFrame, initial_balance: float
) -> tuple[pd.DataFrame, np.ndarray]:
    """Parse les deals bruts en cycles."""
    if deals_df.empty:
        print("\nAucun deal trouve.")
        sys.exit(1)

    if args.pair:
        deals_df = deals_df[
            deals_df["symbol"].str.contains(args.pair, case=False, na=False)
        ].copy()
        if deals_df.empty:
            print(f"\nAucun deal pour la paire {args.pair}")
            sys.exit(1)

    cycles_df = group_deals_into_cycles(deals_df)
    if cycles_df.empty:
        print("\nAucun cycle de grille complete trouve.")
        sys.exit(1)

    pnl = compute_cycle_pnl_series(cycles_df)
    return cycles_df, pnl


def _load_from_file(filepath: str) -> pd.DataFrame:
    """Charge les deals depuis un fichier backtest exporte."""
    from .backtest_import import import_backtest
    return import_backtest(filepath)


def _load_from_mt5(args: argparse.Namespace) -> pd.DataFrame:
    """Charge les deals depuis MT5 en direct."""
    from .mt5_connector import get_deals, initialize_mt5, shutdown_mt5

    if not initialize_mt5():
        print("\nAssurez-vous que MetaTrader 5 est ouvert et connecte.")
        sys.exit(1)

    date_from = datetime.strptime(args.from_date, "%Y-%m-%d")
    date_to = (
        datetime.strptime(args.to_date, "%Y-%m-%d")
        if args.to_date
        else datetime.now()
    )

    magic_filter = None
    if args.pair and args.pair in PAIRS:
        magic_filter = [PAIRS[args.pair]["magic"]]

    deals_df = get_deals(date_from, date_to, magic_filter)
    shutdown_mt5()
    return deals_df


def _print_data_summary(
    cycles_df: pd.DataFrame, pnl: np.ndarray, initial_balance: float,
    bt_equity: np.ndarray | None = None,
) -> None:
    """Affiche un resume des donnees extraites."""
    sep = "=" * 72
    print(f"\n{sep}")
    print("  DynamicATR Grid EA v2 -- Rapport d'Analyse")
    print(sep)
    print(f"  Cycles analyses : {len(cycles_df)}")

    for symbol in cycles_df["symbol"].unique():
        sym_df = cycles_df[cycles_df["symbol"] == symbol]
        sym_profit = sym_df["net_profit"].sum()
        print(f"    {symbol}: {len(sym_df)} cycles | Net: E{sym_profit:+,.2f}")

    # Utiliser l'equity barre-par-barre (avec floating) si disponible,
    # sinon fallback sur la reconstruction par PnL realise
    if bt_equity is not None and len(bt_equity) > 1:
        _, dd_pct = metrics.max_drawdown(bt_equity)
    else:
        equity = metrics.equity_curve_from_pnl(pnl, initial_balance)
        _, dd_pct = metrics.max_drawdown(equity)
    print(f"\n  Profit total     : E{pnl.sum():+,.2f}")
    print(f"  Profit Factor    : {metrics.profit_factor(pnl):.2f}")
    print(f"  Win Rate         : {metrics.win_rate(pnl):.1f}%")
    print(f"  Max Drawdown     : {dd_pct:.1f}%")
    print(f"  Rendement total  : {metrics.total_return_pct(pnl, initial_balance):+.1f}%")
    print(sep)


def _generate_charts(
    cycles_df: pd.DataFrame,
    pnl: np.ndarray,
    initial_balance: float,
    wfa_result: WFAResult | None,
    mc_result: MCResult | None,
    bt_equity: np.ndarray | None = None,
) -> dict[str, plt.Figure]:
    """Genere tous les graphiques pertinents."""
    figures = {}
    if bt_equity is not None and len(bt_equity) > 1:
        equity = bt_equity
    else:
        equity = metrics.equity_curve_from_pnl(pnl, initial_balance)
    dates = cycles_df.sort_values("close_time")["close_time"].values

    # Equity curve
    figures["equity_curve"] = charts.plot_original_equity_curve(
        equity, dates=dates
    )

    # Distribution des P/L
    figures["trade_distribution"] = charts.plot_trade_distribution(pnl)

    # WFA
    if wfa_result and wfa_result.windows:
        figures["wfa_bars"] = charts.plot_wfa_bars(wfa_result)

    # Monte Carlo
    if mc_result:
        figures["mc_fan"] = charts.plot_monte_carlo_fan(mc_result)
        figures["mc_distribution"] = charts.plot_monte_carlo_distribution(mc_result)

    # Comparaison par paire (si plusieurs paires)
    if cycles_df["symbol"].nunique() > 1:
        pair_data = {}
        for symbol in sorted(cycles_df["symbol"].unique()):
            sym_df = cycles_df[cycles_df["symbol"] == symbol]
            sym_pnl = sym_df["net_profit"].values
            pair_data[symbol] = {
                "net_profit": sym_pnl.sum(),
                "profit_factor": metrics.profit_factor(sym_pnl),
                "win_rate": metrics.win_rate(sym_pnl),
                "n_cycles": len(sym_df),
            }
        figures["pair_comparison"] = charts.plot_per_pair_comparison(pair_data)

    return figures


if __name__ == "__main__":
    main()
