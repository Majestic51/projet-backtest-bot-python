"""
Script CLI pour l'optimiseur genetique et Walk-Forward.

Usage:
    # Optimisation genetique simple
    python -m analysis.run_optimizer --mode genetic --pairs EURGBP NZDCAD \\
        --from 2023-01-01 --to 2024-07-01 --pop 50 --gen 40 --workers 4

    # Walk-Forward Optimization
    python -m analysis.run_optimizer --mode walkforward --pairs EURGBP NZDCAD \\
        --from 2022-01-01 --to 2025-01-01 --is-months 6 --oos-months 3

    # Exhaustive (recherche grid -- attention au nombre de combinaisons)
    python -m analysis.run_optimizer --mode exhaustive --pairs EURGBP --workers 4

Les donnees Parquet/CSV doivent etre dans --data-dir (defaut: ./data).
Telecharger avec: python download_data.py
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-5s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("optimizer")


def parse_args() -> argparse.Namespace:
    """Parse les arguments CLI."""
    parser = argparse.ArgumentParser(
        description="Optimiseur genetique pour DynamicATR Grid EA v2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--mode", choices=["genetic", "walkforward", "exhaustive"],
        default="genetic", help="Mode d'optimisation (default: genetic)",
    )
    parser.add_argument(
        "--pairs", nargs="+", default=["EURGBP", "NZDCAD", "AUDNZD"],
        help="Paires a optimiser",
    )
    parser.add_argument(
        "--from", dest="date_from", default="2023-01-01",
        help="Date de debut (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--to", dest="date_to", default=None,
        help="Date de fin (YYYY-MM-DD, defaut: maintenant)",
    )

    # GA params
    parser.add_argument("--pop", type=int, default=50, help="Taille population")
    parser.add_argument("--gen", type=int, default=40, help="Nombre de generations")
    parser.add_argument("--elite", type=int, default=3, help="Nombre d'elites")
    parser.add_argument("--mutation", type=float, default=0.15, help="Taux de mutation")
    parser.add_argument("--workers", type=int, default=1, help="Workers paralleles")
    parser.add_argument(
        "--fitness", default="composite",
        choices=["composite", "sharpe", "profit_factor", "max_profit"],
        help="Fonction de fitness",
    )
    parser.add_argument(
        "--early-stop", type=int, default=10,
        help="Arret apres N generations sans amelioration",
    )

    # WFO params
    parser.add_argument("--is-months", type=int, default=6, help="Duree IS (mois)")
    parser.add_argument("--oos-months", type=int, default=3, help="Duree OOS (mois)")
    parser.add_argument("--step-months", type=int, default=3, help="Step WFO (mois)")

    # Data
    parser.add_argument(
        "--data-dir", default="./data",
        help="Dossier des fichiers Parquet/CSV (defaut: ./data)",
    )

    # Output
    parser.add_argument(
        "--output", default="output/optimizer_results.json",
        help="Fichier de sortie JSON",
    )

    return parser.parse_args()


def _progress_callback(gen: int, best_fitness: float, best_params: dict) -> None:
    """Callback de progression pour le GA."""
    print(f"  Gen {gen:3d} | best fitness = {best_fitness:.4f}")


def _wfo_callback(window_id: int, phase: str, info: dict) -> None:
    """Callback de progression pour le WFO."""
    if phase == "is_start":
        print(
            f"\n{'='*60}\n"
            f"  Fenetre {window_id + 1}: "
            f"IS [{info['is_start'].strftime('%Y-%m-%d')} -> "
            f"{info['is_end'].strftime('%Y-%m-%d')}] "
            f"OOS [{info['oos_start'].strftime('%Y-%m-%d')} -> "
            f"{info['oos_end'].strftime('%Y-%m-%d')}]"
            f"\n{'='*60}"
        )
    elif phase == "oos_done":
        print(
            f"  -> IS fitness: {info['is_fitness']:.4f} | "
            f"OOS fitness: {info['oos_fitness']:.4f} | "
            f"OOS return: {info['oos_return']:.2f}%"
        )


def run_genetic(args: argparse.Namespace, data_provider) -> dict:
    """Lance le mode optimisation genetique."""
    from .optimizer import run_genetic_optimization

    date_from = datetime.strptime(args.date_from, "%Y-%m-%d")
    date_to = (
        datetime.strptime(args.date_to, "%Y-%m-%d")
        if args.date_to else datetime.now()
    )

    result = run_genetic_optimization(
        symbols=args.pairs,
        date_from=date_from,
        date_to=date_to,
        data_provider=data_provider,
        population_size=args.pop,
        generations=args.gen,
        elite_count=args.elite,
        mutation_rate=args.mutation,
        fitness_name=args.fitness,
        n_workers=args.workers,
        callback=_progress_callback,
        early_stop_generations=args.early_stop,
        data_dir=args.data_dir,
    )

    # Afficher le resultat
    print("\n" + "=" * 60)
    print("  RESULTAT OPTIMISATION GENETIQUE")
    print("=" * 60)
    print(f"  Best fitness   : {result.best_fitness:.4f}")
    print(f"  Generations    : {result.generations}")
    print(f"  Evaluations    : {result.total_evaluations}")
    print(f"  Temps          : {result.elapsed_seconds:.1f}s")
    print()

    # Meilleurs parametres
    from .optimizer_config import PARAM_SPACE
    print("  Meilleurs parametres :")
    for name in sorted(PARAM_SPACE.keys()):
        val = result.best_params.get(name)
        print(f"    {name:25s} = {val}")
    print()

    # Metriques du meilleur backtest
    if result.best_backtest and not result.best_backtest.cycles.empty:
        bt = result.best_backtest
        pnl = bt.cycles["net_profit"].values
        from .metrics import (
            max_drawdown, profit_factor, sortino_ratio,
            total_return_pct, win_rate,
        )

        initial_balance = result.best_params.get("initial_balance", 1000.0)
        print("  Metriques backtest :")
        print(f"    Cycles       : {len(pnl)}")
        print(f"    Net return   : {total_return_pct(pnl, initial_balance):.2f}%")
        print(f"    Win rate     : {win_rate(pnl):.1f}%")
        print(f"    Profit factor: {profit_factor(pnl):.2f}")
        print(f"    Sortino      : {sortino_ratio(pnl):.2f}")
        _, dd_pct = max_drawdown(bt.equity_curve)
        print(f"    Max DD       : {dd_pct:.1f}%")
    print("=" * 60)

    # Serialiser le resultat
    output = {
        "mode": "genetic",
        "best_fitness": result.best_fitness,
        "best_params": {
            k: v for k, v in result.best_params.items()
            if not isinstance(v, (bool, type(None))) or isinstance(v, (int, float, str, bool))
        },
        "generations": result.generations,
        "total_evaluations": result.total_evaluations,
        "elapsed_seconds": round(result.elapsed_seconds, 1),
        "history": result.history,
    }
    return output


def run_walkforward(args: argparse.Namespace, data_provider) -> dict:
    """Lance le mode Walk-Forward Optimization."""
    from .walk_forward_optimizer import run_walk_forward_optimization

    date_from = datetime.strptime(args.date_from, "%Y-%m-%d")
    date_to = (
        datetime.strptime(args.date_to, "%Y-%m-%d")
        if args.date_to else datetime.now()
    )

    result = run_walk_forward_optimization(
        symbols=args.pairs,
        date_from=date_from,
        date_to=date_to,
        data_provider=data_provider,
        is_months=args.is_months,
        oos_months=args.oos_months,
        step_months=args.step_months,
        population_size=args.pop,
        generations=args.gen,
        mutation_rate=args.mutation,
        fitness_name=args.fitness,
        n_workers=args.workers,
        callback=_wfo_callback,
        data_dir=args.data_dir,
    )

    # Afficher le resultat
    print("\n" + "=" * 60)
    print("  RESULTAT WALK-FORWARD OPTIMIZATION")
    print("=" * 60)
    print(f"  Fenetres       : {len(result.windows)}")
    print(f"  OOS return     : {result.oos_total_return_pct:.2f}%")
    print(f"  OOS max DD     : {result.oos_max_dd_pct:.1f}%")
    print(f"  OOS Sharpe     : {result.oos_sharpe:.2f}")
    print(f"  Robustesse     : {result.robustness_ratio:.2f}")
    print(f"  Temps          : {result.elapsed_seconds:.1f}s")
    print()

    # Detail par fenetre
    print("  Detail par fenetre :")
    print(f"  {'Win':>4s}  {'IS Fit':>8s}  {'OOS Fit':>8s}  "
          f"{'OOS Ret%':>8s}  {'OOS DD%':>7s}  {'Cycles':>6s}")
    print(f"  {'-'*4}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*7}  {'-'*6}")
    for w in result.windows:
        print(
            f"  {w.window_id + 1:4d}  {w.is_best_fitness:8.4f}  "
            f"{w.oos_fitness:8.4f}  {w.oos_return_pct:8.2f}  "
            f"{w.oos_max_dd_pct:7.1f}  {w.oos_n_cycles:6d}"
        )
    print("=" * 60)

    # Serialiser
    output = {
        "mode": "walkforward",
        "oos_total_return_pct": round(result.oos_total_return_pct, 2),
        "oos_max_dd_pct": round(result.oos_max_dd_pct, 1),
        "oos_sharpe": round(result.oos_sharpe, 2),
        "robustness_ratio": round(result.robustness_ratio, 4),
        "elapsed_seconds": round(result.elapsed_seconds, 1),
        "windows": [
            {
                "window_id": w.window_id,
                "is_start": w.is_start.strftime("%Y-%m-%d"),
                "is_end": w.is_end.strftime("%Y-%m-%d"),
                "oos_start": w.oos_start.strftime("%Y-%m-%d"),
                "oos_end": w.oos_end.strftime("%Y-%m-%d"),
                "is_fitness": round(w.is_best_fitness, 4),
                "oos_fitness": round(w.oos_fitness, 4),
                "oos_return_pct": round(w.oos_return_pct, 2),
                "oos_max_dd_pct": round(w.oos_max_dd_pct, 1),
                "oos_n_cycles": w.oos_n_cycles,
            }
            for w in result.windows
        ],
        "best_params_per_window": [
            {k: v for k, v in p.items()
             if not isinstance(v, (bool, type(None))) or isinstance(v, (int, float, str, bool))}
            for p in result.best_params_per_window
        ],
    }
    return output


def run_exhaustive(args: argparse.Namespace, data_provider) -> dict:
    """Lance le mode recherche exhaustive (attention: peut etre tres long)."""
    from .optimizer_config import generate_param_grid, param_grid_size

    total = param_grid_size()
    print(f"\n  Recherche exhaustive: {total:,} combinaisons")

    if total > 10_000:
        print(f"  ATTENTION: {total:,} combinaisons -- cela peut prendre tres longtemps.")
        print("  Utilisez --mode genetic pour une recherche plus rapide.")
        resp = input("  Continuer ? (o/n) : ").strip().lower()
        if resp != "o":
            print("  Annule.")
            return {"mode": "exhaustive", "status": "cancelled"}

    from .backtester import run_backtest
    from .fitness import FITNESS_FUNCTIONS, fitness_composite

    date_from = datetime.strptime(args.date_from, "%Y-%m-%d")
    date_to = (
        datetime.strptime(args.date_to, "%Y-%m-%d")
        if args.date_to else datetime.now()
    )

    grid = generate_param_grid()
    fitness_fn = FITNESS_FUNCTIONS.get(args.fitness, fitness_composite)

    best_fitness = float("-inf")
    best_params = None
    t0 = time.time()

    for i, params in enumerate(grid):
        result = run_backtest(
            symbols=args.pairs,
            date_from=date_from,
            date_to=date_to,
            params=params,
            data_provider=data_provider,
        )
        score = fitness_fn(result)

        if score > best_fitness:
            best_fitness = score
            best_params = dict(params)
            print(f"  [{i + 1}/{total}] Nouveau best: fitness={score:.4f}")
        elif (i + 1) % 100 == 0:
            print(f"  [{i + 1}/{total}] best so far: {best_fitness:.4f}")

    elapsed = time.time() - t0
    print(f"\n  Exhaustive terminee: {total} combos en {elapsed:.1f}s")
    print(f"  Best fitness: {best_fitness:.4f}")

    return {
        "mode": "exhaustive",
        "best_fitness": best_fitness,
        "best_params": best_params,
        "total_combinations": total,
        "elapsed_seconds": round(elapsed, 1),
    }


def main() -> None:
    """Point d'entree CLI."""
    args = parse_args()

    print("=" * 60)
    print("  DynamicATR Grid EA v2 -- Optimiseur")
    print("=" * 60)
    print(f"  Mode     : {args.mode}")
    print(f"  Paires   : {', '.join(args.pairs)}")
    print(f"  Periode  : {args.date_from} -> {args.date_to or 'maintenant'}")
    if args.mode == "genetic":
        print(f"  Pop/Gen  : {args.pop}/{args.gen}")
    elif args.mode == "walkforward":
        print(f"  IS/OOS   : {args.is_months}m/{args.oos_months}m (step {args.step_months}m)")
    print(f"  Fitness  : {args.fitness}")
    print(f"  Workers  : {args.workers}")
    print()

    # ── Charger les donnees via DataProvider ─────────────────────────
    from .data_provider import CachedDataProvider, ParquetDataProvider

    print(f"  Chargement des donnees depuis {args.data_dir}...")
    data_provider = CachedDataProvider(ParquetDataProvider(args.data_dir))
    data_provider.preload(args.pairs)
    print(f"  Donnees chargees: {len(data_provider._cache)} series")
    print()

    # ── Lancer l'optimisation ──────────────────────────────────────
    if args.mode == "genetic":
        output = run_genetic(args, data_provider)
    elif args.mode == "walkforward":
        output = run_walkforward(args, data_provider)
    elif args.mode == "exhaustive":
        output = run_exhaustive(args, data_provider)
    else:
        print(f"Mode inconnu: {args.mode}")
        sys.exit(1)

    # ── Sauvegarder les resultats ──────────────────────────────────
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Serialiser proprement (convertir numpy types)
    def _json_default(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return str(obj)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=_json_default, ensure_ascii=False)

    print(f"\n  Resultats sauvegardes: {output_path}")


if __name__ == "__main__":
    main()
