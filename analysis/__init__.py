"""
analysis -- Toolkit d'analyse pour DynamicATR Grid EA v2.

Modules :
    backtester      Moteur de backtest Python (simulation de la grille)
    backtest_import Importation des rapports MT5 (XML/HTML/CSV)
    charts          Visualisations matplotlib
    config          Configuration et constantes
    journal         Journal de trading (tracabilite du backtest)
    metrics         Fonctions de metriques de performance
    monte_carlo     Simulation Monte Carlo
    mt5_connector   Connexion et extraction des deals MT5
    trade_parser    Regroupement des deals en cycles de grille
    walk_forward    Walk-Forward Analysis

Sub-packages :
    data            Abstraction source de donnees (CSV/Parquet/MT5/Cache)
    engine          Composants internes du moteur (indicateurs, grille, execution)
    optimizer       Optimisation genetique et Walk-Forward Optimization
"""

from .backtester import BacktestResult, run_backtest
from .backtest_import import import_backtest
from .data.provider import (
    CachedDataProvider,
    CSVDataProvider,
    DataProvider,
    MT5DataProvider,
    ParquetDataProvider,
    build_symbol_mapping,
    resolve_broker_symbol,
)
from .metrics import (
    equity_curve_from_pnl,
    max_drawdown,
    profit_factor,
    sharpe_ratio,
    sortino_ratio,
    win_rate,
)
from .monte_carlo import MCResult, run_monte_carlo
from .optimizer.fitness import FITNESS_FUNCTIONS, fitness_composite
from .optimizer.genetic import OptimizationResult, run_genetic_optimization
from .optimizer.param_space import FIXED_PARAMS, PARAM_SPACE, random_individual
from .optimizer.walk_forward import WFOResult, run_walk_forward_optimization
from .trade_parser import compute_cycle_pnl_series, group_deals_into_cycles
from .walk_forward import WFAResult, run_walk_forward_analysis

__all__ = [
    "BacktestResult",
    "CachedDataProvider",
    "CSVDataProvider",
    "DataProvider",
    "FITNESS_FUNCTIONS",
    "FIXED_PARAMS",
    "MCResult",
    "MT5DataProvider",
    "OptimizationResult",
    "PARAM_SPACE",
    "ParquetDataProvider",
    "WFAResult",
    "WFOResult",
    "build_symbol_mapping",
    "compute_cycle_pnl_series",
    "equity_curve_from_pnl",
    "fitness_composite",
    "group_deals_into_cycles",
    "import_backtest",
    "max_drawdown",
    "profit_factor",
    "random_individual",
    "resolve_broker_symbol",
    "run_backtest",
    "run_genetic_optimization",
    "run_monte_carlo",
    "run_walk_forward_analysis",
    "run_walk_forward_optimization",
    "sharpe_ratio",
    "sortino_ratio",
    "win_rate",
]
