"""
Tests unitaires pour le module d'optimisation.

Couvre : optimizer_config, fitness, optimizer, walk_forward_optimizer.
Lance avec : pytest tests/test_optimizer.py -v
"""

import random
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from analysis.backtester import BacktestResult
from analysis.fitness import (
    FITNESS_FUNCTIONS,
    fitness_composite,
    fitness_max_profit,
    fitness_profit_factor,
    fitness_sharpe,
)
from analysis.optimizer import (
    Individual,
    OptimizationResult,
    crossover_blend,
    crossover_uniform,
    mutate,
    select_tournament,
)
from analysis.optimizer_config import (
    FIXED_PARAMS,
    PARAM_SPACE,
    _snap_value,
    generate_param_grid,
    param_grid_size,
    random_individual,
)
from analysis.walk_forward_optimizer import generate_wfo_windows


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_backtest_result(
    pnl_values: list[float],
    initial_balance: float = 1000.0,
) -> BacktestResult:
    """Cree un BacktestResult minimal pour les tests de fitness."""
    df = pd.DataFrame({"net_profit": pnl_values})
    equity = np.array([initial_balance + sum(pnl_values[:i+1])
                       for i in range(len(pnl_values))])
    equity = np.insert(equity, 0, initial_balance)
    return BacktestResult(
        cycles=df,
        equity_curve=equity,
        total_bars=1000,
        parameters={"initial_balance": initial_balance},
    )


# =========================================================================
# Tests optimizer_config
# =========================================================================

class TestRandomIndividual:
    """Tests pour random_individual()."""

    def test_all_params_present(self):
        """Tous les parametres de PARAM_SPACE + FIXED_PARAMS sont presents."""
        ind = random_individual()
        for name in PARAM_SPACE:
            assert name in ind, f"Parametre {name} manquant"
        for name in FIXED_PARAMS:
            assert name in ind, f"Parametre fixe {name} manquant"

    def test_values_within_range(self):
        """Les valeurs sont dans les ranges definis."""
        random.seed(42)
        for _ in range(20):
            ind = random_individual()
            for name, (pmin, pmax, step, ptype) in PARAM_SPACE.items():
                val = ind[name]
                assert pmin <= val <= pmax + 1e-9, (
                    f"{name}={val} hors range [{pmin}, {pmax}]"
                )

    def test_fixed_params_unchanged(self):
        """Les parametres fixes ne changent jamais."""
        ind = random_individual()
        for name, expected in FIXED_PARAMS.items():
            assert ind[name] == expected, (
                f"{name}={ind[name]} != {expected}"
            )

    def test_int_params_are_int(self):
        """Les parametres de type int sont bien des int."""
        ind = random_individual()
        for name, (_, _, _, ptype) in PARAM_SPACE.items():
            if ptype == int:
                assert isinstance(ind[name], int), (
                    f"{name}={ind[name]} devrait etre int, got {type(ind[name])}"
                )


class TestSnapValue:
    """Tests pour _snap_value()."""

    def test_snap_int(self):
        assert _snap_value(7.3, 5, 10, 1, int) == 7

    def test_snap_float(self):
        assert _snap_value(1.37, 1.0, 2.0, 0.1, float) == pytest.approx(1.4, abs=0.01)

    def test_clamp_min(self):
        assert _snap_value(-5, 0, 10, 1, int) == 0

    def test_clamp_max(self):
        assert _snap_value(100, 0, 10, 1, int) == 10


class TestParamGrid:
    """Tests pour generate_param_grid() et param_grid_size()."""

    def test_small_grid_count(self):
        """Grid avec un petit espace de parametres."""
        small_space = {
            "a": (1, 3, 1, int),   # 3 valeurs
            "b": (0.1, 0.3, 0.1, float),  # 3 valeurs
        }
        grid = generate_param_grid(small_space)
        assert len(grid) == 9  # 3 * 3

    def test_grid_size_matches(self):
        """param_grid_size() retourne la meme taille que generate_param_grid()."""
        small_space = {
            "x": (10, 20, 5, int),  # 3 valeurs
            "y": (1.0, 2.0, 0.5, float),  # 3 valeurs
        }
        assert param_grid_size(small_space) == len(generate_param_grid(small_space))

    def test_grid_has_fixed_params(self):
        """Chaque combinaison inclut les FIXED_PARAMS."""
        small_space = {"a": (1, 2, 1, int)}
        grid = generate_param_grid(small_space)
        for params in grid:
            for name, val in FIXED_PARAMS.items():
                assert params[name] == val


# =========================================================================
# Tests fitness
# =========================================================================

class TestFitness:
    """Tests pour les fonctions de fitness."""

    def test_composite_empty(self):
        """Fitness composite retourne -1000 si pas assez de cycles."""
        result = _make_backtest_result([])
        assert fitness_composite(result) == -1000.0

    def test_composite_few_cycles(self):
        """Fitness composite retourne -1000 si < 5 cycles."""
        result = _make_backtest_result([10, 20, -5])
        assert fitness_composite(result) == -1000.0

    def test_composite_positive_strategy(self):
        """Une strategie profitable a une fitness positive."""
        pnl = [10, 15, -5, 20, 10, 8, -3, 12, 7, 15,
               10, 20, -2, 8, 12, 5, 18, -4, 10, 15,
               12, 8, -1, 20, 10, 8, -3, 12, 7, 15]
        result = _make_backtest_result(pnl)
        score = fitness_composite(result)
        assert score > 0, f"Score devrait etre positif, got {score}"

    def test_composite_losing_strategy(self):
        """Une strategie perdante a une fitness basse."""
        pnl = [-20, -15, -10, -25, -5, -30, -10, -20, -15, -8]
        result = _make_backtest_result(pnl)
        score = fitness_composite(result)
        assert score < 1.0, f"Score trop eleve pour une strategie perdante: {score}"

    def test_profit_factor_fitness(self):
        """fitness_profit_factor retourne le PF."""
        pnl = [100, -50, 100, -50, 100]
        result = _make_backtest_result(pnl)
        score = fitness_profit_factor(result)
        assert score == pytest.approx(3.0, abs=0.1)

    def test_max_profit_fitness(self):
        """fitness_max_profit retourne la somme des PnL."""
        pnl = [10, 20, -5, 30]
        result = _make_backtest_result(pnl)
        assert fitness_max_profit(result) == pytest.approx(55.0)

    def test_fitness_registry(self):
        """Toutes les fonctions sont dans le registry."""
        assert "composite" in FITNESS_FUNCTIONS
        assert "profit_factor" in FITNESS_FUNCTIONS
        assert "max_profit" in FITNESS_FUNCTIONS
        assert "sharpe" in FITNESS_FUNCTIONS


# =========================================================================
# Tests operateurs genetiques
# =========================================================================

class TestCrossover:
    """Tests pour les operateurs de crossover."""

    def test_blend_within_range(self):
        """BLX-alpha crossover produit des valeurs dans le range."""
        random.seed(42)
        p1 = random_individual()
        p2 = random_individual()
        for _ in range(10):
            child = crossover_blend(p1, p2)
            for name, (pmin, pmax, _, _) in PARAM_SPACE.items():
                assert pmin <= child[name] <= pmax + 1e-9, (
                    f"{name}={child[name]} hors range [{pmin}, {pmax}]"
                )

    def test_uniform_from_parents(self):
        """Uniform crossover ne prend que des valeurs des parents."""
        random.seed(42)
        p1 = random_individual()
        p2 = random_individual()
        child = crossover_uniform(p1, p2)
        for name in PARAM_SPACE:
            assert child[name] in (p1[name], p2[name]), (
                f"{name}={child[name]} ni dans p1={p1[name]} ni p2={p2[name]}"
            )

    def test_crossover_has_fixed(self):
        """Le crossover preserve les FIXED_PARAMS."""
        p1 = random_individual()
        p2 = random_individual()
        child = crossover_blend(p1, p2)
        for name, val in FIXED_PARAMS.items():
            assert child[name] == val


class TestMutation:
    """Tests pour la mutation."""

    def test_mutation_within_range(self):
        """La mutation garde les valeurs dans le range."""
        random.seed(42)
        params = random_individual()
        for _ in range(20):
            mutated = mutate(params, mutation_rate=0.5)
            for name, (pmin, pmax, _, _) in PARAM_SPACE.items():
                assert pmin <= mutated[name] <= pmax + 1e-9, (
                    f"{name}={mutated[name]} hors range [{pmin}, {pmax}]"
                )

    def test_zero_mutation_rate(self):
        """Avec mutation_rate=0, rien ne change."""
        params = random_individual()
        mutated = mutate(params, mutation_rate=0.0)
        for name in PARAM_SPACE:
            assert mutated[name] == params[name]

    def test_mutation_preserves_fixed(self):
        """La mutation preserve les FIXED_PARAMS."""
        params = random_individual()
        mutated = mutate(params, mutation_rate=1.0)
        for name, val in FIXED_PARAMS.items():
            assert mutated[name] == val


class TestTournament:
    """Tests pour la selection par tournoi."""

    def test_tournament_returns_best(self):
        """Le tournoi retourne le meilleur quand k=population size."""
        pop = [
            Individual(params={}, fitness=1.0),
            Individual(params={}, fitness=5.0),
            Individual(params={}, fitness=3.0),
        ]
        winner = select_tournament(pop, k=3)
        assert winner.fitness == 5.0

    def test_tournament_returns_individual(self):
        """Le tournoi retourne un individu de la population."""
        pop = [Individual(params={"x": i}, fitness=float(i)) for i in range(10)]
        winner = select_tournament(pop, k=3)
        assert winner in pop


# =========================================================================
# Tests WFO windows
# =========================================================================

class TestWFOWindows:
    """Tests pour generate_wfo_windows()."""

    def test_basic_windows(self):
        """Genere des fenetres correctes sur 2 ans."""
        windows = generate_wfo_windows(
            datetime(2022, 1, 1), datetime(2024, 1, 1),
            is_months=6, oos_months=3, step_months=3,
        )
        assert len(windows) > 0
        for is_start, is_end, oos_start, oos_end in windows:
            assert is_end == oos_start, "IS end doit etre OOS start"
            assert oos_end <= datetime(2024, 1, 1)

    def test_no_windows_short_period(self):
        """Pas de fenetres si la periode est trop courte."""
        windows = generate_wfo_windows(
            datetime(2023, 1, 1), datetime(2023, 6, 1),
            is_months=6, oos_months=3, step_months=3,
        )
        assert len(windows) == 0

    def test_windows_non_overlapping_oos(self):
        """Les fenetres OOS avancent avec le step."""
        windows = generate_wfo_windows(
            datetime(2022, 1, 1), datetime(2025, 1, 1),
            is_months=6, oos_months=3, step_months=3,
        )
        if len(windows) >= 2:
            # OOS start de la fenetre i+1 doit etre apres OOS start de fenetre i
            for i in range(len(windows) - 1):
                assert windows[i + 1][2] > windows[i][2]

    def test_window_count(self):
        """Nombre de fenetres attendu pour une config donnee."""
        windows = generate_wfo_windows(
            datetime(2022, 1, 1), datetime(2024, 1, 1),
            is_months=6, oos_months=3, step_months=3,
        )
        # 2 ans = 24 mois, IS=6 OOS=3 step=3
        # Fenetres possibles: start at 0,3,6,9,12 -> need IS+OOS <= 24
        # 0: IS [0-6], OOS [6-9] -> OK
        # 3: IS [3-9], OOS [9-12] -> OK
        # 6: IS [6-12], OOS [12-15] -> OK
        # 9: IS [9-15], OOS [15-18] -> OK
        # 12: IS [12-18], OOS [18-21] -> OK
        # 15: IS [15-21], OOS [21-24] -> OK
        # 18: IS [18-24], OOS [24-27] -> 27 > 24, STOP
        assert len(windows) == 6
