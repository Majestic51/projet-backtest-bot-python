"""
Algorithme genetique pour l'optimisation des parametres de trading.

Equivalent du mode "Genetic Algorithm" de MT5, mais avec :
- BLX-alpha crossover pour exploration continue
- Mutation gaussienne avec snap-to-grid
- Tournament selection avec elitisme
- Parallelisation via ProcessPoolExecutor
- Callback de progression
"""

from __future__ import annotations

import logging
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import numpy as np

from ..backtester import BacktestResult, run_backtest
from ..data_provider import CachedDataProvider, DataProvider, ParquetDataProvider
from .fitness import FITNESS_FUNCTIONS, fitness_composite
from .param_space import (
    FIXED_PARAMS,
    PARAM_SPACE,
    _snap_value,
    random_individual,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class Individual:
    """Un individu = un jeu de parametres + son score de fitness."""

    params: dict
    fitness: float = float("-inf")


@dataclass
class OptimizationResult:
    """Resultat complet d'une optimisation genetique."""

    best_params: dict
    best_fitness: float
    best_backtest: BacktestResult | None
    generations: int
    total_evaluations: int
    elapsed_seconds: float
    history: list[dict] = field(default_factory=list)
    population_final: list[Individual] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Operateurs genetiques
# ---------------------------------------------------------------------------

def crossover_blend(
    parent1: dict,
    parent2: dict,
    alpha: float = 0.5,
    param_space: dict | None = None,
) -> dict:
    """BLX-alpha crossover : interpole entre les deux parents avec extension.

    Pour chaque gene, la valeur enfant est tiree uniformement dans
    [min(p1,p2) - alpha*d, max(p1,p2) + alpha*d] ou d = |p1-p2|.
    """
    if param_space is None:
        param_space = PARAM_SPACE

    child: dict = {}
    for name, (pmin, pmax, step, ptype) in param_space.items():
        v1 = parent1.get(name, pmin)
        v2 = parent2.get(name, pmin)
        d = abs(v1 - v2)
        lo = min(v1, v2) - alpha * d
        hi = max(v1, v2) + alpha * d
        value = random.uniform(lo, hi)
        child[name] = _snap_value(value, pmin, pmax, step, ptype)

    child.update(FIXED_PARAMS)
    return child


def crossover_uniform(
    parent1: dict,
    parent2: dict,
    param_space: dict | None = None,
) -> dict:
    """Crossover uniforme : chaque gene vient de parent1 ou parent2 (50/50)."""
    if param_space is None:
        param_space = PARAM_SPACE

    child: dict = {}
    for name in param_space:
        child[name] = parent1[name] if random.random() < 0.5 else parent2[name]

    child.update(FIXED_PARAMS)
    return child


def mutate(
    params: dict,
    mutation_rate: float = 0.1,
    sigma: float = 1.0,
    param_space: dict | None = None,
) -> dict:
    """Mutation gaussienne : chaque gene a mutation_rate % de chance d'etre modifie.

    La perturbation est N(0, sigma * step) puis snap au pas le plus proche.
    """
    if param_space is None:
        param_space = PARAM_SPACE

    mutated = dict(params)
    for name, (pmin, pmax, step, ptype) in param_space.items():
        if random.random() < mutation_rate:
            current = mutated.get(name, pmin)
            perturbation = random.gauss(0, sigma * step)
            new_val = current + perturbation
            mutated[name] = _snap_value(new_val, pmin, pmax, step, ptype)

    mutated.update(FIXED_PARAMS)
    return mutated


def select_tournament(
    population: list[Individual],
    k: int = 3,
) -> Individual:
    """Selection par tournoi : choisit k individus, retourne le meilleur."""
    candidates = random.sample(population, min(k, len(population)))
    return max(candidates, key=lambda ind: ind.fitness)


# ---------------------------------------------------------------------------
# Evaluation (fonction top-level pour pickling multiprocessing)
# ---------------------------------------------------------------------------

def _evaluate_single(
    params: dict,
    symbols: list[str],
    date_from: datetime,
    date_to: datetime,
    fitness_name: str,
    fitness_config: dict | None,
    data_dir: str | None,
) -> tuple[dict, float]:
    """Evalue un jeu de parametres (fonction top-level pour multiprocessing).

    Args:
        params: Parametres de la strategie.
        symbols: Paires a backtester.
        date_from: Date debut.
        date_to: Date fin.
        fitness_name: Nom de la fonction de fitness.
        fitness_config: Config optionnelle pour la fitness.
        data_dir: Chemin vers les donnees Parquet (pour multiprocessing).

    Returns:
        Tuple (params, fitness_score).
    """
    try:
        # Chaque worker cree son propre CachedDataProvider
        provider = None
        if data_dir is not None:
            provider = CachedDataProvider(ParquetDataProvider(data_dir))

        result = run_backtest(
            symbols=symbols,
            date_from=date_from,
            date_to=date_to,
            params=params,
            data_provider=provider,
        )

        fitness_fn = FITNESS_FUNCTIONS.get(fitness_name, fitness_composite)
        score = fitness_fn(result, fitness_config)

        if np.isnan(score) or np.isinf(score):
            score = -1000.0

        return params, score

    except Exception as e:
        logger.debug("Evaluation echouee: %s", e)
        return params, -1000.0


# ---------------------------------------------------------------------------
# Boucle principale GA
# ---------------------------------------------------------------------------

def run_genetic_optimization(
    symbols: list[str],
    date_from: datetime,
    date_to: datetime,
    data_provider: DataProvider | None = None,
    *,
    population_size: int = 50,
    generations: int = 40,
    elite_count: int = 3,
    tournament_k: int = 3,
    crossover_type: str = "blend",
    crossover_alpha: float = 0.5,
    mutation_rate: float = 0.15,
    mutation_sigma: float = 1.0,
    fitness_name: str = "composite",
    fitness_config: dict | None = None,
    param_space: dict | None = None,
    n_workers: int = 1,
    callback: Callable[[int, float, dict], None] | None = None,
    early_stop_generations: int = 10,
    data_dir: str = "./data",
) -> OptimizationResult:
    """Lance l'optimisation genetique.

    Args:
        symbols: Paires a optimiser.
        date_from: Debut de la periode d'optimisation.
        date_to: Fin de la periode.
        data_provider: DataProvider (si None, auto-detect Parquet).
        population_size: Taille de la population.
        generations: Nombre de generations.
        elite_count: Nombre d'elites preserves.
        tournament_k: Taille du tournoi.
        crossover_type: "blend" ou "uniform".
        crossover_alpha: Alpha pour BLX-crossover.
        mutation_rate: Probabilite de mutation par gene.
        mutation_sigma: Ecart-type de la mutation (en nombre de steps).
        fitness_name: Nom de la fitness ("composite", "sharpe", etc.).
        fitness_config: Config pour la fitness.
        param_space: Espace de parametres (defaut PARAM_SPACE).
        n_workers: Nombre de workers paralleles.
        callback: Callback(generation, best_fitness, best_params).
        early_stop_generations: Arret si pas d'amelioration pendant N gen.
        data_dir: Chemin vers les fichiers Parquet (pour multiprocessing).

    Returns:
        OptimizationResult avec les meilleurs parametres.
    """
    if param_space is None:
        param_space = PARAM_SPACE

    t0 = time.time()
    total_evals = 0

    # Creer un CachedDataProvider si aucun n'est fourni
    if data_provider is None:
        data_provider = CachedDataProvider(ParquetDataProvider(data_dir))

    # Pre-charger les donnees en memoire pour le mode sequentiel
    if isinstance(data_provider, CachedDataProvider):
        data_provider.preload(symbols)

    # -- Generation 0 : population initiale --
    logger.info(
        "GA: pop=%d, gen=%d, workers=%d, fitness=%s",
        population_size, generations, n_workers, fitness_name,
    )

    population: list[Individual] = []
    for _ in range(population_size):
        ind_params = random_individual(param_space)
        population.append(Individual(params=ind_params))

    # Evaluer la generation 0
    population = _evaluate_population(
        population, symbols, date_from, date_to,
        fitness_name, fitness_config, data_provider, data_dir, n_workers,
    )
    total_evals += len(population)

    # Trier par fitness decroissante
    population.sort(key=lambda x: x.fitness, reverse=True)

    best_ever = Individual(
        params=dict(population[0].params),
        fitness=population[0].fitness,
    )

    history: list[dict] = [{
        "generation": 0,
        "best_fitness": best_ever.fitness,
        "avg_fitness": np.mean([ind.fitness for ind in population]),
        "worst_fitness": population[-1].fitness,
    }]

    logger.info(
        "Gen 0: best=%.4f, avg=%.4f",
        best_ever.fitness,
        history[0]["avg_fitness"],
    )

    if callback:
        callback(0, best_ever.fitness, best_ever.params)

    # -- Boucle des generations --
    stagnation = 0

    for gen in range(1, generations + 1):
        new_population: list[Individual] = []

        # Elitisme : garder les meilleurs
        for i in range(min(elite_count, len(population))):
            new_population.append(Individual(
                params=dict(population[i].params),
                fitness=population[i].fitness,
            ))

        # Generer les enfants
        while len(new_population) < population_size:
            p1 = select_tournament(population, tournament_k)
            p2 = select_tournament(population, tournament_k)

            if crossover_type == "blend":
                child_params = crossover_blend(
                    p1.params, p2.params, crossover_alpha, param_space,
                )
            else:
                child_params = crossover_uniform(
                    p1.params, p2.params, param_space,
                )

            child_params = mutate(
                child_params, mutation_rate, mutation_sigma, param_space,
            )
            new_population.append(Individual(params=child_params))

        # Evaluer les nouveaux (pas les elites)
        to_evaluate = [ind for ind in new_population if ind.fitness == float("-inf")]
        evaluated = _evaluate_population(
            to_evaluate, symbols, date_from, date_to,
            fitness_name, fitness_config, data_provider, data_dir, n_workers,
        )
        total_evals += len(evaluated)

        # Mettre a jour les fitness
        eval_map = {id(to_evaluate[i]): evaluated[i].fitness for i in range(len(evaluated))}
        for ind in new_population:
            if id(ind) in eval_map:
                ind.fitness = eval_map[id(ind)]

        # Trier
        new_population.sort(key=lambda x: x.fitness, reverse=True)
        population = new_population[:population_size]

        # Mettre a jour le meilleur global
        if population[0].fitness > best_ever.fitness:
            best_ever = Individual(
                params=dict(population[0].params),
                fitness=population[0].fitness,
            )
            stagnation = 0
        else:
            stagnation += 1

        gen_stats = {
            "generation": gen,
            "best_fitness": best_ever.fitness,
            "avg_fitness": np.mean([ind.fitness for ind in population]),
            "worst_fitness": population[-1].fitness,
        }
        history.append(gen_stats)

        logger.info(
            "Gen %d: best=%.4f (ever=%.4f), avg=%.4f, stag=%d",
            gen, population[0].fitness, best_ever.fitness,
            gen_stats["avg_fitness"], stagnation,
        )

        if callback:
            callback(gen, best_ever.fitness, best_ever.params)

        # Early stopping
        if stagnation >= early_stop_generations:
            logger.info(
                "Early stop: pas d'amelioration depuis %d generations", stagnation,
            )
            break

    # -- Backtest final avec les meilleurs parametres --
    best_backtest = None
    try:
        best_backtest = run_backtest(
            symbols=symbols,
            date_from=date_from,
            date_to=date_to,
            params=best_ever.params,
            data_provider=data_provider,
        )
    except Exception as e:
        logger.warning("Backtest final echoue: %s", e)

    elapsed = time.time() - t0

    logger.info(
        "GA termine: fitness=%.4f, %d evaluations en %.1fs",
        best_ever.fitness, total_evals, elapsed,
    )

    return OptimizationResult(
        best_params=best_ever.params,
        best_fitness=best_ever.fitness,
        best_backtest=best_backtest,
        generations=len(history) - 1,
        total_evaluations=total_evals,
        elapsed_seconds=elapsed,
        history=history,
        population_final=population,
    )


def _evaluate_population(
    population: list[Individual],
    symbols: list[str],
    date_from: datetime,
    date_to: datetime,
    fitness_name: str,
    fitness_config: dict | None,
    data_provider: DataProvider,
    data_dir: str,
    n_workers: int,
) -> list[Individual]:
    """Evalue tous les individus, en parallele si n_workers > 1."""
    if not population:
        return population

    if n_workers <= 1:
        # Sequentiel — reutilise le data_provider (avec son cache)
        for ind in population:
            try:
                result = run_backtest(
                    symbols=symbols,
                    date_from=date_from,
                    date_to=date_to,
                    params=ind.params,
                    data_provider=data_provider,
                )
                fitness_fn = FITNESS_FUNCTIONS.get(fitness_name, fitness_composite)
                score = fitness_fn(result, fitness_config)
                if np.isnan(score) or np.isinf(score):
                    score = -1000.0
                ind.fitness = score
            except Exception as e:
                logger.debug("Evaluation echouee: %s", e)
                ind.fitness = -1000.0
        return population

    # Parallele avec ProcessPoolExecutor
    # Chaque worker cree son propre CachedDataProvider depuis data_dir
    futures = {}
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        for i, ind in enumerate(population):
            future = executor.submit(
                _evaluate_single,
                ind.params, symbols, date_from, date_to,
                fitness_name, fitness_config, data_dir,
            )
            futures[future] = i

        for future in as_completed(futures):
            idx = futures[future]
            try:
                _, score = future.result()
                population[idx].fitness = score
            except Exception as e:
                logger.debug("Worker exception: %s", e)
                population[idx].fitness = -1000.0

    return population
