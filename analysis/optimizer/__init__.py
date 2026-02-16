"""
optimizer -- Optimisation genetique et Walk-Forward.

Modules :
    param_space     Espace de parametres et parametres fixes (derives de config.py)
    fitness         Fonctions de fitness
    genetic         Algorithme genetique
    walk_forward    Walk-Forward Optimization
"""

# Re-exports pour backward compat (from analysis.optimizer import ...)
from .genetic import (  # noqa: F401
    Individual,
    OptimizationResult,
    crossover_blend,
    crossover_uniform,
    mutate,
    run_genetic_optimization,
    select_tournament,
)
