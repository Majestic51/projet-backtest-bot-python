"""
engine -- Composants internes du moteur de backtest.

Modules :
    indicators  Indicateurs techniques (ATR, RSI, EMA, TRV) + variantes Numba
    grid        Structures de donnees de la grille (GridLevel, GridBasket)
    execution   Fonctions d'execution (spread, slippage, lots, TP)
    filters     Filtres de trading (news blackout, swap overnight)
    timeline    Timeline unifiee multi-paires et alignement H1/M15
"""
