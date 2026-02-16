"""
Configuration et constantes pour le toolkit d'analyse.
Valeurs alignees avec le DynamicATR Grid EA v2 (MQL5).
Calibration : IC Markets Raw Spread MT5, VPS 60-100ms.
"""

import json
import logging
import os

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paires tradees et magic numbers (lignes 74-76 du EA)
# ---------------------------------------------------------------------------
PAIRS = {
    "EURGBP": {"magic": 202501, "k_spacing": 1.4},
    "AUDNZD": {"magic": 202502, "k_spacing": 1.4},
    "NZDCAD": {"magic": 202503, "k_spacing": 1.4},
}

ALL_MAGIC_NUMBERS = [p["magic"] for p in PAIRS.values()]

MAGIC_TO_SYMBOL = {v["magic"]: k for k, v in PAIRS.items()}

# ---------------------------------------------------------------------------
# Parametres de l'EA (pour reference / affichage)
# ---------------------------------------------------------------------------
EA_PARAMS = {
    "base_lot": 0.02,
    "lot_multiplier": 1.5,
    "max_grid_levels": 7,
    "max_drawdown_pct": 25.0,
    "initial_balance": 1000.0,
}

# ---------------------------------------------------------------------------
# Walk-Forward Analysis — valeurs par defaut
# ---------------------------------------------------------------------------
WFA_DEFAULTS = {
    "window_months": 3,
    "step_months": 1,
}

# ---------------------------------------------------------------------------
# Monte Carlo — valeurs par defaut
# ---------------------------------------------------------------------------
MC_DEFAULTS = {
    "n_simulations": 10_000,
    "initial_balance": 1000.0,
    "ruin_threshold_pct": 50.0,
}

# ---------------------------------------------------------------------------
# Constantes MT5 deal types / entry types
# ---------------------------------------------------------------------------
DEAL_TYPE_BUY = 0
DEAL_TYPE_SELL = 1
DEAL_TYPE_BALANCE = 2

DEAL_ENTRY_IN = 0
DEAL_ENTRY_OUT = 1
DEAL_ENTRY_INOUT = 2
DEAL_ENTRY_OUT_BY = 3

# ---------------------------------------------------------------------------
# Seuil pour regrouper les deals de sortie en un seul cycle (secondes)
# ---------------------------------------------------------------------------
CYCLE_CLOSE_GAP_SECONDS = 60

# ---------------------------------------------------------------------------
# Backtester — parametres calibres IC Markets Raw Spread MT5
# ---------------------------------------------------------------------------
BACKTEST_PARAMS = {
    # ── Compte IC Markets ──
    "initial_balance": 1000.0,
    "assumed_leverage": 500,          # IC Markets Global (Seychelles) 1:500

    # ── Grille (optimise GA 2022-2025, ajuste conservateur) ──
    "base_lot": 0.02,
    "lot_multiplier": 1.5,
    "max_grid_levels": 7,
    "max_drawdown_pct": 25.0,
    "max_exposure_pct": 15.0,
    "max_global_exposure_pct": 30.0,    # cap exposition toutes paires confondues

    # ── Indicateurs ──
    "atr_period": 14,
    "trv_period": 14,
    "trv_trim_pct": 0.10,
    "rsi_period": 14,
    "rsi_oversold": 35,
    "rsi_overbought": 65,

    # ── Trend filter H1 ──
    "ema_fast": 20,
    "ema_slow": 50,

    # ── Virtual TP (optimise GA 2022-2025) ──
    "tp_base_mult": 1.0,
    "tp_level_bonus": 0.1,
    "tp_level_bonus_cap": 5,
    "min_tp_pips": 20,

    # ── Filtres (optimise GA 2022-2025) ──
    "volatility_lock_ratio": 3.5,
    "session_start_hour": 6,
    "session_end_hour": 21,
    "kill_cooldown_bars": 4,          # 4 barres M15 = 1 heure
    "daily_max_loss_pct": 15.0,

    # ── Execution IC Markets Raw Spread MT5 ──
    "commission_per_lot": 7.0,        # $7 round-turn / lot standard
    "use_dynamic_spread": True,       # utiliser SPREAD_MODEL
    "spread_points": 10,              # fallback si use_dynamic_spread = False
    "min_spacing_pips": 25,

    # ── Slippage (calibre VPS 60-100ms) ──
    "slippage_mean_points": 2,        # mode de la distribution triangulaire
    "slippage_max_points": 8,         # max en conditions normales
    "slippage_news_max_points": 20,   # max pendant news high-impact
    "random_seed": 42,                # reproductibilite

    # ── Swap ──
    "use_swap": True,
    "swap_triple_day": 2,             # mercredi = dayofweek 2 (swap x3)
}

# ---------------------------------------------------------------------------
# Specifications des paires (contract size, point, pip, tick_value)
# ---------------------------------------------------------------------------
PAIR_SPECS = {
    "EURGBP": {"contract_size": 100_000, "point": 0.00001, "pip": 0.0001, "tick_value": 1.27},
    "AUDNZD": {"contract_size": 100_000, "point": 0.00001, "pip": 0.0001, "tick_value": 0.62},
    "NZDCAD": {"contract_size": 100_000, "point": 0.00001, "pip": 0.0001, "tick_value": 0.73},
}

# Taux de change par defaut pour tick_value (mettre a jour ou charger dynamiquement)
# tick_value = point x contract_size x quote_to_usd_rate
# Pour EURGBP (quote=GBP), tick_value ~ 1.27 (GBP/USD)
# Pour AUDNZD (quote=NZD), tick_value ~ 0.62 (NZD/USD)
# Pour NZDCAD (quote=CAD), tick_value ~ 0.73 (1/USD_CAD)
QUOTE_CURRENCY_RATES = {
    "EURGBP": 1.27,
    "AUDNZD": 0.62,
    "NZDCAD": 0.73,
}

# ---------------------------------------------------------------------------
# Journal — seuils d'affichage
# ---------------------------------------------------------------------------
JOURNAL_BLOCK_LOG_INITIAL = 3         # premiers blocages logges
JOURNAL_BLOCK_LOG_INTERVAL = 100      # puis chaque N-ieme blocage

# ---------------------------------------------------------------------------
# Charts — valeurs par defaut
# ---------------------------------------------------------------------------
CHART_DISTRIBUTION_BINS = 60          # bins pour l'histogramme P/L
CHART_MC_DISTRIBUTION_BINS = 80       # bins pour l'histogramme Monte Carlo
CHART_PF_DISPLAY_CAP = 10.0           # cap du Profit Factor pour affichage WFA

# ---------------------------------------------------------------------------
# Walk-Forward — cap du Profit Factor pour les moyennes
# ---------------------------------------------------------------------------
WFA_PF_CAP = 100.0                    # evite que inf fausse la moyenne

# ---------------------------------------------------------------------------
# Spread dynamique — calibre IC Markets Raw Spread
# ---------------------------------------------------------------------------
SPREAD_MODEL = {
    "EURGBP": {
        "base_points": 8,             # avg ~0.8 pips (raw spread)
        "asian_mult": 2.5,            # spread x2.5 en session asiatique
        "london_open_mult": 1.5,      # hausse ouverture London
        "news_mult": 4.0,             # spread x4 pendant les news
        "min_points": 0,              # minimum 0.0 pips
    },
    "AUDNZD": {
        "base_points": 8,             # avg ~0.8 pips
        "asian_mult": 1.5,            # natif session asiatique
        "london_open_mult": 1.3,
        "news_mult": 3.5,
        "min_points": 0,
    },
    "NZDCAD": {
        "base_points": 12,            # avg ~1.2 pips (moins liquide)
        "asian_mult": 2.0,
        "london_open_mult": 1.5,
        "news_mult": 4.0,
        "min_points": 2,              # rarement sous 0.2 pips
    },
}

# ---------------------------------------------------------------------------
# Swap overnight — points MT5 par lot par nuit (IC Markets)
# Changent avec les taux directeurs — mettre a jour depuis MT5 regulierement.
# Surcharge possible via swap_rates.json (prioritaire si present).
# ---------------------------------------------------------------------------
_DEFAULT_SWAP_RATES = {
    "EURGBP": {"long": -4.78, "short": 1.06},
    "AUDNZD": {"long": -3.50, "short": -1.20},
    "NZDCAD": {"long": -2.80, "short": -3.10},
}

SWAP_RATES_FILE = "swap_rates.json"


def _load_swap_rates() -> dict:
    """Charge les swap rates depuis JSON externe si disponible."""
    if os.path.exists(SWAP_RATES_FILE):
        try:
            with open(SWAP_RATES_FILE, encoding="utf-8") as f:
                rates = json.load(f)
            logger.info("Swap rates charges depuis %s", SWAP_RATES_FILE)
            return rates
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Erreur lecture %s: %s — utilisation des defauts", SWAP_RATES_FILE, exc)
    return _DEFAULT_SWAP_RATES


SWAP_RATES = _load_swap_rates()

# ---------------------------------------------------------------------------
# Suffixe broker (optionnel — detection automatique par defaut)
# Decommenter et ajuster si la detection automatique echoue.
# ---------------------------------------------------------------------------
BROKER_SUFFIX = ""  # vide = detection automatique (ex: ".raw", "m")
# Mapping individuel (prioritaire sur BROKER_SUFFIX si defini) :
BROKER_SYMBOL_MAP = None  # dict[str, str] ou None = detection automatique
# Exemple :
# BROKER_SYMBOL_MAP = {
#     "EURGBP": "EURGBP.raw",
#     "AUDNZD": "AUDNZD.raw",
#     "NZDCAD": "NZDCAD.raw",
# }

# ---------------------------------------------------------------------------
# News filter — fichier CSV de blackout (optionnel)
# ---------------------------------------------------------------------------
NEWS_BLACKOUT_FILE = "news_blackout.csv"
