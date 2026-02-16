"""
Force le telechargement de l'historique MT5 pour toutes les paires du EA.

Usage : python force_download_history.py
MT5 doit etre ouvert et connecte au broker.
"""

import os
import pickle
import sys
import time
from datetime import datetime, timedelta

import numpy as np

try:
    import MetaTrader5 as mt5
except ImportError:
    print("MetaTrader5 non installe. pip install MetaTrader5")
    sys.exit(1)

# ── Configuration ──────────────────────────────────────────────────────────

SYMBOLS = ["AUDNZD", "EURGBP", "NZDCAD"]
TIMEFRAMES = {
    "M15": mt5.TIMEFRAME_M15,
    "H1": mt5.TIMEFRAME_H1,
}
DATE_FROM = datetime(2022, 1, 1)
DATE_TO = datetime.now()
CHUNK_MONTHS = 6
PAUSE_SECONDS = 2
RETRY_PAUSE = 5
CACHE_DIR = "ohlc_cache"
MIN_BARS_M15 = 50_000  # ~2 ans de M15
MIN_BARS_H1 = 12_000   # ~2 ans de H1


# ── Resolution de symbole (suffixes broker) ────────────────────────────────

def resolve_symbol(base: str) -> str | None:
    """Trouve le nom exact du symbole chez le broker."""
    info = mt5.symbol_info(base)
    if info is not None:
        if not info.visible:
            mt5.symbol_select(base, True)
        return base

    suffixes = [".raw", "m", ".", "-raw", "-ECN", ".ecn", ".pro"]
    for suf in suffixes:
        candidate = base + suf
        info = mt5.symbol_info(candidate)
        if info is not None:
            if not info.visible:
                mt5.symbol_select(candidate, True)
            return candidate

    # Recherche pattern dans tous les symboles
    all_syms = mt5.symbols_get()
    if all_syms:
        base_upper = base.upper()
        candidates = [s.name for s in all_syms if s.name.upper().startswith(base_upper)]
        if candidates:
            best = min(candidates, key=len)
            info = mt5.symbol_info(best)
            if info and not info.visible:
                mt5.symbol_select(best, True)
            return best

    return None


# ── Telechargement par chunks ──────────────────────────────────────────────

def download_chunks(broker_sym: str, tf_const: int, tf_name: str,
                    date_from: datetime, date_to: datetime) -> np.ndarray | None:
    """Telecharge l'historique par morceaux de CHUNK_MONTHS mois."""
    all_rates = []
    chunk_start = date_from
    chunk_num = 0

    while chunk_start < date_to:
        # Chunk de 6 mois
        chunk_end = chunk_start + timedelta(days=CHUNK_MONTHS * 30)
        if chunk_end > date_to:
            chunk_end = date_to

        chunk_num += 1
        rates = mt5.copy_rates_range(broker_sym, tf_const, chunk_start, chunk_end)

        if rates is None or len(rates) == 0:
            # Retry une fois apres 5 secondes
            err = mt5.last_error()
            print(f"    Chunk {chunk_start.strftime('%Y-%m')} -> {chunk_end.strftime('%Y-%m')}: "
                  f"vide (err={err}), retry dans {RETRY_PAUSE}s...")
            time.sleep(RETRY_PAUSE)
            rates = mt5.copy_rates_range(broker_sym, tf_const, chunk_start, chunk_end)

        if rates is not None and len(rates) > 0:
            all_rates.append(rates)
            first = datetime.utcfromtimestamp(rates["time"][0]).strftime("%Y-%m-%d")
            last = datetime.utcfromtimestamp(rates["time"][-1]).strftime("%Y-%m-%d")
            print(f"    Chunk {chunk_start.strftime('%Y-%m')} -> "
                  f"{chunk_end.strftime('%Y-%m')}: {len(rates)} barres "
                  f"({first} -> {last})")
        else:
            err = mt5.last_error()
            print(f"    Chunk {chunk_start.strftime('%Y-%m')} -> "
                  f"{chunk_end.strftime('%Y-%m')}: ECHEC (err={err})")

        chunk_start = chunk_end
        time.sleep(PAUSE_SECONDS)

    if not all_rates:
        return None

    combined = np.concatenate(all_rates)
    # Deduplicate
    _, unique_idx = np.unique(combined["time"], return_index=True)
    combined = combined[np.sort(unique_idx)]
    return combined


# ── Main ───────────────────────────────────────────────────────────────────

def main() -> None:
    print("=== Force Download MT5 History ===\n")

    if not mt5.initialize():
        print(f"mt5.initialize() ECHEC: {mt5.last_error()}")
        print("Assurez-vous que MetaTrader 5 est ouvert et connecte.")
        sys.exit(1)

    info = mt5.account_info()
    if info:
        print(f"Serveur : {info.server}")
        print(f"Compte  : {info.login}")
        print(f"Broker  : {info.company}")
    print(f"Periode : {DATE_FROM.strftime('%Y-%m-%d')} -> {DATE_TO.strftime('%Y-%m-%d')}")
    print()

    # Resoudre les symboles
    symbol_map: dict[str, str] = {}
    for sym in SYMBOLS:
        broker_sym = resolve_symbol(sym)
        if broker_sym is None:
            print(f"  {sym}: INTROUVABLE chez le broker")
        else:
            suffix = f" (-> {broker_sym})" if broker_sym != sym else ""
            print(f"  {sym}{suffix}: OK")
            symbol_map[sym] = broker_sym
    print()

    if not symbol_map:
        print("Aucun symbole trouve. Verifiez Market Watch.")
        mt5.shutdown()
        sys.exit(1)

    # Creer le dossier cache
    os.makedirs(CACHE_DIR, exist_ok=True)

    # Telecharger
    report: list[dict] = []
    task_num = 0
    total_tasks = len(symbol_map) * len(TIMEFRAMES)

    for canonical, broker_sym in symbol_map.items():
        # Activer le symbole
        mt5.symbol_select(broker_sym, True)
        time.sleep(1)

        for tf_name, tf_const in TIMEFRAMES.items():
            task_num += 1
            print(f"[{task_num}/{total_tasks}] {canonical} {tf_name} "
                  f"(broker: {broker_sym})...")

            data = download_chunks(broker_sym, tf_const, tf_name, DATE_FROM, DATE_TO)

            if data is None or len(data) == 0:
                print(f"  ECHEC: aucune donnee recuperee\n")
                report.append({
                    "symbol": canonical, "tf": tf_name,
                    "bars": 0, "first": "-", "last": "-", "ok": False,
                })
                continue

            first_dt = datetime.utcfromtimestamp(data["time"][0])
            last_dt = datetime.utcfromtimestamp(data["time"][-1])
            n_bars = len(data)

            min_bars = MIN_BARS_M15 if tf_name == "M15" else MIN_BARS_H1
            ok = n_bars >= min_bars

            tag = "OK" if ok else "INSUFFISANT"
            print(f"  Total: {n_bars} barres | "
                  f"{first_dt.strftime('%Y-%m-%d')} -> {last_dt.strftime('%Y-%m-%d')} "
                  f"{tag}\n")

            report.append({
                "symbol": canonical, "tf": tf_name,
                "bars": n_bars,
                "first": first_dt.strftime("%Y-%m-%d"),
                "last": last_dt.strftime("%Y-%m-%d"),
                "ok": ok,
            })

            # Sauvegarder en cache pickle
            cache_file = os.path.join(CACHE_DIR, f"{canonical}_{tf_name}.pkl")
            with open(cache_file, "wb") as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"  Cache: {cache_file}")
            print()

    # ── Rapport final ──────────────────────────────────────────────────
    print("=" * 60)
    print("  RAPPORT FINAL")
    print("=" * 60)

    all_ok = True
    for r in report:
        tag = "OK" if r["ok"] else "ECHEC"
        print(f"  {r['symbol']:8s} {r['tf']:3s}: {r['bars']:6d} barres "
              f"({r['first']} -> {r['last']}) {tag}")
        if not r["ok"]:
            all_ok = False

    print()
    if all_ok:
        print("  Toutes les donnees sont pretes pour le backtest.")
    else:
        print("  Certaines paires ont un historique insuffisant.")
        print("  Solutions :")
        print("    1. MT5 -> Outils -> Options -> Graphiques -> Max barres: Unlimited")
        print("    2. Ouvrir un graphique M15 de la paire et scroller a gauche")
        print("    3. MT5 -> Outils -> Centre d'historique (F2) -> Telecharger")
    print("=" * 60)

    # Ne PAS faire mt5.shutdown() — l'utilisateur lance le backtest apres
    print("\nMT5 reste connecte (pret pour le backtest).")


if __name__ == "__main__":
    main()
