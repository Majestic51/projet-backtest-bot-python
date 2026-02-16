#!/usr/bin/env python3
"""
Telecharge les donnees OHLC depuis Dukascopy (gratuit, sans compte).
Sauvegarde en Parquet + CSV dans ./data/

Usage:
    python download_data.py
    python download_data.py --symbols EURGBP AUDNZD --from 2023-01-01
    python download_data.py --symbols EURGBP --from 2022-01-01 --to 2025-01-01
"""

import argparse
import json
import logging
import random
import string
import time as _time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Mapping symboles -> instruments Dukascopy ──
DUKASCOPY_INSTRUMENTS = {
    "EURGBP": "EUR/GBP",
    "AUDNZD": "AUD/NZD",
    "NZDCAD": "NZD/CAD",
}

# ── Timeframes ──
TIMEFRAMES = {
    "M15": "15MIN",
    "H1": "1HOUR",
}

# ── Constantes ──
API_URL = "https://freeserv.dukascopy.com/2.0/index.php"
BATCH_SIZE = 10_000  # barres par requete (max 30000)
PAUSE_BETWEEN_REQUESTS = 0.5  # secondes
RETRY_PAUSE = 3
MAX_RETRIES = 5


def _make_jsonp() -> str:
    """Genere un callback JSONP aleatoire."""
    chars = string.ascii_letters + string.digits
    return f"_cb_{''.join(random.choices(chars, k=12))}"


def _fetch_batch(
    instrument: str,
    interval: str,
    offer_side: str,
    cursor_ms: int,
    limit: int = BATCH_SIZE,
) -> list[list]:
    """Fetch un batch de barres depuis l'API Dukascopy.

    Args:
        instrument: Nom Dukascopy (ex: "EUR/GBP").
        interval: Intervalle (ex: "15MIN", "HOUR_1").
        offer_side: "BID" ou "ASK".
        cursor_ms: Timestamp de depart en millisecondes.
        limit: Nombre de barres a recuperer.

    Returns:
        Liste de [timestamp_ms, open, high, low, close, volume].
    """
    jsonp = _make_jsonp()

    params = {
        "path": "chart/json3",
        "splits": "true",
        "stocks": "true",
        "time_direction": "N",
        "jsonp": jsonp,
        "last_update": str(cursor_ms),
        "offer_side": offer_side,
        "instrument": instrument,
        "interval": interval,
        "limit": str(limit),
    }

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"
        ),
        "Referer": "https://freeserv.dukascopy.com/",
    }

    resp = requests.get(API_URL, headers=headers, params=params, timeout=30)
    resp.raise_for_status()

    text = resp.text.removeprefix(f"{jsonp}(").removesuffix(");")
    data = json.loads(text)

    # Filtrer les None (l'API en retourne parfois)
    return [row for row in data if row is not None]


def download_symbol_timeframe(
    symbol: str,
    tf_name: str,
    date_from: datetime,
    date_to: datetime,
    output_dir: Path,
) -> pd.DataFrame | None:
    """Telecharge les donnees OHLC pour un symbole et un timeframe.

    Telecharge par batches de BATCH_SIZE barres en paginant via le cursor.

    Returns:
        DataFrame avec colonnes [time, open, high, low, close, volume] ou None.
    """
    instrument = DUKASCOPY_INSTRUMENTS.get(symbol)
    if instrument is None:
        logger.error("Symbole %s non supporte par Dukascopy", symbol)
        return None

    interval = TIMEFRAMES.get(tf_name)
    if interval is None:
        logger.error("Timeframe %s non supporte", tf_name)
        return None

    logger.info(
        "[%s %s] Telechargement %s -> %s...",
        symbol, tf_name, date_from.date(), date_to.date(),
    )

    end_ms = int(date_to.timestamp() * 1000)
    cursor_ms = int(date_from.timestamp() * 1000)
    all_rows: list[list] = []
    batch_num = 0
    retries = 0

    while cursor_ms < end_ms:
        batch_num += 1

        try:
            rows = _fetch_batch(instrument, interval, "BID", cursor_ms)

            if not rows:
                # Pas de donnees — avancer de 30 jours
                cursor_ms += 30 * 24 * 3600 * 1000
                logger.info(
                    "  Batch %d: vide, avance au %s",
                    batch_num,
                    datetime.fromtimestamp(cursor_ms / 1000).strftime("%Y-%m-%d"),
                )
                retries = 0
                continue

            # Filtrer les barres dans la plage
            prev_count = len(all_rows)
            for row in rows:
                if row[0] >= int(date_from.timestamp() * 1000) and row[0] <= end_ms:
                    all_rows.append(row)

            new_bars = len(all_rows) - prev_count

            # Avancer le cursor a la derniere barre + 1ms
            cursor_ms = rows[-1][0] + 1

            # Detecter la fin : si le batch ne retourne que des barres deja vues
            # ou tres peu de nouvelles barres, on a atteint la fin des donnees
            if len(rows) <= 5 and new_bars <= 1:
                logger.info(
                    "  Batch %d: fin des donnees detectee (%d barres total)",
                    batch_num, len(all_rows),
                )
                break

            if batch_num % 10 == 0 or len(all_rows) % 5000 < BATCH_SIZE:
                current_date = datetime.fromtimestamp(rows[-1][0] / 1000)
                logger.info(
                    "  Batch %d: %d barres total, cursor: %s",
                    batch_num, len(all_rows), current_date.strftime("%Y-%m-%d"),
                )

            retries = 0
            _time.sleep(PAUSE_BETWEEN_REQUESTS)

        except requests.RequestException as e:
            retries += 1
            if retries > MAX_RETRIES:
                logger.error(
                    "  Batch %d: echec apres %d tentatives: %s",
                    batch_num, MAX_RETRIES, e,
                )
                break
            logger.warning(
                "  Batch %d: erreur (%s), retry %d/%d dans %ds...",
                batch_num, e, retries, MAX_RETRIES, RETRY_PAUSE,
            )
            _time.sleep(RETRY_PAUSE)

    if not all_rows:
        logger.error("[%s %s] Aucune donnee telechargee!", symbol, tf_name)
        return None

    # Construire le DataFrame
    df = pd.DataFrame(all_rows, columns=["time", "open", "high", "low", "close", "volume"])

    # Convertir timestamp ms -> secondes (format MT5)
    df["time"] = (df["time"] // 1000).astype(np.int64)

    # Supprimer les doublons
    df.drop_duplicates(subset="time", keep="first", inplace=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Sauvegarder
    parquet_path = output_dir / f"{symbol}_{tf_name}.parquet"
    csv_path = output_dir / f"{symbol}_{tf_name}.csv"

    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)

    first_dt = pd.Timestamp(df["time"].iloc[0], unit="s")
    last_dt = pd.Timestamp(df["time"].iloc[-1], unit="s")

    logger.info(
        "[%s %s] %d barres | %s -> %s | Sauve: %s",
        symbol, tf_name, len(df),
        first_dt.strftime("%Y-%m-%d"), last_dt.strftime("%Y-%m-%d"),
        parquet_path,
    )

    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Telecharger donnees OHLC Dukascopy",
    )
    parser.add_argument(
        "--symbols", nargs="+", default=["EURGBP", "AUDNZD", "NZDCAD"],
        help="Symboles a telecharger",
    )
    parser.add_argument(
        "--from", dest="date_from", default="2022-01-01",
        help="Date de debut (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--to", dest="date_to", default=None,
        help="Date de fin (defaut: aujourd'hui)",
    )
    parser.add_argument(
        "--output", default="./data",
        help="Dossier de sortie",
    )

    args = parser.parse_args()

    date_from = datetime.strptime(args.date_from, "%Y-%m-%d")
    date_to = (
        datetime.strptime(args.date_to, "%Y-%m-%d")
        if args.date_to
        else datetime.now()
    )
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("DUKASCOPY DATA DOWNLOADER")
    logger.info("=" * 60)
    logger.info("Symboles : %s", ", ".join(args.symbols))
    logger.info("Periode  : %s -> %s", date_from.date(), date_to.date())
    logger.info("Sortie   : %s", output_dir.absolute())
    logger.info("=" * 60)
    print()

    report: list[dict] = []

    for symbol in args.symbols:
        for tf_name in TIMEFRAMES:
            df = download_symbol_timeframe(
                symbol=symbol,
                tf_name=tf_name,
                date_from=date_from,
                date_to=date_to,
                output_dir=output_dir,
            )

            if df is not None:
                first = pd.Timestamp(df["time"].iloc[0], unit="s")
                last = pd.Timestamp(df["time"].iloc[-1], unit="s")
                report.append({
                    "symbol": symbol, "tf": tf_name,
                    "bars": len(df),
                    "from": str(first.date()),
                    "to": str(last.date()),
                    "ok": True,
                })
            else:
                report.append({
                    "symbol": symbol, "tf": tf_name,
                    "bars": 0, "from": "-", "to": "-", "ok": False,
                })

        print()

    # Rapport final
    print()
    print("=" * 60)
    print("  RAPPORT FINAL")
    print("=" * 60)
    for r in report:
        tag = "OK" if r["ok"] else "ECHEC"
        print(
            f"  {r['symbol']:8s} {r['tf']:3s}: {r['bars']:>7,d} barres "
            f"({r['from']} -> {r['to']}) {tag}"
        )

    print()
    if all(r["ok"] for r in report):
        print("  Toutes les donnees sont pretes!")
        print(f"  Dossier: {output_dir.absolute()}")
        print()
        print("  Lancer le backtest avec:")
        print("    python -m analysis --backtest --all --from-date 2022-01-01 --no-charts")
    else:
        print("  Certaines donnees manquent — verifiez les erreurs ci-dessus.")
    print("=" * 60)


if __name__ == "__main__":
    main()
