#!/usr/bin/env python3
"""
Verification des fichiers de donnees Parquet/CSV.

Affiche un rapport : nombre de barres, plage de dates, trous eventuels.

Usage:
    python check_data.py
    python check_data.py --data-dir ./data --symbols EURGBP AUDNZD NZDCAD
"""

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd


SYMBOLS = ["EURGBP", "AUDNZD", "NZDCAD"]
TIMEFRAMES = ["M15", "H1"]

# Duree attendue d'une barre en secondes
TF_SECONDS = {"M15": 900, "H1": 3600}

# Seuil pour detecter un trou (en nombre de barres manquantes)
GAP_THRESHOLD = 10


def check_file(filepath: Path, tf: str) -> dict:
    """Verifie un fichier de donnees et retourne un rapport."""
    report = {"file": str(filepath), "exists": False}

    if not filepath.exists():
        return report

    report["exists"] = True

    if filepath.suffix == ".parquet":
        df = pd.read_parquet(filepath)
    else:
        df = pd.read_csv(filepath)

    report["rows"] = len(df)

    if df.empty:
        report["error"] = "fichier vide"
        return report

    # Convertir time
    if df["time"].dtype == object:
        df["time"] = pd.to_datetime(df["time"]).astype(int) // 10**9
    elif df["time"].dtype in ("float64", "float32"):
        df["time"] = df["time"].astype(int)

    report["first"] = datetime.fromtimestamp(df["time"].iloc[0]).strftime("%Y-%m-%d")
    report["last"] = datetime.fromtimestamp(df["time"].iloc[-1]).strftime("%Y-%m-%d")

    # Verifier les colonnes requises
    required = {"time", "open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        report["missing_columns"] = list(missing)

    # Detecter les doublons
    dups = df["time"].duplicated().sum()
    report["duplicates"] = int(dups)

    # Detecter les trous
    bar_sec = TF_SECONDS.get(tf, 900)
    diffs = df["time"].diff().dropna()
    big_gaps = diffs[diffs > bar_sec * GAP_THRESHOLD]
    report["gaps"] = len(big_gaps)

    if len(big_gaps) > 0:
        # Top 5 plus gros trous
        top_gaps = big_gaps.nlargest(5)
        gap_details = []
        for idx, gap_sec in top_gaps.items():
            gap_start = datetime.fromtimestamp(df["time"].iloc[idx - 1])
            gap_end = datetime.fromtimestamp(df["time"].iloc[idx])
            gap_bars = int(gap_sec // bar_sec)
            gap_details.append(
                f"{gap_start.strftime('%Y-%m-%d %H:%M')} -> "
                f"{gap_end.strftime('%Y-%m-%d %H:%M')} ({gap_bars} barres)"
            )
        report["top_gaps"] = gap_details

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verifier les donnees OHLC")
    parser.add_argument("--data-dir", default="./data", help="Dossier des donnees")
    parser.add_argument("--symbols", nargs="+", default=SYMBOLS, help="Symboles")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    print("=" * 65)
    print("  VERIFICATION DES DONNEES")
    print("=" * 65)
    print(f"  Dossier : {data_dir.absolute()}")
    print()

    all_ok = True

    for symbol in args.symbols:
        for tf in TIMEFRAMES:
            # Preferer Parquet, fallback CSV
            pq_path = data_dir / f"{symbol}_{tf}.parquet"
            csv_path = data_dir / f"{symbol}_{tf}.csv"
            filepath = pq_path if pq_path.exists() else csv_path

            report = check_file(filepath, tf)

            if not report["exists"]:
                print(f"  {symbol:8s} {tf:3s}: MANQUANT")
                all_ok = False
                continue

            status = "OK"
            notes = []

            if report.get("duplicates", 0) > 0:
                notes.append(f"{report['duplicates']} doublons")

            if report.get("gaps", 0) > 0:
                notes.append(f"{report['gaps']} trous")

            if report.get("missing_columns"):
                notes.append(f"colonnes manquantes: {report['missing_columns']}")
                status = "WARN"

            if notes:
                status = "WARN"

            suffix = f" [{', '.join(notes)}]" if notes else ""
            print(
                f"  {symbol:8s} {tf:3s}: {report['rows']:>8,d} barres  "
                f"{report['first']} -> {report['last']}  {status}{suffix}"
            )

            # Afficher les trous si presentes
            if report.get("top_gaps"):
                for gap in report["top_gaps"]:
                    print(f"             trou: {gap}")

    print()
    if all_ok:
        print("  Toutes les donnees sont presentes!")
    else:
        print("  Certains fichiers manquent. Lancez: python download_data.py")
    print("=" * 65)


if __name__ == "__main__":
    main()
