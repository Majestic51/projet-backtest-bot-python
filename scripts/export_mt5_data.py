"""
Exporte les donnees OHLC depuis MT5 en Parquet/CSV pour utilisation offline.

Usage :
    python scripts/export_mt5_data.py
    python scripts/export_mt5_data.py --format csv --output-dir ./data
    python scripts/export_mt5_data.py --pairs EURGBP AUDNZD --from 2020-01-01
"""

import argparse
import os
import sys
from datetime import datetime

# Ajouter le parent au path pour import du package analysis
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.config import PAIRS


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MT5 OHLC data")
    parser.add_argument("--pairs", nargs="+", default=list(PAIRS.keys()),
                        help="Paires a exporter (defaut: toutes)")
    parser.add_argument("--from", dest="date_from", default="2020-01-01",
                        help="Date de debut (YYYY-MM-DD)")
    parser.add_argument("--to", dest="date_to", default=None,
                        help="Date de fin (YYYY-MM-DD, defaut: maintenant)")
    parser.add_argument("--output-dir", default="./data",
                        help="Repertoire de sortie")
    parser.add_argument("--format", choices=["parquet", "csv", "both"],
                        default="parquet", help="Format de sortie")
    args = parser.parse_args()

    import MetaTrader5 as mt5
    import numpy as np
    import pandas as pd

    if not mt5.initialize():
        print("Erreur: impossible d'initialiser MT5")
        print("Assurez-vous que MetaTrader 5 est ouvert et connecte.")
        sys.exit(1)

    date_from = datetime.strptime(args.date_from, "%Y-%m-%d")
    date_to = datetime.strptime(args.date_to, "%Y-%m-%d") if args.date_to else datetime.now()

    os.makedirs(args.output_dir, exist_ok=True)

    timeframes = {
        "M15": mt5.TIMEFRAME_M15,
        "H1": mt5.TIMEFRAME_H1,
    }

    for sym in args.pairs:
        for tf_name, tf_const in timeframes.items():
            print(f"  Export {sym} {tf_name}...", end=" ")

            from dateutil.relativedelta import relativedelta
            all_rates = []
            chunk_start = date_from
            while chunk_start < date_to:
                chunk_end = min(chunk_start + relativedelta(years=1), date_to)
                rates = mt5.copy_rates_range(sym, tf_const, chunk_start, chunk_end)
                if rates is not None and len(rates) > 1:
                    all_rates.append(rates)
                chunk_start = chunk_end

            if not all_rates:
                print("SKIP (pas de donnees)")
                continue

            combined = np.concatenate(all_rates)
            _, unique_idx = np.unique(combined["time"], return_index=True)
            combined = combined[np.sort(unique_idx)]

            df = pd.DataFrame(combined)
            base = os.path.join(args.output_dir, f"{sym}_{tf_name}")

            if args.format in ("parquet", "both"):
                df.to_parquet(f"{base}.parquet", index=False)
                print(f"{len(df)} barres → {base}.parquet", end="")

            if args.format in ("csv", "both"):
                df.to_csv(f"{base}.csv", index=False)
                if args.format == "both":
                    print(f" + .csv")
                else:
                    print(f"{len(df)} barres → {base}.csv")
            else:
                print()

    mt5.shutdown()
    print(f"\nExport termine dans {args.output_dir}/")


if __name__ == "__main__":
    main()
