"""
Journal de trading — Trace chaque decision du bot pendant le backtest.

Enregistre :
  - Chaque ouverture / ajout de niveau / fermeture de basket
  - Les raisons de blocage (filtres, cooldown, etc.)
  - L'etat complet du basket a chaque evenement
  - Les indicateurs au moment de la decision
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from .config import JOURNAL_BLOCK_LOG_INITIAL, JOURNAL_BLOCK_LOG_INTERVAL

logger = logging.getLogger(__name__)


@dataclass
class JournalEntry:
    """Un evenement dans le journal."""
    time: datetime
    symbol: str
    event: str           # OPEN, ADD_LEVEL, CLOSE_TP, CLOSE_KILL, BLOCKED, etc.
    direction: str       # BUY / SELL / —
    detail: str          # Description lisible
    # Etat du basket
    level: int = 0
    lot: float = 0.0
    total_volume: float = 0.0
    p_avg: float = 0.0
    entry_price: float = 0.0
    close_price: float = 0.0
    # Indicateurs
    rsi: float = 0.0
    atr: float = 0.0
    grid_spacing: float = 0.0
    virtual_tp: float = 0.0
    # P/L
    floating_pnl: float = 0.0
    realized_pnl: float = 0.0
    balance: float = 0.0
    equity: float = 0.0
    # Filtres
    filter_info: str = ""


class TradeJournal:
    """Journal de trading pour le backtester."""

    def __init__(self) -> None:
        """Initialise un journal de trading vide."""
        self.entries: list[JournalEntry] = []
        self._block_counts: dict[str, int] = {}

    def log(self, **kwargs: object) -> None:
        """Ajoute une entree au journal."""
        self.entries.append(JournalEntry(**kwargs))

    def log_block(
        self,
        time: datetime,
        symbol: str,
        reason: str,
        detail: str = "",
        rsi: float = 0.0,
        atr: float = 0.0,
        balance: float = 0.0,
        equity: float = 0.0,
    ) -> None:
        """Enregistre un blocage (filtre actif)."""
        key = f"{symbol}_{reason}"
        self._block_counts[key] = self._block_counts.get(key, 0) + 1
        count = self._block_counts[key]
        if count <= JOURNAL_BLOCK_LOG_INITIAL or count % JOURNAL_BLOCK_LOG_INTERVAL == 0:
            self.entries.append(JournalEntry(
                time=time,
                symbol=symbol,
                event="BLOCKED",
                direction="--",
                detail=f"{reason}: {detail}" if detail else reason,
                rsi=rsi,
                atr=atr,
                balance=balance,
                equity=equity,
                filter_info=reason,
            ))

    def log_open(
        self,
        time: datetime,
        symbol: str,
        direction: str,
        price: float,
        lot: float,
        rsi: float,
        atr: float,
        grid_spacing: float,
        balance: float,
        equity: float,
        trend_info: str = "",
    ) -> None:
        """Enregistre l'ouverture d'un nouveau basket."""
        self.entries.append(JournalEntry(
            time=time,
            symbol=symbol,
            event="OPEN",
            direction=direction,
            detail=f"Ouverture basket {direction} | RSI={rsi:.1f} | {trend_info}",
            level=1,
            lot=lot,
            total_volume=lot,
            p_avg=price,
            entry_price=price,
            rsi=rsi,
            atr=atr,
            grid_spacing=grid_spacing,
            balance=balance,
            equity=equity,
        ))

    def log_add_level(
        self,
        time: datetime,
        symbol: str,
        direction: str,
        price: float,
        lot: float,
        level: int,
        total_volume: float,
        p_avg: float,
        distance: float,
        grid_spacing: float,
        atr: float,
        floating_pnl: float,
        balance: float,
        equity: float,
    ) -> None:
        """Enregistre l'ajout d'un niveau a la grille."""
        self.entries.append(JournalEntry(
            time=time,
            symbol=symbol,
            event="ADD_LEVEL",
            direction=direction,
            detail=f"Niveau {level} | Lot={lot:.3f} | Distance={distance:.5f} | Spacing={grid_spacing:.5f}",
            level=level,
            lot=lot,
            total_volume=total_volume,
            p_avg=p_avg,
            entry_price=price,
            atr=atr,
            grid_spacing=grid_spacing,
            floating_pnl=floating_pnl,
            balance=balance,
            equity=equity,
        ))

    def log_close(
        self,
        time: datetime,
        symbol: str,
        direction: str,
        reason: str,
        close_price: float,
        n_levels: int,
        total_volume: float,
        p_avg: float,
        virtual_tp: float,
        realized_pnl: float,
        balance: float,
        equity: float,
        duration_hours: float = 0.0,
    ) -> None:
        """Enregistre la fermeture d'un basket."""
        event_map = {
            "tp": "CLOSE_TP",
            "kill_switch": "CLOSE_KILL",
            "end": "CLOSE_END",
        }
        pnl_str = f"+{realized_pnl:.2f}" if realized_pnl >= 0 else f"{realized_pnl:.2f}"
        self.entries.append(JournalEntry(
            time=time,
            symbol=symbol,
            event=event_map.get(reason, f"CLOSE_{reason.upper()}"),
            direction=direction,
            detail=(
                f"Fermeture ({reason}) | {n_levels} niveaux | "
                f"Volume={total_volume:.3f} | P/L={pnl_str} | "
                f"Duree={duration_hours:.1f}h"
            ),
            level=n_levels,
            total_volume=total_volume,
            p_avg=p_avg,
            close_price=close_price,
            virtual_tp=virtual_tp,
            realized_pnl=realized_pnl,
            balance=balance,
            equity=equity,
        ))

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def to_dataframe(self) -> pd.DataFrame:
        """Convertit le journal en DataFrame."""
        if not self.entries:
            return pd.DataFrame()
        records = []
        for e in self.entries:
            records.append({
                "Time": e.time,
                "Symbol": e.symbol,
                "Event": e.event,
                "Dir": e.direction,
                "Detail": e.detail,
                "Level": e.level,
                "Lot": e.lot,
                "TotalVol": e.total_volume,
                "P_avg": e.p_avg,
                "EntryPrice": e.entry_price,
                "ClosePrice": e.close_price,
                "RSI": e.rsi,
                "ATR": e.atr,
                "GridSpacing": e.grid_spacing,
                "VirtualTP": e.virtual_tp,
                "FloatPnL": e.floating_pnl,
                "RealPnL": e.realized_pnl,
                "Balance": e.balance,
                "Equity": e.equity,
                "Filter": e.filter_info,
            })
        return pd.DataFrame(records)

    def save_csv(self, filepath: str) -> None:
        """Exporte le journal en CSV."""
        df = self.to_dataframe()
        if df.empty:
            logger.warning("Journal vide, rien a exporter")
            return
        df.to_csv(filepath, index=False, encoding="utf-8-sig")
        logger.info("Journal exporte : %s (%d entrees)", filepath, len(df))

    def print_summary(self) -> None:
        """Affiche un resume du journal dans la console."""
        if not self.entries:
            print("Journal vide.")
            return

        sep = "=" * 80
        print(f"\n{sep}")
        print("  JOURNAL DE TRADING")
        print(sep)

        # Compteurs par type d'evenement
        event_counts: dict[str, int] = {}
        for e in self.entries:
            event_counts[e.event] = event_counts.get(e.event, 0) + 1

        print("\n  Evenements enregistres :")
        event_labels = {
            "OPEN": "Ouvertures de basket",
            "ADD_LEVEL": "Ajouts de niveaux",
            "CLOSE_TP": "Fermetures TP",
            "CLOSE_KILL": "Fermetures Kill Switch",
            "CLOSE_END": "Fermetures fin de backtest",
            "BLOCKED": "Signaux bloques",
        }
        for event, count in sorted(event_counts.items()):
            label = event_labels.get(event, event)
            print(f"    {label:<30} : {count:>6}")

        # Compteurs de blocage par raison
        if self._block_counts:
            print("\n  Raisons de blocage :")
            reason_totals: dict[str, int] = {}
            for key, count in self._block_counts.items():
                reason = key.split("_", 1)[-1] if "_" in key else key
                reason_totals[reason] = reason_totals.get(reason, 0) + count
            for reason, count in sorted(reason_totals.items(),
                                         key=lambda x: -x[1]):
                print(f"    {reason:<30} : {count:>6}")

        print(sep)

    def print_trades(self, max_trades: int = 50) -> None:
        """Affiche les trades (ouvertures + fermetures) de maniere lisible."""
        trade_events = [
            e for e in self.entries
            if e.event in ("OPEN", "ADD_LEVEL", "CLOSE_TP",
                           "CLOSE_KILL", "CLOSE_END")
        ]

        if not trade_events:
            print("Aucun trade dans le journal.")
            return

        sep = "-" * 100
        print(f"\n{'':=<100}")
        print("  DETAIL DES TRADES")
        print(f"{'':=<100}")

        displayed = 0
        current_basket = None

        for e in trade_events:
            if e.event == "OPEN":
                if current_basket is not None:
                    print(sep)
                current_basket = e.symbol
                print(sep)
                print(
                    f"  [{e.time.strftime('%Y-%m-%d %H:%M')}] "
                    f"{e.symbol} {e.direction} -- OUVERTURE"
                )
                print(
                    f"    Prix: {e.entry_price:.5f} | Lot: {e.lot:.3f} | "
                    f"RSI: {e.rsi:.1f} | ATR: {e.atr:.5f} | "
                    f"Spacing: {e.grid_spacing:.5f}"
                )
                print(
                    f"    Balance: {e.balance:.2f} | Equity: {e.equity:.2f}"
                )

            elif e.event == "ADD_LEVEL":
                print(
                    f"    [{e.time.strftime('%Y-%m-%d %H:%M')}] "
                    f"+Niveau {e.level} | Prix: {e.entry_price:.5f} | "
                    f"Lot: {e.lot:.3f} | P_avg: {e.p_avg:.5f} | "
                    f"Float: {e.floating_pnl:+.2f}"
                )

            elif e.event.startswith("CLOSE"):
                reason_map = {
                    "CLOSE_TP": "TAKE PROFIT",
                    "CLOSE_KILL": "KILL SWITCH",
                    "CLOSE_END": "FIN BACKTEST",
                }
                reason_label = reason_map.get(e.event, e.event)
                pnl_str = f"+{e.realized_pnl:.2f}" if e.realized_pnl >= 0 else f"{e.realized_pnl:.2f}"
                result_icon = "[+]" if e.realized_pnl >= 0 else "[-]"

                print(
                    f"  [{e.time.strftime('%Y-%m-%d %H:%M')}] "
                    f"{result_icon} FERMETURE ({reason_label})"
                )
                print(
                    f"    Prix: {e.close_price:.5f} | P_avg: {e.p_avg:.5f} | "
                    f"TP: {e.virtual_tp:.5f}"
                )
                print(
                    f"    Niveaux: {e.level} | Volume: {e.total_volume:.3f} | "
                    f"P/L: {pnl_str} | Balance: {e.balance:.2f}"
                )

                displayed += 1
                if displayed >= max_trades:
                    remaining = len([
                        x for x in trade_events[trade_events.index(e):]
                        if x.event.startswith("CLOSE")
                    ]) - 1
                    if remaining > 0:
                        print(f"\n  ... et {remaining} trades restants")
                    break

        print(f"{'':=<100}")
