"""
Import des résultats de backtest MT5 Strategy Tester.

Supporte les formats :
  - XML  : Export "Report" depuis l'onglet Deals du Strategy Tester
  - HTML : Rapport HTML du Strategy Tester
  - CSV  : Export tabulaire (séparateur tab ou point-virgule)
"""

import logging
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DEAL_ENTRY_IN, DEAL_ENTRY_OUT, DEAL_TYPE_BUY, DEAL_TYPE_SELL

logger = logging.getLogger(__name__)


def import_backtest(filepath: str) -> pd.DataFrame:
    """Importe un fichier de backtest MT5 et retourne un DataFrame de deals.

    Détecte automatiquement le format (XML, HTML, CSV/TSV).

    Le DataFrame retourné a les mêmes colonnes que mt5_connector.get_deals() :
    ticket, time, type, entry, magic, volume, price,
    commission, swap, profit, symbol, comment, net_profit

    Args:
        filepath: Chemin vers le fichier exporté depuis MT5 Strategy Tester.

    Returns:
        DataFrame de deals, prêt pour trade_parser.group_deals_into_cycles().
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Fichier non trouvé : {filepath}")

    suffix = path.suffix.lower()
    content = path.read_text(encoding="utf-8", errors="replace")

    # Essayer aussi utf-16 si utf-8 échoue (MT5 exporte souvent en utf-16)
    if "\x00" in content:
        content = path.read_text(encoding="utf-16", errors="replace")

    if suffix == ".xml":
        df = _parse_xml(content, filepath)
    elif suffix in (".html", ".htm"):
        df = _parse_html(content)
    elif suffix in (".csv", ".tsv", ".txt"):
        df = _parse_csv(filepath)
    else:
        # Tenter de détecter le format par le contenu
        if content.strip().startswith("<?xml") or content.strip().startswith("<"):
            df = _parse_xml(content, filepath)
        elif "<html" in content.lower() or "<table" in content.lower():
            df = _parse_html(content)
        else:
            df = _parse_csv(filepath)

    if df.empty:
        logger.warning("Aucun deal trouvé dans %s", filepath)
        return df

    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    logger.info(
        "Importé %d deals depuis %s (du %s au %s)",
        len(df),
        path.name,
        df["time"].iloc[0].strftime("%Y-%m-%d"),
        df["time"].iloc[-1].strftime("%Y-%m-%d"),
    )
    return df


# ---------------------------------------------------------------------------
# Parseur XML
# ---------------------------------------------------------------------------

def _parse_xml(content: str, filepath: str) -> pd.DataFrame:
    """Parse le format XML du Strategy Tester MT5."""
    try:
        root = ET.fromstring(content)
    except ET.ParseError:
        # Essayer en lisant le fichier directement
        try:
            tree = ET.parse(filepath)
            root = tree.getroot()
        except ET.ParseError as e:
            logger.error("Erreur de parsing XML : %s", e)
            return pd.DataFrame()

    deals = []
    # Chercher les éléments Deal dans différentes structures possibles
    deal_elements = (
        root.findall(".//Deal")
        or root.findall(".//Row")
        or root.findall(".//deal")
        or root.findall(".//*")
    )

    for i, elem in enumerate(deal_elements):
        deal = _extract_deal_from_xml_element(elem, i)
        if deal is not None:
            deals.append(deal)

    if not deals:
        # Essayer un parsing plus souple (tableau XML générique)
        deals = _parse_xml_table(root)

    return _deals_to_dataframe(deals)


def _extract_deal_from_xml_element(elem: ET.Element, index: int) -> dict | None:
    """Extrait un deal depuis un élément XML."""

    def get_val(names: list[str]) -> str | None:
        for name in names:
            child = elem.find(name)
            if child is not None and child.text:
                return child.text.strip()
            val = elem.get(name)
            if val:
                return val.strip()
        return None

    time_str = get_val(["Time", "time", "OpenTime", "CloseTime"])
    symbol = get_val(["Symbol", "symbol"])
    type_str = get_val(["Type", "type", "Action"])
    direction = get_val(["Direction", "direction", "Entry", "entry"])
    volume = get_val(["Volume", "volume", "Lots", "lots"])
    price = get_val(["Price", "price"])
    profit = get_val(["Profit", "profit"])
    commission = get_val(["Commission", "commission"])
    swap = get_val(["Swap", "swap"])
    comment = get_val(["Comment", "comment"])

    if time_str is None or profit is None:
        return None

    return {
        "time_str": time_str,
        "symbol": symbol or "",
        "type_str": type_str or "",
        "direction_str": direction or "",
        "volume": volume or "0",
        "price": price or "0",
        "profit": profit,
        "commission": commission or "0",
        "swap": swap or "0",
        "comment": comment or "",
        "ticket": index,
    }


def _parse_xml_table(root: ET.Element) -> list[dict]:
    """Parse un XML de type tableau (colonnes en en-tête)."""
    deals = []
    rows = list(root)
    if len(rows) < 2:
        return deals

    # Première ligne = en-têtes
    headers = []
    first = rows[0]
    for child in first:
        headers.append(child.tag if child.text is None else child.text.strip())

    for i, row in enumerate(rows[1:], 1):
        values = [child.text.strip() if child.text else "" for child in row]
        if len(values) != len(headers):
            continue
        row_dict = dict(zip(headers, values))
        deal = _map_row_to_deal(row_dict, i)
        if deal is not None:
            deals.append(deal)

    return deals


# ---------------------------------------------------------------------------
# Parseur HTML
# ---------------------------------------------------------------------------

class _MT5HTMLParser(HTMLParser):
    """Parse les tableaux HTML du rapport Strategy Tester."""

    def __init__(self):
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._current_table: list[list[str]] = []
        self._current_row: list[str] = []
        self._current_cell = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            self._in_table = True
            self._current_table = []
        elif tag == "tr" and self._in_table:
            self._in_row = True
            self._current_row = []
        elif tag in ("td", "th") and self._in_row:
            self._in_cell = True
            self._current_cell = ""

    def handle_endtag(self, tag: str) -> None:
        if tag == "table" and self._in_table:
            self._in_table = False
            if self._current_table:
                self.tables.append(self._current_table)
            self._current_table = []
        elif tag == "tr" and self._in_row:
            self._in_row = False
            if self._current_row:
                self._current_table.append(self._current_row)
        elif tag in ("td", "th") and self._in_cell:
            self._in_cell = False
            self._current_row.append(self._current_cell.strip())

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._current_cell += data


def _parse_html(content: str) -> pd.DataFrame:
    """Parse le rapport HTML du Strategy Tester MT5."""
    parser = _MT5HTMLParser()
    parser.feed(content)

    # Trouver le tableau des deals (le plus grand tableau avec "Deal" ou
    # "Profit" dans les en-têtes)
    best_table = None
    best_score = 0

    for table in parser.tables:
        if len(table) < 2:
            continue
        header_text = " ".join(table[0]).lower()
        score = sum(
            1 for kw in ["deal", "profit", "symbol", "volume", "type", "time"]
            if kw in header_text
        )
        if score > best_score:
            best_score = score
            best_table = table

    if best_table is None or len(best_table) < 2:
        logger.warning("Aucun tableau de deals trouvé dans le HTML")
        return pd.DataFrame()

    headers = best_table[0]
    deals = []
    for i, row in enumerate(best_table[1:], 1):
        if len(row) != len(headers):
            continue
        row_dict = dict(zip(headers, row))
        deal = _map_row_to_deal(row_dict, i)
        if deal is not None:
            deals.append(deal)

    return _deals_to_dataframe(deals)


# ---------------------------------------------------------------------------
# Parseur CSV / TSV
# ---------------------------------------------------------------------------

def _parse_csv(filepath: str) -> pd.DataFrame:
    """Parse un fichier CSV/TSV exporté depuis MT5."""
    # Détecter le séparateur
    for sep in ["\t", ";", ","]:
        try:
            df = pd.read_csv(filepath, sep=sep, encoding="utf-8", on_bad_lines="skip")
            if len(df.columns) >= 5:
                break
        except (ValueError, UnicodeDecodeError, pd.errors.ParserError):
            try:
                df = pd.read_csv(filepath, sep=sep, encoding="utf-16", on_bad_lines="skip")
                if len(df.columns) >= 5:
                    break
            except (ValueError, UnicodeDecodeError, pd.errors.ParserError):
                continue
    else:
        logger.error("Impossible de parser le CSV : %s", filepath)
        return pd.DataFrame()

    # Normaliser les noms de colonnes
    df.columns = [c.strip().lower() for c in df.columns]

    deals = []
    for i, row in df.iterrows():
        row_dict = {str(k): str(v) for k, v in row.items()}
        deal = _map_row_to_deal(row_dict, i)
        if deal is not None:
            deals.append(deal)

    return _deals_to_dataframe(deals)


# ---------------------------------------------------------------------------
# Fonctions utilitaires partagées
# ---------------------------------------------------------------------------

def _map_row_to_deal(row: dict, index: int) -> dict | None:
    """Mappe un dictionnaire ligne → dictionnaire deal normalisé.

    Gère les variations de noms de colonnes entre les formats MT5.
    """
    # Normaliser les clés
    norm = {k.strip().lower(): v for k, v in row.items()}

    def find(keys: list[str], default: str = "") -> str:
        for k in keys:
            if k in norm:
                return str(norm[k]).strip()
        return default

    time_str = find(["time", "open time", "close time", "date", "datetime"])
    profit_str = find(["profit", "p/l", "pnl"])

    if not time_str or not profit_str:
        return None

    # Ignorer les lignes de balance / dépôt
    type_str = find(["type", "action", "deal type"])
    if "balance" in type_str.lower() or "deposit" in type_str.lower():
        return None

    return {
        "time_str": time_str,
        "symbol": find(["symbol", "instrument", "pair"]),
        "type_str": type_str,
        "direction_str": find(["direction", "entry", "in/out"]),
        "volume": find(["volume", "lots", "lot"], "0"),
        "price": find(["price", "open price", "close price"], "0"),
        "profit": profit_str,
        "commission": find(["commission", "comm"], "0"),
        "swap": find(["swap"], "0"),
        "comment": find(["comment", "comments"], ""),
        "ticket": int(find(["deal", "ticket", "#", "order"], str(index))),
    }


def _parse_time(time_str: str) -> datetime | None:
    """Parse une date/heure MT5 (supporte plusieurs formats)."""
    formats = [
        "%Y.%m.%d %H:%M:%S",     # MT5 standard
        "%Y.%m.%d %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M:%S",
        "%d.%m.%Y %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
        "%Y.%m.%d",
        "%Y-%m-%d",
    ]
    for fmt in formats:
        try:
            return datetime.strptime(time_str.strip(), fmt)
        except ValueError:
            continue
    logger.debug("Format de date non reconnu : '%s'", time_str)
    return None


def _parse_float(s: str) -> float:
    """Parse un nombre flottant (gère les espaces et séparateurs)."""
    s = s.strip().replace(" ", "").replace("\xa0", "")
    # Gérer le format européen (virgule décimale)
    if "," in s and "." not in s:
        s = s.replace(",", ".")
    elif "," in s and "." in s:
        s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return 0.0


def _parse_type(type_str: str) -> int:
    """Convertit le type de deal texte en constante MT5."""
    t = type_str.lower().strip()
    if "buy" in t:
        return DEAL_TYPE_BUY
    elif "sell" in t:
        return DEAL_TYPE_SELL
    return DEAL_TYPE_BUY


def _parse_entry(direction_str: str) -> int:
    """Convertit la direction texte en constante MT5."""
    d = direction_str.lower().strip()
    if "out" in d:
        return DEAL_ENTRY_OUT
    elif "in" in d:
        return DEAL_ENTRY_IN
    return DEAL_ENTRY_IN


def _deals_to_dataframe(deals: list[dict]) -> pd.DataFrame:
    """Convertit la liste de deals bruts en DataFrame normalisé."""
    if not deals:
        return pd.DataFrame()

    rows = []
    for d in deals:
        time = _parse_time(d["time_str"])
        if time is None:
            continue

        profit = _parse_float(d["profit"])
        commission = _parse_float(d["commission"])
        swap = _parse_float(d["swap"])

        rows.append({
            "ticket": d.get("ticket", 0),
            "time": time,
            "type": _parse_type(d["type_str"]),
            "entry": _parse_entry(d["direction_str"]),
            "magic": 0,
            "volume": _parse_float(d["volume"]),
            "price": _parse_float(d["price"]),
            "commission": commission,
            "swap": swap,
            "profit": profit,
            "symbol": d["symbol"],
            "comment": d["comment"],
            "net_profit": profit + commission + swap,
        })

    return pd.DataFrame(rows)
