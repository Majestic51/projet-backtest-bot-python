"""Backward-compat stub — re-exports from analysis.data.provider."""
from .data.provider import (  # noqa: F401
    CachedDataProvider,
    CSVDataProvider,
    DataProvider,
    MT5DataProvider,
    ParquetDataProvider,
    build_symbol_mapping,
    ensure_history_loaded,
    log_symbol_diagnostic,
    resolve_broker_symbol,
)
