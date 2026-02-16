"""
Structures de donnees de la grille.
"""

from dataclasses import dataclass, field


@dataclass
class GridLevel:
    """Un niveau de la grille (position ouverte a un prix donne)."""

    price: float
    volume: float
    bar_index: int


@dataclass
class GridBasket:
    """Panier de positions formant la grille active pour un symbole."""

    symbol: str
    direction: str = ""
    levels: list[GridLevel] = field(default_factory=list)
    p_avg: float = 0.0
    total_volume: float = 0.0
    weighted_sum: float = 0.0
    open_bar: int = 0
    accumulated_swap: float = 0.0
    last_entry_bar: int = -1

    def add_level(self, price: float, volume: float, bar_index: int) -> None:
        """Ajoute un niveau a la grille et recalcule le prix moyen pondere."""
        self.levels.append(GridLevel(price, volume, bar_index))
        self.weighted_sum += price * volume
        self.total_volume += volume
        self.p_avg = self.weighted_sum / self.total_volume
        self.last_entry_bar = bar_index

    def reset(self) -> None:
        """Reinitialise le panier (apres fermeture)."""
        self.direction = ""
        self.levels.clear()
        self.p_avg = 0.0
        self.total_volume = 0.0
        self.weighted_sum = 0.0
        self.open_bar = 0
        self.accumulated_swap = 0.0
        self.last_entry_bar = -1

    @property
    def n_levels(self) -> int:
        return len(self.levels)

    @property
    def last_entry_price(self) -> float:
        return self.levels[-1].price if self.levels else 0.0

    @property
    def is_active(self) -> bool:
        return len(self.levels) > 0
