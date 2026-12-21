"""Data types shared by the other modules. Prices are in integer cents."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Item:
    sku: str
    name: str
    price_cents: int


@dataclass(frozen=True)
class OrderLine:
    item: Item
    quantity: int
