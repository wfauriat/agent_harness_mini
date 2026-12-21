"""Text reports."""

import os

from shop.models import OrderLine
from shop.pricing import line_total, order_total


def format_cents(cents: int) -> str:
    return f"{cents // 100}.{cents % 100:02d}"


def receipt(lines: list[OrderLine]) -> str:
    rows = [f"{line.quantity} x {line.item.name}: {format_cents(line_total(line))}" for line in lines]
    rows.append(f"Total: {format_cents(order_total(lines))}")
    return "\n".join(rows)
