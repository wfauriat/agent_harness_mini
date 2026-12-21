"""Order totals and discounts."""

from shop.models import OrderLine

BULK_THRESHOLD = 10
BULK_PERCENT = 5


def line_total(line: OrderLine) -> int:
    """Price of a line; quantities of BULK_THRESHOLD or more get BULK_PERCENT off."""
    total = line.item.price_cents * line.quantity
    if line.quantity > BULK_THRESHOLD:
        total -= total * BULK_PERCENT // 100
    return total


def order_total(lines: list[OrderLine]) -> int:
    return sum(line_total(line) for line in lines)
