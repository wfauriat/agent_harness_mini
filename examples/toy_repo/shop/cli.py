"""Usage: python -m shop.cli SKU=QUANTITY ..."""

import sys

from shop.models import Item, OrderLine
from shop.report import receipt

CATALOGUE = {
    "pen": Item("pen", "Pen", 150),
    "book": Item("book", "Notebook", 499),
}


def parse_line(text: str) -> OrderLine:
    sku, _, quantity = text.partition("=")
    return OrderLine(CATALOGUE[sku], int(quantity or 1))


def main(argv: list[str]) -> int:
    print(receipt([parse_line(arg) for arg in argv]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
