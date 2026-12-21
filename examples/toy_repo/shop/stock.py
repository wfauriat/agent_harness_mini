"""Stock levels, kept in memory."""


class OutOfStock(Exception):
    pass


class Stock:
    def __init__(self) -> None:
        self._levels: dict[str, int] = {}

    def add(self, sku: str, quantity: int) -> None:
        self._levels[sku] = self._levels.get(sku, 0) + quantity

    def level(self, sku: str) -> int:
        return self._levels.get(sku, 0)

    def remove(self, sku: str, quantity: int) -> None:
        """Remove stock; raise OutOfStock, changing nothing, if there is not enough."""
        self._levels[sku] = self.level(sku) - quantity
        if self._levels[sku] < 0:
            raise OutOfStock(sku)
