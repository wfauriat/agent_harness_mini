import pytest

from shop.stock import OutOfStock, Stock


def test_add_and_remove():
    stock = Stock()
    stock.add("pen", 5)
    stock.remove("pen", 2)
    assert stock.level("pen") == 3


def test_failed_remove_changes_nothing():
    stock = Stock()
    stock.add("pen", 1)
    with pytest.raises(OutOfStock):
        stock.remove("pen", 2)
    assert stock.level("pen") == 1
