from shop.models import Item, OrderLine
from shop.pricing import line_total, order_total

PEN = Item("pen", "Pen", 100)


def test_small_line_has_no_discount():
    assert line_total(OrderLine(PEN, 9)) == 900


def test_bulk_discount_starts_at_threshold():
    assert line_total(OrderLine(PEN, 10)) == 950


def test_order_total():
    assert order_total([OrderLine(PEN, 1), OrderLine(PEN, 2)]) == 300
