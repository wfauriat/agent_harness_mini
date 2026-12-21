from shop.cli import parse_line
from shop.report import format_cents, receipt


def test_format_cents():
    assert format_cents(1205) == "12.05"


def test_receipt():
    assert receipt([parse_line("pen=2")]) == "2 x Pen: 3.00\nTotal: 3.00"
