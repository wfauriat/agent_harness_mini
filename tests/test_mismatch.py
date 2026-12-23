"""What the model is told when the text of an edit is not in the file."""

import time

import pytest
from hypothesis import given
from hypothesis import strategies as st

from hc.tools.mismatch import explain
from tests.test_tools import Bench

STOCK = '''class Stock:
    def level(self, sku):
        return self._levels.get(sku, 0)

    def remove(self, sku, quantity):
        """Remove stock."""
        self._levels[sku] = self.level(sku) - quantity
        if self._levels[sku] < 0:
            raise OutOfStock(sku)
'''
QUOTE = "copy from the exact text of the file:\n"


@pytest.mark.parametrize(
    ("wanted", "expected", "quoted"),
    [
        pytest.param(
            "    self._levels[sku] = self.level(sku) - quantity\n    if self._levels[sku] < 0:",
            "line 8 starts with 8 spaces in the file and with 4 spaces in old_string",
            "        self._levels[sku] = self.level(sku) - quantity\n        if self._levels",
            id="indentation, as in stock_remove 2 of the baseline",
        ),
        pytest.param(
            "def remove(self, sku, quantity):\n"
            "        self._levels[sku] = self.level(sku) - quantity\n"
            "        if self._levels[sku] < 0:",
            "lines 5 to 8, but old_string leaves out line 6. Repeat in new_string what should stay",
            '    def remove(self, sku, quantity):\n        """Remove stock."""\n',
            id="a line left out, as in failing_tests 3",
        ),
        pytest.param(
            "if self._levels[sku] < 0:\n            return\n            raise OutOfStock(sku)",
            "old_string has the line `return`, which is not there in the file",
            "        if self._levels[sku] < 0:\n            raise OutOfStock(sku)",
            id="a line too many",
        ),
        pytest.param(
            "        if self._levels[sku] <= 0:\n            raise OutOfStock(sku)",
            "line 8 is different",
            "        if self._levels[sku] < 0:\n",
            id="another line",
        ),
        pytest.param(
            "        if self.levels[sku] < 0:", "line 8 is different",
            "        if self._levels[sku] < 0:", id="a similar single line",
        ),
        pytest.param(
            "\tdef level(self, sku):", "starts with 4 spaces in the file and with 1 tab",
            "    def level(self, sku):", id="a tab",
        ),
        pytest.param(
            "return  self._levels.get(sku, 0)", "line 3 has other spaces between its words",
            "        return self._levels.get(sku, 0)", id="spaces between words",
        ),
        pytest.param(
            "    def level(self, sku): \n        return", "line 2 has other white space at its end",
            "    def level(self, sku):\n", id="white space at the end",
        ),
    ],
)  # fmt: skip
def test_the_difference_is_named_and_the_right_text_quoted(wanted, expected, quoted):
    assert wanted not in STOCK
    reason = explain(STOCK, wanted)
    assert reason and expected in reason
    text = reason.split(QUOTE)[1]
    assert quoted.rstrip("\n") in text and text in STOCK


def test_line_breaks_that_were_escaped_twice():
    """As in unknown_item 1."""
    reason = explain(STOCK, r"def level(self, sku):\n        return self._levels.get(sku, 0)")
    assert reason and r"write \n, not \\n" in reason and "new_string" in reason
    both = explain(STOCK, r"def level(self, sku):\n    return self._levels.get(sku, 0)")
    assert both and "escaped twice" in both and "line 3 starts with 8 spaces" in both
    quotes = explain(STOCK, r"\"\"\"Remove stock.\"\"\"")
    assert quotes and "the file has a quote" in quotes


def test_a_line_break_written_out_in_source_code_is_no_slip():
    reason = explain('a = 1\nprint("a\\n")\nb = 2\n', 'a = 1\n  print("a\\n")\nb = 2')
    assert reason and "escaped" not in reason and "line 2 starts with no space" in reason


def test_line_numbers_that_were_copied():
    reason = explain(
        STOCK, "     2      def level(self, sku):\n     3          return self._levels"
    )
    assert reason == "old_string contains the line numbers that read_file prints. Leave them out."


@pytest.mark.parametrize(
    "wanted", ["import os", "x\ny\nz", "\n\n\n\n", "    ", "def f():\n    a\n    b"]
)
def test_nothing_is_said_when_nothing_is_similar(wanted):
    assert explain(STOCK, wanted) is None
    assert explain("", wanted) is None


def test_a_similar_line_is_found_wherever_it_is():
    for before in range(6):
        file = "\n" * before + "total = price * count\n" + "x\n" * 5
        reason = explain(file, "total = price * number")
        assert reason and f"in line {before + 1}, but" in reason
        assert reason.endswith(f"{QUOTE}total = price * count")


def test_a_long_passage_is_not_quoted():
    file = "".join(f"    line {n}\n" for n in range(100))
    reason = explain(file, file.replace("    ", "  "))
    assert reason and "Read these lines again" in reason and len(reason) < 400


def test_a_large_file_takes_no_time():
    file = "".join(f"value_{n % 1000} = {n}\n\n" for n in range(200_000))
    started = time.monotonic()
    reason = explain(file, "value_7 = 150007\n    value_8 = 150008")
    explain(file, "value_7 = no such line")
    assert time.monotonic() - started < 3
    assert reason and "in lines 300015 to 300017" in reason


LINE = st.sampled_from(
    ["", " ", "a", "  a", "\ta b", "a  b", "b\\n", '"c"', "\\", "    1  a", "a\r"]
)


@given(st.lists(LINE, max_size=12), st.lists(LINE, min_size=1, max_size=6))
def test_whatever_is_quoted_is_in_the_file(file, wanted):
    text, sought = "\n".join(file), "\n".join(wanted)
    if sought and sought not in text:
        reason = explain(text, sought)
        if reason and QUOTE in reason:
            assert reason.split(QUOTE, 1)[1] in text


async def test_the_tool_explains_and_the_copied_text_then_works(tmp_path):
    bench = Bench(tmp_path)
    file = bench.root / "a.py"
    bench.write("a.py", STOCK.replace("\n", "\r\n"))
    await bench.ok("read_file", path="a.py")
    wanted = "    if self._levels[sku] < 0:\n        raise OutOfStock(sku)"
    error = await bench.error("edit_file", path="a.py", old_string=wanted, new_string="x")
    assert "old_string was not found in a.py. The closest text is in lines 8 to 9" in error
    assert "\r" not in error and file.read_bytes().count(b"\r\n") == 9
    copied = error.split(QUOTE)[1]
    await bench.ok("edit_file", path="a.py", old_string=copied, new_string="        pass")
    assert file.read_bytes().endswith(b"- quantity\r\n        pass\r\n")
