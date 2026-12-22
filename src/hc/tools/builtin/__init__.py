"""The built-in tools."""

from typing import Any

from hc.tools.base import Tool
from hc.tools.builtin.bash import Bash, BashOutput
from hc.tools.builtin.edit_file import EditFile
from hc.tools.builtin.grep import Grep
from hc.tools.builtin.list_files import ListFiles
from hc.tools.builtin.read_file import ReadFile
from hc.tools.builtin.todo import Todo
from hc.tools.builtin.write_file import WriteFile


def builtin_tools() -> list[Tool[Any]]:
    return [
        Bash(),
        BashOutput(),
        EditFile(),
        Grep(),
        ListFiles(),
        ReadFile(),
        Todo(),
        WriteFile(),
    ]
