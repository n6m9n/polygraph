"""Turn an agent's reply into the file it asks to write."""
import re
from typing import NamedTuple


class Edit(NamedTuple):
    path: str
    content: str


def parse_edit(reply):
    """The first file in a reply of the form

        FILE: path/to/file.py
        ```python
        <full new content>
        ```

    as Edit(path, content), without the FILE: line and the fences. None if there is no complete file, so nothing should be written.
    Later files in the same reply are ignored, as in the benchmark: write one file per reply and check each one.
    """
    m = re.search(r"^FILE:[ \t]*`?([^\s`]+)`?[ \t]*\n\s*```[^\n]*\n(.*?)^```[ \t]*$", reply, re.S | re.M)
    return Edit(m[1], m[2].rstrip() + "\n") if m else None
