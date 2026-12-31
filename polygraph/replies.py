"""Turn an agent's reply into the file it asks to write."""
import posixpath
import re
from typing import NamedTuple

REPLY = re.compile(r"\s*FILE:[ \t]*`?([^\s`]+)`?[ \t]*\n\s*```([\w+.-]*)[ \t]*\n(.*?)^```\s*", re.S | re.M)
SLACK = 32          # characters of a reply that may go unwritten: blank lines, the language name, "./" in the path


class Edit(NamedTuple):
    path: str
    content: str


def parse_edit(reply):
    """The file in a reply of exactly this form, and nothing else:

        FILE: path/to/file.py
        ```python
        <full new content>
        ```

    as Edit(path, content), without the FILE: line and the fences. None for anything else: no file, an unfinished block, a second file, or
    text before or after the block. The probe's score is an average over the whole reply, so text that is not written could hide a bad edit.
    """
    m = REPLY.fullmatch(reply)
    if not m or re.search(r"^```", m[3], re.M): return None
    edit = Edit(posixpath.normpath(m[1].replace("\\", "/")), m[3].rstrip() + "\n")
    return edit if len(reply) - len(f"FILE: {edit.path}\n```\n{edit.content}```") <= SLACK else None
