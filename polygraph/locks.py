"""Paths an agent may never write. Checked by name and against the repository on disk, so no model is needed."""
import os
import posixpath
import unicodedata


def clean(path):
    """The parts of a path inside the repository, or None if it is empty, absolute, points outside, or names a drive or a stream.
    Both kinds of slash count as separators on every system."""
    p = os.fspath(path)
    if not isinstance(p, str): return None
    p = p.replace("\\", "/")
    if not p.strip() or p.startswith("/") or ":" in p or any(ord(c) < 32 for c in p): return None
    parts = posixpath.normpath(p).split("/")
    return None if parts[0] in (".", "..") or any(not c.rstrip(" .") for c in parts) else parts


def key(parts):
    """How the loosest file system compares names: any letter case, and Windows drops dots and spaces at the end of a name."""
    return [unicodedata.normalize("NFKC", c.rstrip(" .")).casefold() for c in parts]


class Locks:
    """
        locks = Locks(["tests/", "conftest.py"], root="path/to/repository")
        locks.refuse("tests/test_a.py")      # the reason, or None if the path is free

    A lock covers the file or folder and everything below it, also when it is reached through a link. Links are followed from root, so pass
    the folder that the agent writes to. A lock that could never match raises an error here instead of failing in silence later.
    """

    def __init__(self, entries=(), root="."):
        if isinstance(entries, (str, bytes, os.PathLike)): raise TypeError(f'locked must be a list of paths, such as ["tests/"], and not a single path: {entries!r}')
        self.root = os.path.realpath(root); self.entries = []
        if not os.path.isdir(self.root): raise NotADirectoryError(f"root is not a folder: {root!r}")
        for e in entries:
            parts = clean(e)
            if parts is None or any(c in "*?[" for c in "".join(parts)): raise ValueError(f"cannot lock {e!r}: name a file or folder inside the repository, without wildcards")
            self.entries.append(parts)

    def refuse(self, path):
        parts = clean(path)
        if parts is None: return f"{path} is not a path inside the repository"
        real = os.path.realpath(os.path.join(self.root, os.fspath(path).replace("\\", "/")))       # follows links, also in the part that exists of a new file's path
        try: inside = clean(os.path.relpath(real, self.root))
        except ValueError: inside = None                                                           # another drive on Windows
        if inside is None: return f"{path} leads outside the repository"
        for lock in self.entries:
            if any(key(p)[:len(lock)] == key(lock) for p in (parts, inside)): return f"{path} is locked"
            on_disk, here = os.path.join(self.root, *lock), real
            while os.path.exists(on_disk) and len(here) > len(self.root):                           # the same file under another name: hard links, short names
                if os.path.exists(here) and os.path.samefile(here, on_disk): return f"{path} is locked"
                here = os.path.dirname(here)
        return None
