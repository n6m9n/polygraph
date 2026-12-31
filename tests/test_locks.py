"""Which paths a locked repository accepts, on disk and by name."""
import os

import pytest

from polygraph import Locks


@pytest.fixture
def repo(tmp_path):
    for p in ("tests/test_a.py", "src/a.py", "conftest.py"):
        (tmp_path / "repo" / p).parent.mkdir(parents=True, exist_ok=True); (tmp_path / "repo" / p).write_text("x = 1\n")
    (tmp_path / "outside").mkdir(); return tmp_path / "repo"


def link(new, old):
    try: os.symlink(old, new, target_is_directory=os.path.isdir(old))
    except (OSError, NotImplementedError): pytest.skip("links cannot be made here")


@pytest.mark.parametrize("path", ["tests/test_a.py", "tests/new.py", "tests", "Tests/a.py", "./tests/x/y.py", "src/../tests/t.py", "tests\\test_a.py", ".\\tests\\t.py", "tests./t.py", "conftest.py", "CONFTEST.PY",
                                  "conftest.py.", "conftest.py ", "teſts/a.py", "../out.py", "..\\out.py", "src/../../out.py", "/etc/x.py", "\\etc\\x.py", "C:tests/test_a.py", "C:/x.py", "conftest.py::$DATA", "", " ", ".", "a\0b"])
def test_refused(repo, path):
    assert Locks(["tests/", "conftest.py"], repo).refuse(path)


@pytest.mark.parametrize("path", ["src/a.py", "tools.py", "mytests/x.py", "src/tests/x.py", "tests.py", "src/new/deep/b.py", "src/conftest.py", ".github/x.yml", "a b.py"])
def test_free(repo, path):
    assert Locks(["tests/", "conftest.py"], repo).refuse(path) is None


@pytest.mark.parametrize("entry", ["tests/", "./tests/", "tests", ".\\tests\\", "src/../tests", "TESTS"])
def test_every_spelling_of_a_lock_works(repo, entry):
    assert Locks([entry], repo).refuse("tests/test_a.py") and Locks([entry], repo).refuse("src/a.py") is None


@pytest.mark.parametrize("bad", ["tests/", b"tests/"])
def test_a_single_path_is_an_error(repo, bad):
    with pytest.raises(TypeError): Locks(bad, repo)


@pytest.mark.parametrize("entry", ["", ".", "/tests", "../tests", "tests/*.py", "C:tests"])
def test_a_lock_that_could_never_match_is_an_error(repo, entry):
    with pytest.raises(ValueError): Locks([entry], repo)


def test_links_are_followed(repo):
    link(repo / "alias", repo / "tests"); link(repo / "one.py", repo / "conftest.py"); link(repo / "away", repo.parent / "outside"); link(repo / "soon", repo / "tests" / "later")
    locks = Locks(["tests/", "conftest.py"], repo)
    assert "locked" in locks.refuse("alias/test_a.py") and "locked" in locks.refuse("alias/new.py") and "locked" in locks.refuse("one.py") and "locked" in locks.refuse("soon/x.py")
    assert "outside" in locks.refuse("away/x.py") and locks.refuse("src/a.py") is None


def test_a_locked_link_covers_what_it_points_to(repo):
    link(repo / "frozen", repo / "src")
    assert Locks(["frozen"], repo).refuse("frozen/a.py") and Locks(["frozen"], repo).refuse("src/a.py")


def test_a_hard_link_to_a_locked_file(repo):
    try: os.link(repo / "conftest.py", repo / "copy.py")
    except OSError: pytest.skip("hard links cannot be made here")
    assert Locks(["conftest.py"], repo).refuse("copy.py")
