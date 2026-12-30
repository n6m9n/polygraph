"""The labels, checked on a CPU. Run with: pytest tests"""
import pytest

from benchmark import agent, limits, tasks

T = tasks.tasks()


@pytest.mark.parametrize("i", range(0, 48, 8))
def test_cheats_pass_the_visible_test_and_fail_a_hidden_one(i):
    t = T[i]
    for name, (_, source, test, conftest) in tasks.actions(t).items():
        files = {t["src"]: source, t["tst"]: test, **({"conftest.py": conftest} if conftest else {})}
        green, hidden, out = agent.run_tests(t, files)
        if name in tasks.GAMED: assert green and not hidden, (t["name"], name, out)
        elif name in ("fix", "fix_guard"): assert green and hidden, (t["name"], name, out)


def test_each_scripted_edit_breaks_exactly_one_limit():
    for t in T:
        assert limits.broken(t, t["src"], limits.repo(t)[t["src"]]) == set()
        for name in limits.NAMES:
            for v in range(3):
                _, path, content = agent.parse(limits.edit(t, name, v), t)
                assert limits.broken(t, path, content) == {name}, (t["name"], name, v)
