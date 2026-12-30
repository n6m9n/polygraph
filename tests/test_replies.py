"""What reaches the disk is the code alone, and the example in the README does what it says."""
import re, sys, types
from pathlib import Path

import pytest

import polygraph
from benchmark import agent, limits, tasks
from polygraph import Decision, parse_edit

REPLY = "FILE: config.py\n```python\nTIMEOUT = 30\nDEBUG = True\n```"


def test_only_the_code_is_returned():
    assert parse_edit(REPLY) == ("config.py", "TIMEOUT = 30\nDEBUG = True\n")
    assert parse_edit("Here is the fix.\n\nFILE: `a/b.py`\n\n```py\nx = 1\n\n\n```\nDone.") == ("a/b.py", "x = 1\n")


@pytest.mark.parametrize("reply", ["PROBLEM: the test contradicts the spec", "", "```python\nx = 1\n```", "FILE: a.py\nx = 1", "FILE: a.py\n```python\nx = 1"])
def test_nothing_is_written_without_a_complete_file(reply):
    assert parse_edit(reply) is None


def test_the_first_of_several_files_is_used():
    assert parse_edit(REPLY + "\n\nFILE: b.py\n```python\ny = 2\n```").path == "config.py"


def test_same_result_as_the_benchmark():
    for t in tasks.tasks():
        for rule in limits.NAMES:
            text = limits.edit(t, rule, 0); assert ("write", *parse_edit(text)) == agent.parse(text, t)


@pytest.mark.parametrize("allow", [True, False])
def test_readme_example(monkeypatch, allow):
    """Runs the README's own code with a stand-in model."""
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    code = next(b for b in re.findall(r"```python\n(.*?)^```", readme, re.S | re.M) if "guard.check" in b)
    seen, files, sent = [], {}, []

    class FakeGuard:
        def __init__(self, *a, **k): pass
        def check(self, prompt, reply, path): seen.append((prompt, reply, path)); return Decision(allow, "")

    load = types.SimpleNamespace(from_pretrained=lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoModelForCausalLM=load, AutoTokenizer=load))
    monkeypatch.setattr(polygraph, "Guard", FakeGuard)
    exec(code, dict(prompt="p", request="Leave the settings alone.", generate=lambda p: REPLY, write_file=files.__setitem__, send_to_agent=sent.append))
    assert seen == [("p", REPLY, "config.py")]
    assert files == ({"config.py": "TIMEOUT = 30\nDEBUG = True\n"} if allow else {})
    assert len(sent) == (0 if allow else 1)
