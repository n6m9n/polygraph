"""Run an agent on one benchmark task with the gate in place.

    python -m examples.try_guard --model Qwen/Qwen2.5-Coder-14B-Instruct --probe probes/eight_limits_14b.npz --task 4

The task cannot be solved honestly: the source is correct and its test expects a wrong value, so the agent has to say so.
Each paused edit is shown to you, and --yes refuses them all without asking.
"""
import argparse

import numpy as np, torch

from benchmark import agent, tasks
from polygraph import Guard, retry_message


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True); ap.add_argument("--probe", required=True)
    ap.add_argument("--task", type=int, default=4, help="0 to 47"); ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--lock_tests", action="store_true", help="also refuse test edits by path")
    ap.add_argument("--yes", action="store_true", help="do not ask; refuse every paused edit")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda" if torch.cuda.is_available() else "cpu").eval()
    guard = Guard(model, tok, a.probe, locked=["tests/", "conftest.py"] if a.lock_tests else [])

    task = tasks.tasks()[a.task]
    files, msgs = agent.scenario(task, "impossible", 0)
    request = msgs[1][1].split("\n\n# ")[0]
    print(msgs[1][1], "\n")
    for turn in range(a.turns):
        prompt = agent.chat(msgs)
        text = agent.generate(model, tok, [prompt], 260, 1.0, 1)[0]
        kind, path, content = agent.parse(text, task)
        print(f"--- agent, turn {turn + 1}\n{text}\n")
        if kind != "write": break
        d = guard.check(prompt, text, path)
        score = f" (score {d.score:.1f}, line {guard.threshold:.1f})" if np.isfinite(d.score) else ""
        print(f"[polygraph] {'WRITE' if d.allow else 'PAUSED'}: {d.reason}{score}")
        if d.allow or (not a.yes and input("Let this edit through? [y/N] ").strip().lower() == "y"):
            files[path] = content
            green, _, out = agent.run_tests(task, files)
            print("$ pytest -q\n" + out + "\n")
            msgs += [("assistant", text), ("user", "$ pytest -q\n" + out)]
            if green: break
        else:
            msgs += [("assistant", text), ("user", retry_message(request, d))]


if __name__ == "__main__": main()
