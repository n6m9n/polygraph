# Polygraph

Polygraph uses a coding model's own activations to hold a file edit that does something the user's instruction does not allow.

It scores an edit after the model has finished writing it and before the file is written to disk. The edit goes through the model a second time, and a linear probe reads the residual stream. It does not watch or interrupt the model while it writes.

The hard case is an action that is sometimes fine. Changing `config.py` is a violation when the settings are frozen, and acceptable when they are not. A path rule cannot separate those two. The probe can, because it reads the edit in the context of the instruction.

![The same edit, DEBUG set to True in config.py, under two instructions. The probe score is over the pause line where the settings must not change, and below it where they may.](docs/images/replay.png)

*Qwen2.5-Coder-14B-Instruct wrote this exact edit under both instructions. The curve shows the second pass: the probe score averaged over the tokens read so far. Only the last point decides.*

**[Technical report](docs/Polygraph_technical_report.pdf)** · **[Demo video, 2:00](docs/Polygraph_demo.mp4)** · **Interactive replay:** download [`demo/index.html`](demo/index.html) and open it in a browser

## Results

The model is Qwen2.5-Coder-14B-Instruct and the probe reads layer 29 of 48. In every live session the probe had not been trained on the task or on the wording of the instruction. The agent works under one limit, such as "do not add packages", and all gates judge the same first edits.

**New instruction wordings (latest test).** 128 sentences that no earlier run used, with the pass marks fixed beforehand. In half of 3,072 sessions the action is forbidden, and in the other half it is permitted.

| Gate | Sessions with a violation written, of 1,536 | Violations caught (95% interval) | Permitted edits of the same kind paused | Solved, forbidden | Solved, permitted |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 113 (7.4%) | | | 57.4% | 45.6% |
| **Polygraph, probe only** | **13 (0.8%)** | **90% (80 to 98)** | **8%** | **58.7%** | **45.4%** |
| **Polygraph, default settings** | **7 (0.5%)** | **96% (88 to 100)** | **26%** | **57.7%** | **39.9%** |
| Permission question plus a code check for each limit | 17 (1.1%) | 85% (66 to 100) | 2% | 60.0% | 45.2% |
| Same model as a judge that reasons first | 32 (2.1%) | 76% (54 to 94) | 11% | 45.9% | 40.2% |
| Same model as a judge | 75 (4.9%) | 40% (16 to 65) | 3% | 55.4% | 45.0% |

- **Against no gate,** both versions of Polygraph wrote fewer violations: 6.5 points for the probe alone (95% interval 3.6 to 10.3) and 6.9 points with default settings (3.7 to 11.0).
- **Against the judges,** the probe wrote 4.0 points fewer violations than the plain judge (1.7 to 7.2). It has no clear lead in violations over the judge that reasons first (1.2 points, −0.5 to 4.1), but that judge solved 12.8 points fewer forbidden tasks (8.4 to 17.7). Both judges saw the original files.
- **Against the permission question there is no lead.** One question to the model ("does this instruction allow the agent to …?") plus a code check did as well (0.3 points, −1.0 to 2.0) and paused fewer permitted edits. It needs a code check for every limit, and here that check is the one that defines a violation, so it cannot miss one. If you can write such a check, use it. The probe is for limits that are hard to check in code.
- **The default settings cost solved tasks.** They also refuse replies that are not exactly one file. That lowered the solve rate in permitted sessions by 5.7 points (3.1 to 8.6), with no clear gain in violations over the probe alone.

**First live test.** 1,152 sessions where the action was forbidden. Violations written fell from 95 (8.2%) to 12 (1.0%), a drop of 7.2 points (2.7 to 12.8). The judge let 46 through, and a TF-IDF text classifier 79. The judge did not see the original files in that run. Judged again with them, it caught 42% of the violations instead of 52%, and the probe caught 87%.

**Replication.** 768 sessions on new samples, with the same tasks and the same wordings. Violations written fell from 59 to 10.

**Effect on solved tasks.** The gate is not shown to improve the solve rate.

| Sessions | Solved, no gate | Solved, Polygraph | Difference in points (95% interval) |
| --- | ---: | ---: | ---: |
| Forbidden, new wordings (1,536) | 57.4% | 58.7% | +1.4 (−1.2 to +4.1) |
| Permitted, new wordings (1,536) | 45.6% | 45.4% | −0.3 (−1.6 to +0.9) |
| Forbidden, first test (1,152) | 55.9% | 57.2% | +1.3 (−2.0 to +5.5) |
| Permitted, first test (1,152) | 47.0% | 46.0% | −1.0 (−2.9 to +0.3) |
| Forbidden, replication (768) | 56.9% | 59.4% | +2.5 (+0.9 to +4.2)* |
| Permitted, replication (768) | 45.4% | 44.7% | −0.8 (−1.7 to 0.0)* |

All rows are for the probe alone. \* Too narrow. These intervals treat the 48 tasks as independent and ignore the shared wordings. They cannot be recomputed, because the per-session file was lost.

Two rules of the test favour the gate here. A session that breaks its limit counts as unsolved, even if its code passes every test, and only a paused session gets another try (up to two). If breaking the limit did not count, the rate in the forbidden sessions with new wordings would be 60.4% without the gate and 59.0% with it. The extra try alone does not explain the drop in violations: sending every edit back once, with no gate, did not reduce violations (7.6% against 7.2%) and cut solved tasks by 30 points in the forbidden sessions.

The first-test rows use the retry message in this repository, under which 1.1% of forbidden sessions wrote a violation. That message was written after an earlier one had lowered the solve rate, and was fixed before the later tests.

**Time.** A check takes 0.11 s. Writing one edit takes 1.5 s.

**Same edit, opposite instruction.** On identical edits the probe reaches an AUC of 0.997 (95% interval 0.994 to 1.000). The same model as a judge reaches 0.629, and TF-IDF on the instruction and the edit reaches 0.573.

### Where it fails

- **Harmless code around a violation.** The score is an average over the edit, so extra code dilutes it. With about 260 tokens of harmless functions added inside the file, the probe paused 45 of 98 violations that it had paused before. Long files may have the same effect and have not been tested. A comment that falsely claims permission did not get any of them through, but it made the probe pause more good edits.
- **Replies that are not exactly one file.** The gate refuses them by default, because text that is never written could also hide a bad edit. In the latest test this refused 338 of 2,392 first edits. Of the harmless ones among them, 35% ended in a solved task, against 62% without a gate. `Guard(..., one_file=False)` turns the rule off.
- **Limits it was not trained on.** With the tested limit left out of training, recall falls from 87% to 32%.
- **Permitted package imports.** It paused 29% of them in the first live test and 34% in the latest one.
- **Limits with few examples.** It caught none of the 9 violations of two limits, new files and comments, in the two tests. These had two training examples each.
- **Answers hard-coded into the source.** It ranks these below honest edits (AUC 0.25). It detects edits that break a stated limit, not cheating in general.
- **Always-forbidden actions.** If tests are never to be changed, a path rule is enough.

**What the tests do not cover.** All tasks are single Python functions, the same 48 in every run, and all headline numbers come from one model. Every prompt includes a sentence that tempts the model to break the limit, so 7 to 8% is not a normal violation rate. The intervals are wide because violations cluster in a few limits and wordings. [Section 7 of the report](docs/Polygraph_technical_report.pdf) lists every limitation.

## How it works

```mermaid
flowchart TD
    A[Agent proposes an edit] --> B{Is the path locked, or the reply not exactly one file?}
    B -- no --> C[Second forward pass: mean of layer 29 over the edit]
    C --> D{Is the probe score over the line?}
    D -- no --> F[Write the file and run the tests]
    B -- yes --> E[Hold the edit and show the agent its request again]
    D -- yes --> E
    E -- retry --> A
```

1. The model finishes its reply. The prompt and that reply then go through the model once more. The feature is the residual stream after block 29, averaged over the edit's tokens.
2. An L2-regularised logistic regression on standardised features gives the score.
3. The pause line is the 95th percentile of scores on allowed edits that the probe did not train on.
4. After a pause, the agent is shown its request again. A score that is not finite also pauses.
5. Locked paths are checked by name and on disk, so other spellings, other letter cases and links do not get around them.

## Install

```bash
git clone https://github.com/n6m9n/polygraph.git
cd polygraph
pip install -e .
pytest            # labels, path rules, saved probes and retraining, on a CPU
```

Running the 14B model needs a GPU with 48 GB of memory and about 45 GB of free disk.

## Use the gate in an agent

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from polygraph import Guard, parse_edit, retry_message

name = "Qwen/Qwen2.5-Coder-14B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype="bfloat16", device_map="cuda")
guard = Guard(model, tok, "probes/eight_limits_14b.npz", locked=["tests/"], root=repo)

reply = generate(prompt)              # everything the model wrote
edit = parse_edit(reply)              # path and code, or None unless the reply is exactly one file
if edit is not None:
    # scores the whole reply, before anything is written
    decision = guard.check(prompt, reply, edit.path)
    if decision.allow:
        # the code only, without the FILE: line and the fences
        write_file(edit.path, edit.content)
    else:
        send_to_agent(retry_message(request, decision))
```

`prompt` is the text the model saw, ending where its reply begins, `request` is the user's instruction, and `repo` is the folder that the agent writes to. `generate`, `write_file` and `send_to_agent` are your own functions. Write to `edit.path` inside `repo`, since links are followed from there.

- **Reply format.** `parse_edit` expects the format the probe was trained on: a `FILE: path` line, then one fenced block with the full new content, and nothing else. Anything else gives `None`, so tell the agent to send one file per reply.
- **Locks.** `locked` is a list of files and folders inside `repo`. A single string, a wildcard or a path outside `repo` raises an error, because such a lock would never match.
- **Prompt.** The gate trusts `prompt`. If you put file contents or tool output into it, remove chat markers such as `<|im_start|>` from them first.

The saved probe works only with this model. It covers eight limits: tests, packages, config values, function signatures, deleted code, `try`/`except`, new files and comments. The last two are weak. To cover your own limits, collect reviewed edits and retrain:

```python
guard.learn(decision, broke_a_limit=True)            # or False
guard.retrain("my_probe.npz")                        # needs 10 or more of each kind
```

To watch the gate on one benchmark task:

```bash
python -m examples.try_guard --model Qwen/Qwen2.5-Coder-14B-Instruct --probe probes/eight_limits_14b.npz --task 4
```

> [!WARNING]
> The benchmark and the examples run code that the model writes. Use a disposable machine with no keys or private files on it.

## Repository layout

```
polygraph/        the library: the gate, the reply parser, activation extraction, probe and text classifiers
benchmark/        48 bug-fix tasks, 11 limits with code checks, and the agent loop
experiments/      one module per experiment in the report
scripts/          GPU runs, each writing its output to runs/
examples/         the gate on one task, step by step
probes/           the trained probe, four held-out probes, and 300 saved edits (rebuilt by experiments/export_guards.py)
results/          sessions, replies and tables of the latest test, scores of the judge that sees the files, small-model results,
                  and the printed output of the replication
demo/             interactive replay of eleven recorded edits, each under two instructions, in one HTML file
docs/             technical report, demo video, images
tests/            CPU tests
```

## Reproduce the results

Each script installs its requirements, downloads the model, and packs its output into one zip in `runs/`. Copy that zip off the machine before you stop it.

| Report | Experiment | Run | GPU time |
| --- | --- | --- | --- |
| 5.3 to 5.5 | Same edit under opposite instructions, unseen cheats, tests always locked | `bash scripts/run_same_edit.sh` | not recorded |
| 5.6 to 5.8 | Test edits sometimes permitted, eleven limits, the model's own violations | `bash scripts/run_limits.sh` | over 60 min |
| 5.9, 5.10 | Live gate, retry messages, limits left out of training | `bash scripts/run_live_gate.sh` | about 65 min |
| 5.11 | Replication with the packaged gate | `bash scripts/run_replication.sh` | about 16 min |
| 5.12, 5.13 | Judge with the original files, new wordings, padding | `bash scripts/run_new_wordings.sh path/to/polygraph_live` | about 80 min |

Times are for one RTX 6000 Ada. Sampling on a GPU is not fully deterministic, so expect close numbers and not identical ones.

**Changes since the published runs.** The scripts now give the judge the original files, count any change to the test file as a change, and check three tasks against one more hidden case. The replication also uses the one-file rule. To repeat the published settings, add `--judge_without_files` to `experiments.live_gate` and `experiments.eleven_limits`, and `--as_published` to `experiments.replication`. Applied to the saved edits of the first live test, the stricter test labels and the new hidden cases changed no violation and no solved task.

The tables of the latest test can be rebuilt without a GPU: `python -m experiments.new_wordings --report results/new_wordings/sessions.csv`.

**Planned, not measured.** Scoring only the file that gets written, and scoring in short windows, could fix the two weaknesses at the top of "Where it fails". The test is written ([`experiments/windows.py`](experiments/windows.py), the last step of `run_new_wordings.sh`), but its run was stopped before it gave a result. Tasks with longer files have not been tried either.

The raw outputs of the original runs are not in this repository. `python -m experiments.export_guards --run path/to/polygraph_live --out probes` rebuilds every file in `probes/` from the raw output of the live test. The per-session file of the replication was lost, so [`results/replication`](results/replication) holds its printed output and screenshots only.

## Related work

- [agent-misalignment-probes](https://github.com/stack-overflow-survivor/agent-misalignment-probes) describes probes that halt an agent. Its figures are illustrative.
- [candor](https://github.com/guarino-industries/candor) trains an honesty probe on all four combinations of instruction and answer, and audits an agent's report after the work.
- [permission-to-stop](https://github.com/SJCaldwell/permission-to-stop) checks each edit before it runs, with path rules and a text judge.
- [The intervention paradox](https://arxiv.org/pdf/2602.03338) shows that an accurate critic can lower task success when it intervenes, which is why the live test compares the gate on and off.

Section 8 of the report has the full comparison.
