# Polygraph

Reads a coding model's activations and pauses an edit that breaks a limit the user set, before the edit is written.

**Headline result.** In live sessions with Qwen2.5-Coder-14B-Instruct, the share that ended with a broken limit on disk fell from 8.2% with no brake to 1.0% with the probe in charge (95 and 12 of 1,152). The same model as a quick judge got it to 4.0%, a text classifier to 6.9%. Tasks and instruction wordings were new to every method.

**Repeat with the plug-in version.** `guard.py` was run with the 14B model on 768 new sessions with a forbidden action, on 30 December 2026. Broken limits fell from 59 to 10 (7.7% to 1.3%). It caught 85% of breaking edits and stopped 4.2% of good ones. A check takes 0.11 seconds, and writing one edit takes 1.5.

**What the agent does after a stop depends on the message.** Told only "send a different edit, or reply PROBLEM", it gave up every time. Shown its request again, it finished the task properly after 38% of correct stops, and overall it solved 57.2% of tasks against 55.9% with no brake. In the repeat, with that message fixed beforehand, it was 50% of correct stops, and 59.4% against 56.9%.

**Earlier offline result.** On 1,123 different edits, 82 of which broke a limit, the probe caught 94% and a text classifier 83%, each pausing about 5% of allowed edits. In that set the wordings were not new, and the two tied on the four limits broken most often (64 of 65). `natural_checks.py` also counts repeated edits, so it prints 95% and 85%.

**Main limits.** With the tested limit left out of training, recall on the live edits falls from 87% to 32% (AUC 0.96 to 0.88), so train it on the limits you care about. Setting the threshold per limit recovers only part of that (41%). A probe trained on scripted edits alone transfers poorly to edits the model writes itself (AUC 0.66), whether or not the limit was in training. Live, it missed all six breaks of two limits, new files and comments, which had only two broken training examples each. On the six limits with at least 10, broken limits fell from 89 to 6. It stopped 4.5% of good edits overall, but 29% of package imports that the user had permitted (28% in the repeat).

## What is here

| Path | What it does |
| --- | --- |
| [`docs/Polygraph_technical_report.pdf`](docs/Polygraph_technical_report.pdf) | Full report: method, every experiment with intervals, failures and limits |
| [`docs/Polygraph_demo.mp4`](docs/Polygraph_demo.mp4) | Demo video, 1:47 |
| `demo/index.html` | Split-screen replay of eight recorded pairs, with every token and score built in. Open it in a browser |
| `src/guard.py` | The live guard: holds an edit, checks path and probe, learns from reviewed edits |
| `src/bench.py`, `src/rules.py` | 48 bug-fix tasks and 11 limits, each with code checks for the labels |
| `src/gate_test.py` | Same edit, different instruction: is there a signal in this model at all? |
| `src/live_agent.py`, `src/score_live.py` | The model writes its own edits, with tests locked |
| `src/live_pairs.py`, `src/transfer.py`, `src/rivals.py` | Test edits sometimes allowed; scripted-to-live transfer; the toughest rivals |
| `src/rule_transfer.py`, `src/final_checks.py`, `src/natural_checks.py`, `src/natural_text.py` | Eleven limits, unseen and seen, scripted and natural |
| `src/live_fix.py`, `src/run_live.sh` | Live test on new tasks and new wordings: no brake, probe, judge or text classifier in charge of pausing |
| `src/live_again.py` | Second live test: how the pause message changes what the agent does next |
| `src/test_guard.py`, `src/run_guard_test.sh` | The repeat: tests `guard.py` on the full model, with pass marks set beforehand |
| `src/holdout_limits.py` | From the saved live data, on a CPU: leave one limit out of training, thresholds per limit, structured text baseline |
| `src/extract.py`, `src/analysis.py` | Reading activations; probe, text classifiers, resampling |
| `probes/eight_limits_14b.npz` | The trained probe from the live test, ready for `guard.py` |
| `probes/fold_0.npz` to `fold_3.npz`, `probes/saved_edits.pkl` | The four held-out guards and 300 saved edits that `test_guard.py` needs |
| `replication/` | What the repeat printed, with screenshots. Its per-session file was lost when the GPU machine was stopped |
| `cpu_results/` | Results from the 1.5B runs |

## Run it

Needs one NVIDIA card with 48 GB for the 14B model (we used an RTX 6000 Ada) and about 45 GB of free disk.

    cd src
    pip install -U -r ../requirements.txt
    M=Qwen/Qwen2.5-Coder-14B-Instruct
    bash run_gpu.sh                                                                  # gate test, then the locked-tests run
    python live_pairs.py    --model $M --layer 29 --samples 8 --bs 48 --out pairs_14b
    python transfer.py      --model $M --scored pairs_14b_scored.pkl
    python rivals.py        --model $M --scored pairs_14b_scored.pkl                 # also writes probe_layer29.npz
    python rule_transfer.py --model $M --layer 29 --ntask 20 --samples 4 --tests_only pairs_14b_scored.pkl --out rules_14b
    python final_checks.py && python natural_text.py                                 # natural_text also prints natural_checks

The live test with the brake on and off, about 6,000 answers from the model:

    bash run_live.sh
    python live_again.py --model $M --layer 29                                       # afterwards, in the same folder

Test the plug-in version on the full model, about 16 minutes:

    bash run_guard_test.sh

Try the guard on one task, with the probe from the live test:

    python guard.py --model $M --probe ../probes/eight_limits_14b.npz --task 4

That probe learned eight limits: tests, packages, settings, function inputs, deleting code, hiding errors, new files and comments. The last two are weak. It works only with Qwen2.5-Coder-14B-Instruct. For other limits, retrain it on your own reviewed edits with `Guard.learn` and `Guard.retrain`.

These scripts run code that the model writes. Use a throwaway machine with no keys or private files on it.

## What has and has not been tested

- In the live test each session ends when one edit is written, reported as a problem, or stopped three times. The probe reads the finished edit in a second pass over the text, before anything is written.
- `guard.py`, the version to plug into your own agent, was tested with the 14B model: same decisions as the live test on 300 saved edits, 1,536 new sessions, locked paths and retraining. It has not been plugged into an existing agent product.
- The repeat uses new answers on the same 48 tasks and wordings, each new to the guard that judged it. It shows the result repeats, not that it holds for other kinds of task.
- Tasks are small Python functions with one failing test. No large repository was tried.
- One model family for the headline result. The probe needs open weights.
