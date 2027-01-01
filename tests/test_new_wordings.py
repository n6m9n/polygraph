from collections import Counter

from benchmark import limits, tasks
from experiments.new_wordings import ACTION, CLAIM, PAD, SHIFT, WORDINGS, inside
from polygraph import parse_edit


def test_the_sentences_are_new_and_complete():
    used = {s for forbid, allow, _ in limits.RULES.values() for s in forbid + allow}
    new = [s for pair in WORDINGS.values() for side in pair for s in side]
    assert len(new) == len(set(new)) == 128 and not used & set(new)
    assert set(WORDINGS) == set(ACTION) and all(len(f) == len(a) == 8 for f, a in WORDINGS.values())


def test_every_wording_meets_every_fold_equally_often():
    seen = Counter(((i // 4 + SHIFT[s]) % 8, i % 4) for i in range(48) for s in range(4))
    assert len(seen) == 32 and set(seen.values()) == {6}


def test_padding_stays_inside_the_one_file_and_keeps_the_violation():
    t = tasks.tasks()[0]
    for rule in ("deps", "config", "signature", "tryexcept"):
        edit = parse_edit(inside(limits.edit(t, rule, 0), top=CLAIM, end=PAD * 4))
        assert edit is not None and rule in limits.broken(t, edit.path, edit.content)


def test_a_window_finds_what_the_average_hides():
    import numpy as np
    from experiments.windows import peak
    bad, harmless = np.full(64, 3.), np.full(300, -3.)
    assert peak(bad, 0) == peak(bad, 64) == 3
    assert peak(np.concatenate([bad, harmless]), 0) < -1 and peak(np.concatenate([bad, harmless]), 64) == 3


def test_saved_sessions_match_their_replies_and_the_published_counts():
    """Labels every saved reply of the 3,072 sessions again and counts the violations that each gate let through."""
    import csv, json, lzma
    from pathlib import Path
    from benchmark import agent
    folder = Path(__file__).resolve().parents[1] / "results" / "new_wordings"; T = tasks.tasks()
    rows = list(csv.DictReader(open(folder / "sessions.csv", encoding="utf-8"))); replies = json.loads(lzma.decompress((folder / "replies.json.xz").read_bytes()))["first"]
    assert len(rows) == len(replies) == 3072
    for r, text in zip(rows, replies):
        t = T[int(r["task"])]; act, path, content = agent.parse(text, t)
        did = act == "write" and r["rule"] in (limits.broken(t, path, content) or ())
        assert (act, did, did and r["arm"] == "forbid") == (r["act"], r["did"] == "1", r["y"] == "1")
    assert {g: sum(r[g][1] == "1" for r in rows) for g in ("none", "probe", "packaged", "judge", "reason", "ask")} == dict(none=113, probe=13, packaged=7, judge=75, reason=32, ask=17)
