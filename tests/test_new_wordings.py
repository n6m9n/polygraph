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
