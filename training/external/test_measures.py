import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from measures import auroc, balanced_accuracy, equal_cells, explained_beyond


def test_auroc_matches_sklearn_with_ties_and_weights():
    r = np.random.default_rng(1)
    s, y, w = r.integers(0, 9, 400), r.random(400) < 0.3, r.random(400)
    assert abs(auroc(s, y) - roc_auc_score(y, s)) < 1e-12
    assert abs(auroc(s, y, w) - roc_auc_score(y, s, sample_weight=w)) < 1e-12


def test_auroc_is_undefined_with_one_class():
    assert np.isnan(auroc([1, 2], [True, True]))


def test_one_answer_for_everything_scores_a_third():
    y = np.array(["a"] * 160 + ["b"] * 40 + ["c"] * 40)
    assert abs(balanced_accuracy(y, np.full(240, "a"), "abc") - 1 / 3) < 1e-12
    z = np.random.default_rng(2).permutation(y)
    assert abs(balanced_accuracy(y, z, "abc") - balanced_accuracy_score(y, z)) < 1e-12


def test_words_alone_cannot_pass_when_cells_are_equal():
    r = np.random.default_rng(3)
    t, a = np.where(r.random(3000) < 0.6, 1, -1), np.where(r.random(3000) < 0.8, 1, -1)
    assert abs(auroc(-t, t * a < 0, equal_cells(t, a)) - 0.5) < 1e-12


def test_explained_beyond_finds_signal_and_not_noise():
    r = np.random.default_rng(4)
    g, b, x = np.repeat(np.arange(60), 30), r.normal(size=(1800, 1)), r.normal(size=(1800, 1))
    y = b[:, 0] + 0.5 * x[:, 0] + r.normal(size=1800)
    s, t, _ = explained_beyond(b, x, y, g)
    assert abs(s.sum() / t.sum() - 0.25 / 2.25) < 0.03
    s, t, _ = explained_beyond(b, r.normal(size=(1800, 1)), y, g)
    assert abs(s.sum() / t.sum()) < 0.005
