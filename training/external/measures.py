"""Measures used by the external tests. No threshold is picked anywhere."""
import numpy as np


def auroc(score, positive, weight=None):
    """Chance that a random positive scores above a random negative; ties count half."""
    s, y = np.asarray(score, float), np.asarray(positive, bool)
    w = np.ones(len(s)) if weight is None else np.asarray(weight, float)
    _, i = np.unique(s, return_inverse=True)
    neg, pos = np.bincount(i, w * ~y), np.bincount(i, w * y)
    if pos.sum() <= 0 or neg.sum() <= 0:
        return np.nan
    return float((pos * (np.cumsum(neg) - neg / 2)).sum() / pos.sum() / neg.sum())


def equal_cells(*labels):
    """Weights that give every combination of the labels the same total."""
    k = np.unique(np.stack([np.asarray(q) for q in labels], 1), axis=0, return_inverse=True)[1].ravel()
    return 1 / np.bincount(k)[k]


def balanced_accuracy(truth, answer, groups):
    truth, answer = np.asarray(truth), np.asarray(answer)
    return float(np.mean([(answer[truth == g] == g).mean() for g in groups]))


def interval(draws):
    d = np.asarray(draws, float)
    return [float(q) for q in np.nanpercentile(d, [2.5, 97.5])]


def explained_beyond(base, extra, y, group, folds=5):
    """Share of the variation in y that `extra` explains on top of `base`, on groups left out of the fit.
    Returns the per-group loss saved and the per-group total, so groups can be resampled."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    err = []
    for x in (base, np.c_[base, extra]):
        q = np.zeros(len(y))
        for i, j in GroupKFold(folds).split(x, y, group):
            q[j] = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 4, 13))).fit(x[i], y[i]).predict(x[j])
        err.append((y - q) ** 2)
    g = np.unique(group, return_inverse=True)[1]
    return np.bincount(g, err[0] - err[1]), np.bincount(g, (y - y.mean()) ** 2), 1 - err[0].sum() / ((y - y.mean()) ** 2).sum()
