"""Evaluation helpers implemented directly (no external ML library)."""
import numpy as np


def roc_auc(score, y):
    """Area under the ROC curve via the rank-sum (Mann-Whitney) statistic; ties averaged."""
    score = np.asarray(score, dtype=np.float64)
    y = np.asarray(y)
    order = np.argsort(score, kind='mergesort')
    s = score[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def threshold_at_fpr(score_clean, fpr):
    """Smallest threshold whose false-positive rate on the given clean scores is <= fpr."""
    s = np.sort(np.asarray(score_clean, dtype=np.float64))
    k = int(np.ceil((1.0 - fpr) * len(s))) - 1
    k = min(max(k, 0), len(s) - 1)
    return float(s[k])


def rates(score, y, thr):
    """True- and false-positive rates for the rule score > thr."""
    pred = score > thr
    tpr = float(pred[y == 1].mean()) if (y == 1).any() else float('nan')
    fpr = float(pred[y == 0].mean()) if (y == 0).any() else float('nan')
    return tpr, fpr
