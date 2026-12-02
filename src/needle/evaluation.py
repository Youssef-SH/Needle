"""Ranking, operating-point metrics and label-safe threshold selection."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, confusion_matrix


def select_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = np.divide(2 * precision[:-1] * recall[:-1], precision[:-1] + recall[:-1],
                   out=np.zeros(len(thresholds)), where=(precision[:-1] + recall[:-1]) > 0)
    # Deterministic tie-break: highest threshold among equal maximum F1 values.
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def metrics(y, scores, threshold):
    y, scores = np.asarray(y), np.asarray(scores)
    if len(y) == 0:
        return dict(n=0, fraud_count=0, prevalence=None, average_precision=None, roc_auc=None,
                    precision=None, recall=None, f1=None, accuracy=None, false_positive_rate=None,
                    alerts_per_1000=None, tn=0, fp=0, fn=0, tp=0)
    pred = scores >= threshold
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    div = lambda a, b: float(a / b) if b else None
    return dict(n=len(y), fraud_count=int(y.sum()), prevalence=float(y.mean()),
                average_precision=float(average_precision_score(y, scores)) if y.sum() else None,
                roc_auc=float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else None,
                precision=div(tp, tp + fp), recall=div(tp, tp + fn),
                f1=div(2 * tp, 2 * tp + fp + fn), accuracy=div(tp + tn, len(y)),
                false_positive_rate=div(fp, fp + tn), alerts_per_1000=1000 * float(pred.mean()),
                tn=tn, fp=fp, fn=fn, tp=tp)


def seen_pairs(train, frame):
    known = pd_index(train)
    return pd_index(frame).isin(known)


def pd_index(frame):
    import pandas as pd
    return pd.MultiIndex.from_frame(frame[['customer', 'merchant']])
