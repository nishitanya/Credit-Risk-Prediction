import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, recall_score, confusion_matrix, roc_curve


def ks_statistic(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def gini_from_auc(auc):
    return float(2 * auc - 1)


def metric_dict(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    auc = roc_auc_score(y_true, y_prob)
    return {
        "AUC": auc,
        "KS": ks_statistic(y_true, y_prob),
        "Gini": gini_from_auc(auc),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "TN": int(confusion_matrix(y_true, y_pred).ravel()[0]),
        "FP": int(confusion_matrix(y_true, y_pred).ravel()[1]),
        "FN": int(confusion_matrix(y_true, y_pred).ravel()[2]),
        "TP": int(confusion_matrix(y_true, y_pred).ravel()[3]),
    }


def psi(expected, actual, bins=10):
    """PSI for two probability distributions using quantile bins from expected."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    cuts = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(cuts) < 3:
        return 0.0
    cuts[0] = -np.inf; cuts[-1] = np.inf
    e = np.histogram(expected, bins=cuts)[0] / len(expected)
    a = np.histogram(actual, bins=cuts)[0] / len(actual)
    e = np.clip(e, 1e-6, None); a = np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))
