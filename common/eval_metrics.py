# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Evaluation for a clinical prediction model, reported the way TRIPOD+AI asks.

Discrimination is one line. The parts that decide whether a model is usable are
calibration and net benefit at the thresholds a clinician would actually act on,
so those are computed here as first class outputs rather than as extras.

Net benefit follows Vickers and Elkin: at a threshold probability pt, treating a
patient is worth it when the probability of disease exceeds pt, so a false
positive costs pt / (1 - pt) of a true positive.

    NB(pt) = TP/n - (FP/n) * pt / (1 - pt)

Two reference strategies are reported with every curve: treat everyone, and
treat no one. A model is only useful where its curve is above both.
"""

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score)


def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def calibration(y, p):
    """Calibration intercept and slope from a logistic recalibration fit."""
    from sklearn.linear_model import LogisticRegression

    y = np.asarray(y)
    if len(y) < 20 or len(np.unique(y)) < 2:
        return float("nan"), float("nan")

    lp = _logit(p).reshape(-1, 1)
    # slope: y ~ logit(p), effectively unpenalised
    fit = LogisticRegression(C=1e12, solver="lbfgs", max_iter=1000)
    fit.fit(lp, y)
    slope = float(fit.coef_[0, 0])
    # intercept: y ~ 1 with logit(p) as a fixed offset, so slope held at 1
    off = _logit(p)
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.mean(1.0 / (1.0 + np.exp(-(off + mid)))) < np.mean(y):
            lo = mid
        else:
            hi = mid
    intercept = 0.5 * (lo + hi)
    return intercept, slope


def calibration_curve_quantile(y, p, n_bins=10):
    """Observed versus predicted risk in equal-count bins."""
    order = np.argsort(p)
    edges = np.array_split(order, n_bins)
    rows = []
    for idx in edges:
        if len(idx) == 0:
            continue
        rows.append((float(p[idx].mean()), float(y[idx].mean()), len(idx)))
    return np.array(rows)


def net_benefit(y, p, thresholds):
    """Net benefit of the model, of treating all, and of treating none."""
    y = np.asarray(y).astype(float)
    n = len(y)
    prev = y.mean()
    model, treat_all = [], []
    for pt in thresholds:
        w = pt / (1.0 - pt)
        flag = p >= pt
        tp = float(np.sum(flag & (y == 1)))
        fp = float(np.sum(flag & (y == 0)))
        model.append(tp / n - (fp / n) * w)
        treat_all.append(prev - (1.0 - prev) * w)
    return (np.asarray(model), np.asarray(treat_all),
            np.zeros(len(thresholds)))


def at_threshold(y, p, pt):
    y = np.asarray(y).astype(int)
    flag = p >= pt
    tp = int(np.sum(flag & (y == 1)))
    fp = int(np.sum(flag & (y == 0)))
    fn = int(np.sum(~flag & (y == 1)))
    tn = int(np.sum(~flag & (y == 0)))
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    npv = tn / (tn + fn) if tn + fn else float("nan")
    return dict(threshold=pt, tp=tp, fp=fp, fn=fn, tn=tn,
                flagged_pct=100.0 * flag.mean(), sensitivity=sens,
                specificity=spec, ppv=ppv, npv=npv)


def report(y, p, name="", thresholds=(0.05, 0.10, 0.20, 0.30, 0.50)):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return dict(name=name, n=int(len(y)), positives=int(y.sum()),
                    note="not evaluable: empty or single class",
                    net_benefit={}, operating_points=[])
    intercept, slope = calibration(y, p)
    out = dict(
        name=name, n=len(y), positives=int(y.sum()),
        prevalence=float(y.mean()),
        auroc=float(roc_auc_score(y, p)),
        auprc=float(average_precision_score(y, p)),
        brier=float(brier_score_loss(y, p)),
        calibration_intercept=intercept,
        calibration_slope=slope,
        mean_predicted=float(p.mean()),
    )
    grid = np.asarray(thresholds, dtype=float)
    nb, nb_all, nb_none = net_benefit(y, p, grid)
    out["net_benefit"] = {
        float(t): dict(model=float(m), treat_all=float(a), treat_none=float(z))
        for t, m, a, z in zip(grid, nb, nb_all, nb_none)
    }
    out["operating_points"] = [at_threshold(y, p, t) for t in grid]
    return out


def print_report(r):
    print(f"\n{r['name']}")
    if "note" in r:
        print(f"  n={r['n']}  positives={r['positives']}  {r['note']}")
        return
    print(f"  n={r['n']}  positives={r['positives']}  "
          f"prevalence={100 * r['prevalence']:.2f}%")
    print(f"  AUROC {r['auroc']:.4f}   AUPRC {r['auprc']:.4f}   "
          f"Brier {r['brier']:.4f}")
    print(f"  calibration intercept {r['calibration_intercept']:+.3f} "
          f"(0 is ideal), slope {r['calibration_slope']:.3f} (1 is ideal)")
    print(f"  mean predicted risk {100 * r['mean_predicted']:.2f}% vs "
          f"observed {100 * r['prevalence']:.2f}%")
    print("  decision thresholds")
    print(f"    {'pt':>5} {'flagged%':>9} {'sens':>6} {'spec':>6} {'ppv':>6} "
          f"{'NB model':>9} {'NB all':>9} {'gain':>8}")
    for op in r["operating_points"]:
        pt = op["threshold"]
        nb = r["net_benefit"][pt]
        best_ref = max(nb["treat_all"], nb["treat_none"])
        print(f"    {pt:>5.2f} {op['flagged_pct']:>9.1f} "
              f"{op['sensitivity']:>6.3f} {op['specificity']:>6.3f} "
              f"{op['ppv']:>6.3f} {nb['model']:>9.4f} {nb['treat_all']:>9.4f} "
              f"{nb['model'] - best_ref:>+8.4f}")
