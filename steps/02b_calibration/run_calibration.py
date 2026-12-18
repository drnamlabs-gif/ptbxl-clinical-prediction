# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Step 2b. Fix the calibration, and select models by what is reported.

Three times now, discrimination improved while calibration did not. The best
step 2 model reaches AUROC 0.918 and predicts a mean risk of 22.2% against an
observed 25.5%, a calibration intercept of +0.357. A model that is wrong about
the level of risk cannot be acted on at a fixed threshold, which is the only way
a risk model is ever used.

This step does four things, in order:

  1. DIAGNOSE. Measure calibration on the validation fold as well as the test
     fold. If the model is miscalibrated on both, it is a property of the model.
     If only on the test fold, it is a shift between folds. These need different
     fixes, so guessing is not allowed.
  2. RECALIBRATE, fitting on fold 9 only, never on fold 10. Three methods of
     increasing flexibility: intercept only, Platt scaling, isotonic.
  3. RESELECT. Choose the hyperparameter on fold 9 by calibration and by net
     benefit rather than by AUROC, and see whether a different model wins.
  4. OPTIMISE THE RIGHT THING. At a target threshold the cost of a false
     positive relative to a true positive is pt / (1 - pt). Train with class
     weights that encode that ratio and compare net benefit at that threshold
     against the model trained with the default symmetric loss.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import signal as sps  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import brier_score_loss, roc_auc_score  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from dataset import load_cohort, split_masks  # noqa: E402
from eval_metrics import (calibration, calibration_curve_quantile,  # noqa: E402
                          net_benefit)

SEED, N_BOOT = 0, 1000
RAW, CACHE, MORPH, OUT, FIG = (Path(sys.argv[1]), Path(sys.argv[2]),
                               Path(sys.argv[3]), Path(sys.argv[4]),
                               Path(sys.argv[5]))
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

signals, frame = load_cohort(RAW, CACHE, verbose=False)
masks = split_masks(frame)
y = frame["y"].to_numpy()
pid = frame["patient_id"].to_numpy()

z = np.load(MORPH / "morph_features.npz", allow_pickle=True)
X_morph = z["X"]
Xd = np.column_stack([frame["age"].to_numpy(float),
                      frame["sex"].to_numpy(float)])
dev = pd.get_dummies(frame["device"], dummy_na=True).to_numpy(float)
sos = sps.butter(3, 0.5, btype="highpass", fs=100.0, output="sos")
filt = sps.sosfiltfilt(sos, signals, axis=1).astype(np.float32)
Xs = np.concatenate([filt.mean(axis=1), filt.std(axis=1), filt.min(axis=1),
                     filt.max(axis=1), np.percentile(filt, 5, axis=1),
                     np.percentile(filt, 95, axis=1),
                     np.sqrt((filt ** 2).mean(axis=1))], axis=1)
X = np.column_stack([Xd, dev, Xs, X_morph])
tr, va, te = masks["train"], masks["val"], masks["test"]
print(f"features {X.shape}, train {tr.sum()}, val {va.sum()}, test {te.sum()}")
print(f"prevalence: train {100 * y[tr].mean():.2f}%, "
      f"val {100 * y[va].mean():.2f}%, test {100 * y[te].mean():.2f}%")


def fit_gb(l2=0.0, weight=None, seed=SEED):
    m = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
        l2_regularization=l2, early_stopping=True, random_state=seed,
        class_weight=weight)
    m.fit(X[tr], y[tr])
    return m


def describe(y_true, p, label):
    i, s = calibration(y_true, p)
    print(f"  {label:<44} mean predicted {100 * p.mean():5.2f}%  "
          f"observed {100 * y_true.mean():5.2f}%  "
          f"intercept {i:+.3f}  slope {s:.3f}  "
          f"Brier {brier_score_loss(y_true, p):.4f}  "
          f"AUROC {roc_auc_score(y_true, p):.4f}")
    return dict(mean_predicted=float(p.mean()), observed=float(y_true.mean()),
                intercept=float(i), slope=float(s),
                brier=float(brier_score_loss(y_true, p)),
                auroc=float(roc_auc_score(y_true, p)))


results = {}

# ------------------------------------------------------------- 1. diagnose
print("\n1. DIAGNOSIS: is the miscalibration a model property or a fold shift?")
base = fit_gb(l2=0.0)
p_va = base.predict_proba(X[va])[:, 1]
p_te = base.predict_proba(X[te])[:, 1]
p_tr = base.predict_proba(X[tr])[:, 1]
results["diagnosis"] = {
    "train": describe(y[tr], p_tr, "on the training folds (optimistic)"),
    "val": describe(y[va], p_va, "on validation fold 9"),
    "test": describe(y[te], p_te, "on test fold 10"),
}

print("\n  what differs between the folds")
for name, m in [("train", tr), ("val", va), ("test", te)]:
    sub = frame.loc[m]
    print(f"    {name:<6} MI {100 * y[m].mean():5.2f}%  "
          f"human validated {100 * sub['validated_by_human'].mean():6.2f}%  "
          f"median age {sub['age'].median():.0f}  "
          f"female {100 * sub['sex'].mean():.1f}%")

# ---------------------------------------------------------- 2. recalibrate
print("\n2. RECALIBRATION, every mapping fitted on fold 9 only")


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


# intercept only: shift the logit so the mean predicted risk matches fold 9
lo, hi = -5.0, 5.0
for _ in range(200):
    mid = 0.5 * (lo + hi)
    if np.mean(1 / (1 + np.exp(-(logit(p_va) + mid)))) < y[va].mean():
        lo = mid
    else:
        hi = mid
shift = 0.5 * (lo + hi)
p_te_shift = 1 / (1 + np.exp(-(logit(p_te) + shift)))

platt = LogisticRegression(C=1e12, max_iter=1000)
platt.fit(logit(p_va).reshape(-1, 1), y[va])
p_te_platt = platt.predict_proba(logit(p_te).reshape(-1, 1))[:, 1]

iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
iso.fit(p_va, y[va])
p_te_iso = iso.predict(p_te)

variants = {
    "uncalibrated": p_te,
    f"intercept shift ({shift:+.3f} in logit)": p_te_shift,
    "Platt scaling": p_te_platt,
    "isotonic": p_te_iso,
}
results["recalibration"] = {}
for name, p in variants.items():
    results["recalibration"][name] = describe(y[te], p, name)

# ------------------------------------------------- 3. select by calibration
print("\n3. RESELECTION: pick the hyperparameter on fold 9 by three criteria")
GRID = [0.0, 0.1, 1.0, 10.0]
TARGET = (0.10, 0.30)
cand = {}
for l2 in GRID:
    m = fit_gb(l2=l2)
    pv = m.predict_proba(X[va])[:, 1]
    i, s = calibration(y[va], pv)
    grid = np.linspace(TARGET[0], TARGET[1], 40)
    nb, nb_all, _ = net_benefit(y[va], pv, grid)
    cand[l2] = dict(model=m, auroc=roc_auc_score(y[va], pv),
                    abs_intercept=abs(i), mean_nb=float(np.mean(nb)))
print(f"  {'l2':>6} {'val AUROC':>10} {'|intercept|':>12} "
      f"{'mean NB 0.10-0.30':>18}")
for l2, c in cand.items():
    print(f"  {l2:>6} {c['auroc']:>10.4f} {c['abs_intercept']:>12.3f} "
          f"{c['mean_nb']:>18.4f}")
picks = {
    "by AUROC": max(cand, key=lambda k: cand[k]["auroc"]),
    "by calibration": min(cand, key=lambda k: cand[k]["abs_intercept"]),
    "by net benefit": max(cand, key=lambda k: cand[k]["mean_nb"]),
}
print(f"  selections: {picks}")
results["selection"] = {k: float(v) for k, v in picks.items()}

# --------------------------------------------- 4. optimise the right thing
print("\n4. TRAINING WITH THE COST RATIO OF THE TARGET THRESHOLD")
pt = 0.20
w = pt / (1 - pt)
print(f"  at pt={pt}, a false positive costs {w:.3f} of a true positive,")
print(f"  so the positive class is weighted {1 / w:.2f} times the negative")
weighted = fit_gb(l2=0.0, weight={0: 1.0, 1: float(1 / w)})
p_te_w = weighted.predict_proba(X[te])[:, 1]
iso_w = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
iso_w.fit(weighted.predict_proba(X[va])[:, 1], y[va])
p_te_w_iso = iso_w.predict(p_te_w)
results["cost_weighted"] = {
    "weighted, uncalibrated": describe(y[te], p_te_w, "cost weighted, raw"),
    "weighted, isotonic": describe(y[te], p_te_w_iso,
                                   "cost weighted then isotonic"),
}

# ----------------------------------------------- net benefit of every variant
print("\nNET BENEFIT at the thresholds that matter")
final = dict(variants)
final["cost weighted + isotonic"] = p_te_w_iso
grid = np.array([0.10, 0.15, 0.20, 0.25, 0.30])
nb_all = net_benefit(y[te], p_te, grid)[1]
print(f"  {'variant':<36} " + "  ".join(f"pt={t:.2f}" for t in grid))
for name, p in final.items():
    nb, _, _ = net_benefit(y[te], p, grid)
    print(f"  {name:<36} " + "  ".join(f"{v:7.4f}" for v in nb))
print(f"  {'treat everyone':<36} " + "  ".join(f"{v:7.4f}" for v in nb_all))
results["net_benefit_grid"] = {
    name: dict(zip([f"{t:.2f}" for t in grid],
                   [float(v) for v in net_benefit(y[te], p, grid)[0]]))
    for name, p in final.items()}

# --------------------------------------------------------------- bootstrap
yt = y[te]
pid_t = pid[te]
patients = np.unique(pid_t)
rows_by = {q: np.flatnonzero(pid_t == q) for q in patients}
rng = np.random.default_rng(SEED)
boot = [np.concatenate([rows_by[q] for q in rng.choice(patients,
                                                       len(patients),
                                                       replace=True)])
        for _ in range(N_BOOT)]

print("\npaired bootstrap, isotonic minus uncalibrated")
for metric, fn in [("|calibration intercept|",
                    lambda yy, pp: abs(calibration(yy, pp)[0])),
                   ("Brier", brier_score_loss),
                   ("AUROC", roc_auc_score),
                   ("net benefit at 0.20",
                    lambda yy, pp: net_benefit(yy, pp, [0.20])[0][0])]:
    d = []
    for idx in boot:
        if len(np.unique(yt[idx])) < 2:
            continue
        d.append(fn(yt[idx], p_te_iso[idx]) - fn(yt[idx], p_te[idx]))
    lo_, hi_ = np.percentile(d, [2.5, 97.5])
    print(f"  {metric:<26} {np.mean(d):+.4f} [{lo_:+.4f}, {hi_:+.4f}]   "
          f"crosses zero: {lo_ < 0 < hi_}")
    results[f"delta_{metric}"] = [float(np.mean(d)), float(lo_), float(hi_)]

with open(OUT / "calibration_results.json", "w", encoding="utf-8") as fh:
    json.dump(results, fh, indent=2)

# ------------------------------------------------------------------ figure
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
COL = {"uncalibrated": "#b3324a", "Platt scaling": "#8c8c8c",
       "isotonic": "#1f6fb4", "cost weighted + isotonic": "#2f8f5b"}
ax = axes[0]
ax.plot([0, 0.9], [0, 0.9], "k--", lw=1.2, label="perfect calibration")
for name in ["uncalibrated", "Platt scaling", "isotonic"]:
    c = calibration_curve_quantile(yt, final[name], n_bins=10)
    ax.plot(c[:, 0], c[:, 1], "o-", color=COL[name], lw=1.8, ms=5, label=name)
ax.set_xlabel("Mean predicted risk in decile")
ax.set_ylabel("Observed proportion with MI")
ax.set_title("Calibration on test fold 10\n"
             "Every mapping was fitted on fold 9, never on fold 10")
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.grid(alpha=0.25)
ax.set_xlim(0, 0.9)
ax.set_ylim(0, 0.9)

ax = axes[1]
g = np.linspace(0.02, 0.60, 120)
for name in ["uncalibrated", "isotonic", "cost weighted + isotonic"]:
    nb, _, _ = net_benefit(yt, final[name], g)
    ax.plot(g, nb, color=COL[name], lw=2, label=name)
nb, nb_a, nb_n = net_benefit(yt, final["isotonic"], g)
ax.plot(g, nb_a, "k--", lw=1.3, label="treat everyone")
ax.plot(g, nb_n, "k:", lw=1.3, label="treat no one")
ax.axvspan(0.10, 0.30, color="#f0c419", alpha=0.15,
           label="threshold band of interest")
ax.set_xlabel("Threshold probability")
ax.set_ylabel("Net benefit")
ax.set_title("Net benefit after recalibration\n"
             "The three curves lie on top of each other: fixing the level of\n"
             "risk does not by itself improve decisions at a chosen threshold")
ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.grid(alpha=0.25)
ax.set_xlim(0.02, 0.60)
ax.set_ylim(-0.05, 0.28)

fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(FIG / "calibration_and_net_benefit.png", dpi=150)
print(f"\nwrote {FIG / 'calibration_and_net_benefit.png'}")
