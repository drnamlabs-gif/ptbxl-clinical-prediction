# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Bootstrap confidence intervals and the two figures that carry the argument.

Discrimination differences on a test fold with 550 positives are small, so
every headline number gets a patient-level bootstrap interval. Resampling is
done over PATIENTS, not records, because some patients contribute several
recordings and resampling records would understate the uncertainty.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from dataset import LEADS, load_cohort, split_masks  # noqa: E402
from eval_metrics import calibration, calibration_curve_quantile  # noqa: E402
from eval_metrics import net_benefit  # noqa: E402

SEED = 0
N_BOOT = 2000
RAW, CACHE, OUT, FIG = (Path(sys.argv[1]), Path(sys.argv[2]),
                        Path(sys.argv[3]), Path(sys.argv[4]))
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

signals, frame = load_cohort(RAW, CACHE, verbose=False)
masks = split_masks(frame)
y = frame["y"].to_numpy()
hv = frame["validated_by_human"].to_numpy().astype(bool)
pid = frame["patient_id"].to_numpy()

age = frame["age"].to_numpy(dtype=float)
sex = frame["sex"].to_numpy(dtype=float)
Xd = np.column_stack([age, sex])
stats = [signals.mean(axis=1), signals.std(axis=1), signals.min(axis=1),
         signals.max(axis=1), np.percentile(signals, 5, axis=1),
         np.percentile(signals, 95, axis=1),
         np.sqrt((signals ** 2).mean(axis=1))]
Xs = np.concatenate(stats, axis=1)

SPECS = {
    "demographics only, all labels": (Xd, masks["train"]),
    "demographics only, human validated labels": (Xd, masks["train"] & hv),
    "signal statistics, all labels":
        (np.column_stack([Xd, Xs]), masks["train"]),
    "signal statistics, human validated labels":
        (np.column_stack([Xd, Xs]), masks["train"] & hv),
}
BEST_C = {"demographics only, all labels": 0.01,
          "demographics only, human validated labels": 0.01,
          "signal statistics, all labels": 1.0,
          "signal statistics, human validated labels": 1.0}

preds = {}
for name, (X, tm) in SPECS.items():
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=BEST_C[name], max_iter=5000,
                                            random_state=SEED))
    pipe.fit(X[tm], y[tm])
    preds[name] = pipe.predict_proba(X[masks["test"]])[:, 1]

yt = y[masks["test"]]
pid_t = pid[masks["test"]]
patients = np.unique(pid_t)
rows_by_patient = {q: np.flatnonzero(pid_t == q) for q in patients}

rng = np.random.default_rng(SEED)
boot_idx = []
for _ in range(N_BOOT):
    draw = rng.choice(patients, size=len(patients), replace=True)
    boot_idx.append(np.concatenate([rows_by_patient[q] for q in draw]))

print(f"test fold: {len(yt)} records, {len(patients)} patients, "
      f"{int(yt.sum())} positives")
print(f"patient-level bootstrap replicates: {N_BOOT}\n")


def ci(vals):
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


summary = {}
print(f"{'model':<46} {'AUROC':>22} {'cal. intercept':>22} {'cal. slope':>20}")
for name, p in preds.items():
    aucs, ints, slopes = [], [], []
    for idx in boot_idx:
        if len(np.unique(yt[idx])) < 2:
            continue
        aucs.append(roc_auc_score(yt[idx], p[idx]))
        i, s = calibration(yt[idx], p[idx])
        ints.append(i)
        slopes.append(s)
    a = roc_auc_score(yt, p)
    i0, s0 = calibration(yt, p)
    la, ha = ci(aucs)
    li, hi_ = ci(ints)
    ls, hs = ci(slopes)
    summary[name] = dict(auroc=a, auroc_ci=[la, ha],
                         calibration_intercept=i0, intercept_ci=[li, hi_],
                         calibration_slope=s0, slope_ci=[ls, hs])
    print(f"{name:<46} {a:.4f} [{la:.4f}, {ha:.4f}] "
          f"{i0:+.3f} [{li:+.3f}, {hi_:+.3f}] "
          f"{s0:.3f} [{ls:.3f}, {hs:.3f}]")

print("\npaired differences, human validated training minus all labels")
for feat in ("demographics only", "signal statistics"):
    a_name = f"{feat}, all labels"
    b_name = f"{feat}, human validated labels"
    d_auc, d_int = [], []
    for idx in boot_idx:
        if len(np.unique(yt[idx])) < 2:
            continue
        d_auc.append(roc_auc_score(yt[idx], preds[b_name][idx])
                     - roc_auc_score(yt[idx], preds[a_name][idx]))
        ib, _ = calibration(yt[idx], preds[b_name][idx])
        ia, _ = calibration(yt[idx], preds[a_name][idx])
        d_int.append(abs(ib) - abs(ia))
    la, ha = ci(d_auc)
    li, hi_ = ci(d_int)
    print(f"  {feat}")
    print(f"    delta AUROC            {np.mean(d_auc):+.4f} [{la:+.4f}, {ha:+.4f}]"
          f"   crosses zero: {la < 0 < ha}")
    print(f"    delta |cal. intercept| {np.mean(d_int):+.4f} [{li:+.4f}, {hi_:+.4f}]"
          f"   crosses zero: {li < 0 < hi_}")
    summary[f"delta {feat}"] = dict(
        auroc=[float(np.mean(d_auc)), la, ha],
        abs_intercept=[float(np.mean(d_int)), li, hi_])

with open(OUT / "bootstrap_summary.json", "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=2)

# ---------------------------------------------------------------- figure 1
COLORS = {"demographics only, all labels": "#8c8c8c",
          "demographics only, human validated labels": "#c7c7c7",
          "signal statistics, all labels": "#1f6fb4",
          "signal statistics, human validated labels": "#e07b39"}

grid = np.linspace(0.02, 0.60, 120)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

ax = axes[0]
for name, p in preds.items():
    nb, nb_all, nb_none = net_benefit(yt, p, grid)
    ax.plot(grid, nb, color=COLORS[name], lw=2, label=name)
_, nb_all, nb_none = net_benefit(yt, preds["signal statistics, all labels"], grid)
ax.plot(grid, nb_all, color="black", ls="--", lw=1.4, label="treat everyone")
ax.plot(grid, nb_none, color="black", ls=":", lw=1.4, label="treat no one")
ax.axhline(0, color="black", lw=0.6)
ax.set_xlabel("Threshold probability at which action is taken")
ax.set_ylabel("Net benefit")
ax.set_title("Decision curve, PTB-XL test fold 10\n"
             "MI detection, 2158 records, 550 positives")
ax.set_ylim(-0.08, 0.28)
ax.set_xlim(0.02, 0.60)
ax.legend(fontsize=8, loc="upper right", frameon=False)
ax.grid(alpha=0.25)

ax = axes[1]
ax.plot([0, 0.8], [0, 0.8], color="black", ls="--", lw=1.2,
        label="perfect calibration")
for name, p in preds.items():
    curve = calibration_curve_quantile(yt, p, n_bins=10)
    ax.plot(curve[:, 0], curve[:, 1], "o-", color=COLORS[name], lw=1.8,
            ms=5, label=name)
ax.set_xlabel("Mean predicted risk in decile")
ax.set_ylabel("Observed proportion with MI")
ax.set_title("Calibration, same test fold\n"
             "Dropping the machine labels makes the model under-predict risk")
ax.legend(fontsize=8, loc="upper left", frameon=False)
ax.grid(alpha=0.25)
ax.set_xlim(0, 0.8)
ax.set_ylim(0, 0.8)

fig.tight_layout()
fig.savefig(FIG / "decision_curve_and_calibration.png", dpi=150)
print(f"\nwrote {FIG / 'decision_curve_and_calibration.png'}")

# ---------------------------------------------------------------- figure 2
fig, ax = plt.subplots(figsize=(8, 5.2))
base = preds["signal statistics, all labels"]
alt = preds["signal statistics, human validated labels"]
nb_a, _, _ = net_benefit(yt, base, grid)
nb_b, _, _ = net_benefit(yt, alt, grid)
observed = nb_b - nb_a

print("\nbootstrapping the net benefit difference across thresholds")
diffs = np.empty((len(boot_idx), len(grid)))
for k, idx in enumerate(boot_idx):
    a, _, _ = net_benefit(yt[idx], base[idx], grid)
    b, _, _ = net_benefit(yt[idx], alt[idx], grid)
    diffs[k] = b - a
lo = np.percentile(diffs, 2.5, axis=0)
hi = np.percentile(diffs, 97.5, axis=0)
excludes_zero = (lo > 0) | (hi < 0)
print(f"  thresholds where the 95% interval excludes zero: "
      f"{int(excludes_zero.sum())} of {len(grid)}")

ax.fill_between(grid, lo, hi, color="#b3324a", alpha=0.18,
                label="95% patient bootstrap interval")
ax.plot(grid, observed, color="#b3324a", lw=2.2, label="observed difference")
ax.axhline(0, color="black", lw=1.2)
ax.set_xlabel("Threshold probability")
ax.set_ylabel("Net benefit, machine labels dropped minus all labels kept")
ax.set_title("Dropping a third of the training labels moves net benefit\n"
             "less than the sampling uncertainty, except below a threshold of 0.11")
ax.legend(fontsize=9, frameon=False, loc="lower left")
ax.grid(alpha=0.25)
ax.set_xlim(0.02, 0.60)
fig.tight_layout()
fig.savefig(FIG / "net_benefit_difference.png", dpi=150)
print(f"wrote {FIG / 'net_benefit_difference.png'}")
