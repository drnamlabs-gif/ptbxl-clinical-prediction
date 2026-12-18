# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Step 2. Measure real ECG morphology and see what it is worth.

Order of business, deliberately: check that the beat detection and the fiducial
points are sane BEFORE fitting anything. A morphology feature set that is built
on bad R peaks will still fit a model and still produce a number.

The floor to beat is 0.806, set in step 1: high passed distributional features
plus demographics plus device.
"""

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import signal as sps  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
sys.path.insert(0, str(HERE))
from dataset import load_cohort, split_masks  # noqa: E402
from eval_metrics import print_report, report  # noqa: E402
import morphology as mo  # noqa: E402

SEED, N_BOOT = 0, 1000
RAW, CACHE, OUT, FIG = (Path(sys.argv[1]), Path(sys.argv[2]),
                        Path(sys.argv[3]), Path(sys.argv[4]))
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

signals, frame = load_cohort(RAW, CACHE, verbose=False)
masks = split_masks(frame)
y = frame["y"].to_numpy()
pid = frame["patient_id"].to_numpy()

# ----------------------------------------------------------- feature extraction
feat_path = OUT / "morph_features.npz"
if feat_path.exists():
    z = np.load(feat_path, allow_pickle=True)
    X_morph, names, ok_mask = z["X"], list(z["names"]), z["ok"]
    print(f"loaded cached morphology features {X_morph.shape}")
else:
    t0 = time.time()
    rows, ok_list, names = [], [], None
    for i in range(len(signals)):
        vals, nm, ok, _, _, _ = mo.record_features(signals[i])
        rows.append(vals)
        ok_list.append(ok)
        if names is None:
            names = nm
        if (i + 1) % 4000 == 0:
            print(f"  {i + 1} / {len(signals)}  "
                  f"({time.time() - t0:.0f}s)")
    X_morph = np.asarray(rows, dtype=np.float32)
    ok_mask = np.asarray(ok_list)
    np.savez_compressed(feat_path, X=X_morph, names=np.array(names),
                        ok=ok_mask)
    print(f"extracted {X_morph.shape} in {time.time() - t0:.0f}s")

# ------------------------------------------------------------------------ QC
print("\nquality control on the detection, before any model")
npk = X_morph[:, names.index("n_peaks_detected")]
hr = X_morph[:, names.index("heart_rate")]
nb = X_morph[:, names.index("n_beats_used")]
qrsd = X_morph[:, names.index("qrs_dur")]
sat = X_morph[:, names.index("j_point_quality")]
print(f"  median beat could not be built: {int((~ok_mask).sum())} records "
      f"({100 * (~ok_mask).mean():.2f}%)")
print(f"  R peaks per 10 s record: median {np.nanmedian(npk):.0f}, "
      f"p5 {np.nanpercentile(npk, 5):.0f}, p95 {np.nanpercentile(npk, 95):.0f}")
print(f"  beats used in the median: median {np.nanmedian(nb):.0f}")
print(f"  heart rate: median {np.nanmedian(hr):.1f} bpm, "
      f"p1 {np.nanpercentile(hr, 1):.1f}, p99 {np.nanpercentile(hr, 99):.1f}")
implausible = np.sum((hr < 25) | (hr > 220))
print(f"  implausible heart rates (<25 or >220 bpm): {int(implausible)} "
      f"({100 * implausible / len(hr):.2f}%)")
print(f"  QRS duration: median {np.nanmedian(qrsd):.0f} ms, "
      f"p95 {np.nanpercentile(qrsd, 95):.0f} ms "
      f"(normal is roughly 80 to 100 ms)")
nan_rate = np.isnan(X_morph).mean(axis=0)
print(f"  features with any NaN: {int((nan_rate > 0).sum())} of {len(names)}, "
          f"worst rate {100 * nan_rate.max():.3f}%")
print(f"  J point quality (magnitude at J over magnitude at R, small is good): "
          f"median {np.nanmedian(sat):.3f}, p90 {np.nanpercentile(sat, 90):.3f}")

# ------------------------------------------------------------------ QC figure
pos = {e: i for i, e in enumerate(frame.index)}
norm_id = frame.index[(frame["y"] == 0)
                      & frame["superclasses"].apply(lambda s: s == ["NORM"])
                      & frame["validated_by_human"]][0]
mi_id = frame.index[(frame["y"] == 1)
                    & frame["superclasses"].apply(lambda s: s == ["MI"])
                    & frame["validated_by_human"]][0]

t_ms = (np.arange(mo.PRE + mo.POST + 1) - mo.PRE) * 1000.0 / mo.FS
show = ["II", "III", "AVF", "V2", "V3", "V4"]
fig, axes = plt.subplots(2, len(show), figsize=(16, 6.4), sharex=True)
for r, (rid, title, col) in enumerate([
        (norm_id, "NORM", "#1f6fb4"), (mi_id, "MI", "#b3324a")]):
    _, _, ok, beat, onset, offset = mo.record_features(signals[pos[rid]])
    iso_lo = mo.PRE + int(mo.ISO_FROM * mo.FS / 1000)
    iso_hi = mo.PRE + int(mo.ISO_TO * mo.FS / 1000)
    for c, lead in enumerate(show):
        li = mo.LEADS.index(lead)
        b = beat[:, li] - np.median(beat[iso_lo:iso_hi, li])
        ax = axes[r, c]
        ax.plot(t_ms, b, color=col, lw=1.6)
        ax.axhline(0, color="black", lw=0.7)
        ax.axvline(t_ms[onset], color="green", ls="--", lw=1.0)
        ax.axvline(t_ms[offset], color="purple", ls="--", lw=1.0)
        st_idx = min(len(b) - 1, offset + int(60 * mo.FS / 1000))
        ax.plot(t_ms[st_idx], b[st_idx], "o", color="black", ms=6)
        ax.set_title(f"{title}  {lead}" if r == 0 else f"{title}  {lead}",
                     fontsize=9)
        ax.grid(alpha=0.25)
        if r == 1:
            ax.set_xlabel("ms from R")
        if c == 0:
            ax.set_ylabel("mV")
fig.suptitle("Median beat with located fiducials. Green = QRS onset, "
             "purple = J point, black dot = ST measured at J+60 ms",
             fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(FIG / "median_beat_fiducials.png", dpi=140)
print(f"\nwrote {FIG / 'median_beat_fiducials.png'}")

# ------------------------------------------------------------------- models
Xd = np.column_stack([frame["age"].to_numpy(float),
                      frame["sex"].to_numpy(float)])
dev = pd.get_dummies(frame["device"], dummy_na=True).to_numpy(float)

sos = sps.butter(3, 0.5, btype="highpass", fs=mo.FS, output="sos")
filt = sps.sosfiltfilt(sos, signals, axis=1).astype(np.float32)
Xs = np.concatenate([filt.mean(axis=1), filt.std(axis=1), filt.min(axis=1),
                     filt.max(axis=1), np.percentile(filt, 5, axis=1),
                     np.percentile(filt, 95, axis=1),
                     np.sqrt((filt ** 2).mean(axis=1))], axis=1)

SETS = {
    "step 1 floor: stats + demographics + device":
        np.column_stack([Xd, dev, Xs]),
    "morphology only": X_morph,
    "morphology + demographics": np.column_stack([Xd, X_morph]),
    "morphology + demographics + device":
        np.column_stack([Xd, dev, X_morph]),
    "morphology + stats + demographics + device":
        np.column_stack([Xd, dev, Xs, X_morph]),
}

preds, results = {}, {}
for sname, X in SETS.items():
    for mname, build in [
        ("logistic", lambda C: make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(C=C, max_iter=5000, random_state=SEED))),
        ("boosted trees", lambda C: HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
            l2_regularization=C, early_stopping=True, random_state=SEED)),
    ]:
        grid = (0.001, 0.01, 0.1, 1.0) if mname == "logistic" else (0.0, 1.0)
        best = None
        for C in grid:
            m = build(C)
            m.fit(X[masks["train"]], y[masks["train"]])
            auc = roc_auc_score(y[masks["val"]],
                                m.predict_proba(X[masks["val"]])[:, 1])
            if best is None or auc > best[0]:
                best = (auc, C, m)
        val_auc, C, m = best
        key = f"{sname} | {mname}"
        p = m.predict_proba(X[masks["test"]])[:, 1]
        preds[key] = p
        results[key] = dict(n_features=int(X.shape[1]), hyper=C,
                            val_auroc=float(val_auc),
                            test_auroc=float(roc_auc_score(y[masks["test"]], p)))

print(f"\n{'feature set | model':<58} {'n':>5} {'val':>7} {'test AUROC':>11}")
for k, r in results.items():
    print(f"{k:<58} {r['n_features']:>5} {r['val_auroc']:>7.4f} "
          f"{r['test_auroc']:>11.4f}")

# -------------------------------------------------------------- bootstrap
yt = y[masks["test"]]
pid_t = pid[masks["test"]]
patients = np.unique(pid_t)
rows_by = {q: np.flatnonzero(pid_t == q) for q in patients}
rng = np.random.default_rng(SEED)
boot = [np.concatenate([rows_by[q] for q in rng.choice(patients,
                                                       len(patients),
                                                       replace=True)])
        for _ in range(N_BOOT)]


def delta(b, a, label):
    d = []
    for idx in boot:
        if len(np.unique(yt[idx])) < 2:
            continue
        d.append(roc_auc_score(yt[idx], preds[b][idx])
                 - roc_auc_score(yt[idx], preds[a][idx]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"  {label}\n    {np.mean(d):+.4f} [{lo:+.4f}, {hi:+.4f}]   "
          f"crosses zero: {lo < 0 < hi}")
    return [float(np.mean(d)), float(lo), float(hi)]


print("\npaired patient bootstrap against the step 1 floor")
floor = "step 1 floor: stats + demographics + device | logistic"
results["delta_morph_logistic"] = delta(
    "morphology + demographics + device | logistic", floor,
    "morphology replaces the distributional statistics, logistic")
results["delta_morph_trees"] = delta(
    "morphology + demographics + device | boosted trees", floor,
    "same, boosted trees")
results["delta_everything"] = delta(
    "morphology + stats + demographics + device | boosted trees", floor,
    "everything together, boosted trees")

best_key = max((k for k in preds), key=lambda k: results[k]["test_auroc"])
print_report(report(yt, preds[best_key], name=f"best: {best_key}"))
results["best"] = best_key

with open(OUT / "morphology_results.json", "w", encoding="utf-8") as fh:
    json.dump(results, fh, indent=2)
print(f"\nwrote {OUT / 'morphology_results.json'}")
