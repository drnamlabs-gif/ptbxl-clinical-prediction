# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Step 1. How much of the 0.795 floor is recording artifact, not physiology?

The step 0 features are mean, sd, min, max, percentiles and RMS per lead. Every
one of those is inflated by baseline wander and by broadband noise. The example
plot showed exactly that wander in the inferior leads of an infarction record.
So the floor may be reading how the recording was made rather than what the
heart was doing.

Five probes, in increasing strength of evidence:

  P1  Can the dataset's own artifact ANNOTATIONS predict MI on their own?
      Correlational, and confounded: a flag exists only where a human looked.
  P2  Can artifact MEASURED FROM THE SIGNAL predict MI on its own?
      Low frequency power ratio for wander, high frequency ratio for noise,
      flat sample fraction. No human in the loop.
  P3  Can the recording DEVICE predict MI on its own? Era and site confound.
  P4  Does the step 0 model hold up on the subset with no artifact annotation?
  P5  THE DECISIVE ONE. High pass filter every record at 0.5 Hz, which removes
      baseline wander and nothing cardiac, recompute the identical features,
      and refit. If AUROC collapses, the floor was wander.

P5 is an intervention on the signal, not a correlation, which is why it decides.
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
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from dataset import LEADS, load_cohort, split_masks  # noqa: E402
from eval_metrics import calibration  # noqa: E402

SEED, N_BOOT, FS = 0, 1000, 100.0
RAW, CACHE, OUT, FIG = (Path(sys.argv[1]), Path(sys.argv[2]),
                        Path(sys.argv[3]), Path(sys.argv[4]))
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

signals, frame = load_cohort(RAW, CACHE, verbose=False)
masks = split_masks(frame)
y = frame["y"].to_numpy()
pid = frame["patient_id"].to_numpy()
print(f"cohort {signals.shape}, test fold {int(masks['test'].sum())} records")


def stat_features(sig):
    """The identical feature set used in step 0."""
    return np.concatenate([
        sig.mean(axis=1), sig.std(axis=1), sig.min(axis=1), sig.max(axis=1),
        np.percentile(sig, 5, axis=1), np.percentile(sig, 95, axis=1),
        np.sqrt((sig ** 2).mean(axis=1))], axis=1)


Xd = np.column_stack([frame["age"].to_numpy(float),
                      frame["sex"].to_numpy(float)])

# ---------------------------------------------------------------- P1 flags
flag_cols = ["baseline_drift", "static_noise", "burst_noise",
             "electrodes_problems", "extra_beats", "pacemaker"]
flags = np.column_stack([frame[c].notna().to_numpy(float) for c in flag_cols])
print("\nP1. artifact annotation rates")
for c, col in zip(flag_cols, flags.T):
    print(f"  {c:<22} annotated in {100 * col.mean():5.2f}% of records, "
          f"MI rate when annotated {100 * y[col == 1].mean():5.2f}% "
          f"vs {100 * y[col == 0].mean():5.2f}% when not")

# ------------------------------------------------------------ P2 measured
print("\nP2. measuring artifact from the signal itself")
freqs, psd = sps.welch(signals, fs=FS, nperseg=256, axis=1)
total = psd.sum(axis=1) + 1e-12
lf = psd[:, freqs <= 0.5, :].sum(axis=1) / total      # baseline wander
hf = psd[:, freqs >= 40.0, :].sum(axis=1) / total     # broadband noise
flat = (np.abs(np.diff(signals, axis=1)) < 1e-6).mean(axis=1)
measured = np.column_stack([lf, hf, flat])
print(f"  wander power ratio: median {np.median(lf):.4f}, "
      f"p95 {np.percentile(lf, 95):.4f}")
print(f"  MI records have median wander {np.median(lf[y == 1]):.4f}, "
      f"non-MI {np.median(lf[y == 0]):.4f}")
print(f"  high frequency ratio: MI {np.median(hf[y == 1]):.5f}, "
      f"non-MI {np.median(hf[y == 0]):.5f}")

# ------------------------------------------------------------- P3 device
dev = pd.get_dummies(frame["device"], dummy_na=True).to_numpy(float)
print(f"\nP3. device one-hot: {dev.shape[1]} categories")

# ------------------------------------------------------- P5 the intervention
print("\nP5. high pass filtering at 0.5 Hz and recomputing the same features")
sos = sps.butter(3, 0.5, btype="highpass", fs=FS, output="sos")
filtered = sps.sosfiltfilt(sos, signals, axis=1).astype(np.float32)
res_lf = (sps.welch(filtered, fs=FS, nperseg=256, axis=1)[1][:, freqs <= 0.5, :]
          .sum(axis=1) / (sps.welch(filtered, fs=FS, nperseg=256,
                                    axis=1)[1].sum(axis=1) + 1e-12))
print(f"  wander power ratio after filtering: median {np.median(res_lf):.5f} "
      f"(was {np.median(lf):.4f})")

Xs_raw = stat_features(signals)
Xs_filt = stat_features(filtered)

MODELS = {
    "P1 artifact annotation flags only": flags,
    "P2 spectral shape only (LF share, HF share, flatness)": measured,
    "P3 recording device only": dev,
    "step 0: demographics only": Xd,
    "step 0: signal statistics + demographics": np.column_stack([Xd, Xs_raw]),
    "P5 same features after 0.5 Hz high pass": np.column_stack([Xd, Xs_filt]),
    "P5b high passed signal features, no demographics": Xs_filt,
    "P6 demographics + device": np.column_stack([Xd, dev]),
    "P6b high passed features + demographics + device":
        np.column_stack([Xd, dev, Xs_filt]),
}

preds, results = {}, {}
for name, X in MODELS.items():
    best = None
    for C in (0.001, 0.01, 0.1, 1.0):
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=C, max_iter=5000,
                                                random_state=SEED))
        pipe.fit(X[masks["train"]], y[masks["train"]])
        auc = roc_auc_score(y[masks["val"]],
                            pipe.predict_proba(X[masks["val"]])[:, 1])
        if best is None or auc > best[0]:
            best = (auc, C, pipe)
    val_auc, C, pipe = best
    p = pipe.predict_proba(X[masks["test"]])[:, 1]
    preds[name] = p
    results[name] = dict(n_features=X.shape[1], C=C, val_auroc=val_auc,
                         test_auroc=float(roc_auc_score(y[masks["test"]], p)))

# -------------------------------------------- P4 clean subset of the test fold
any_flag = flags.max(axis=1) > 0
clean_test = masks["test"] & ~any_flag
print(f"\nP4. test records with no artifact annotation at all: "
      f"{int(clean_test.sum())} of {int(masks['test'].sum())}")

yt = y[masks["test"]]
clean_within_test = ~any_flag[masks["test"]]

print(f"\n{'model':<52} {'n_feat':>7} {'test AUROC':>11} {'clean only':>11}")
for name, r in results.items():
    p = preds[name]
    sub = roc_auc_score(yt[clean_within_test], p[clean_within_test])
    r["test_auroc_clean_subset"] = float(sub)
    print(f"{name:<52} {r['n_features']:>7} {r['test_auroc']:>11.4f} "
          f"{sub:>11.4f}")

# ------------------------------------------------- bootstrap the P5 difference
pid_t = pid[masks["test"]]
patients = np.unique(pid_t)
rows = {q: np.flatnonzero(pid_t == q) for q in patients}
rng = np.random.default_rng(SEED)
boot = [np.concatenate([rows[q] for q in rng.choice(patients, len(patients),
                                                    replace=True)])
        for _ in range(N_BOOT)]

def paired_delta(name_b, name_a, label):
    d = []
    for idx in boot:
        if len(np.unique(yt[idx])) < 2:
            continue
        d.append(roc_auc_score(yt[idx], preds[name_b][idx])
                 - roc_auc_score(yt[idx], preds[name_a][idx]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"  {label}")
    print(f"    delta AUROC {np.mean(d):+.4f} [{lo:+.4f}, {hi:+.4f}]   "
          f"crosses zero: {lo < 0 < hi}")
    return [float(np.mean(d)), float(lo), float(hi)]


print("\npaired bootstraps on the test fold")
results["P5_delta_auroc"] = paired_delta(
    "P5 same features after 0.5 Hz high pass",
    "step 0: signal statistics + demographics",
    "P5. removing baseline wander: high passed minus raw")
results["device_adds_to_demographics"] = paired_delta(
    "P6 demographics + device", "step 0: demographics only",
    "P6. does knowing the machine add to age and sex?")
results["signal_adds_over_device"] = paired_delta(
    "P6b high passed features + demographics + device",
    "P6 demographics + device",
    "P6b. does the waveform still add once the machine is known?")

with open(OUT / "artifact_probes.json", "w", encoding="utf-8") as fh:
    json.dump(results, fh, indent=2)

# ------------------------------------------------------------------- figure
fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))

ax = axes[0]
names = ["P1 artifact annotation flags only",
         "P3 recording device only",
         "step 0: demographics only",
         "P2 spectral shape only (LF share, HF share, flatness)",
         "P6 demographics + device",
         "step 0: signal statistics + demographics",
         "P5 same features after 0.5 Hz high pass",
         "P6b high passed features + demographics + device"]
short = ["artifact\nannotations", "recording\ndevice", "age + sex",
         "spectral\nshape", "age, sex\n+ device", "step 0\nfeatures",
         "high passed\nfeatures", "high passed\n+ device"]
vals = [results[n]["test_auroc"] for n in names]
cols = ["#c7c7c7", "#c7c7c7", "#8c8c8c", "#8c8c8c", "#8c8c8c",
        "#1f6fb4", "#e07b39", "#2f8f5b"]
ax.bar(range(len(vals)), vals, color=cols)
ax.axhline(0.5, color="black", ls="--", lw=1.2)
ax.set_xticks(range(len(vals)))
ax.set_xticklabels(short, fontsize=8, rotation=20, ha="right")
ax.set_ylabel("Test fold AUROC")
ax.set_ylim(0.45, 0.85)
for i, v in enumerate(vals):
    ax.text(i, v + 0.006, f"{v:.3f}", ha="center", fontsize=9)
ax.set_title("What each kind of information is worth on its own\n"
             "Dashed line is chance")
ax.grid(alpha=0.25, axis="y")

ax = axes[1]
bins = np.linspace(0, 0.6, 60)
ax.hist(lf.mean(axis=1)[y == 0], bins=bins, alpha=0.55, density=True,
        color="#1f6fb4", label="no infarction")
ax.hist(lf.mean(axis=1)[y == 1], bins=bins, alpha=0.55, density=True,
        color="#b3324a", label="infarction")
ax.set_xlabel("Baseline wander: share of signal power below 0.5 Hz")
ax.set_ylabel("Density")
ax.set_title("The two label groups wander almost identically,\n"
             "and filtering it out costs no accuracy. Hypothesis refuted.")
ax.legend(frameon=False, fontsize=9)
ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(FIG / "artifact_probes.png", dpi=150)
print(f"\nwrote {FIG / 'artifact_probes.png'}")
