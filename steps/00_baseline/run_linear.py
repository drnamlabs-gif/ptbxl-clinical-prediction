# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Two floor models for MI detection on PTB-XL, evaluated the clinical way.

M0, demographics only: age and sex. This is the floor a clinical prediction
model has to clear before anyone cares about it, and TRIPOD+AI expects to see
it.

M1, distributional signal features plus demographics. Per lead mean, standard
deviation, min, max, 5th and 95th percentile, and RMS. These carry no ECG
morphology at all: no R peak detection, no ST segment measurement, no interval
timing. The point is to establish how much of the apparent performance comes
from gross amplitude statistics, so that a later model has a number to beat
that is not simply the prevalence.

One seed, no tuning beyond a fixed small regularisation grid on the validation
fold. Reported on the test fold once.
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from dataset import LEADS, load_cohort, split_masks  # noqa: E402
from eval_metrics import print_report, report  # noqa: E402

SEED = 0
RAW, CACHE, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)

signals, frame = load_cohort(RAW, CACHE)
masks = split_masks(frame)
y = frame["y"].to_numpy()
hv = frame["validated_by_human"].to_numpy().astype(bool)


def demographic_features(fr):
    age = fr["age"].to_numpy(dtype=float)
    sex = fr["sex"].to_numpy(dtype=float)
    return np.column_stack([age, sex]), ["age", "sex_female"]


def signal_features(sig):
    """Per lead distributional summaries. No morphology."""
    stats = [
        ("mean", sig.mean(axis=1)),
        ("std", sig.std(axis=1)),
        ("min", sig.min(axis=1)),
        ("max", sig.max(axis=1)),
        ("p05", np.percentile(sig, 5, axis=1)),
        ("p95", np.percentile(sig, 95, axis=1)),
        ("rms", np.sqrt((sig ** 2).mean(axis=1))),
    ]
    names = [f"{lead}_{sname}" for sname, _ in stats for lead in LEADS]
    return np.concatenate([v for _, v in stats], axis=1), names


print("\nbuilding features")
Xd, name_d = demographic_features(frame)
Xs, name_s = signal_features(signals)
print(f"  demographic: {Xd.shape}")
print(f"  signal: {Xs.shape}")

features = {
    "M0 demographics only (age, sex)": Xd,
    "M1 distributional signal features + demographics":
        np.column_stack([Xd, Xs]),
}

# The validation and test folds are 100% human validated by the dataset's own
# construction, so label quality is a property of the TRAINING set here, not of
# the evaluation. These two regimes are the experiment.
regimes = {
    "train on all labels": masks["train"],
    "train on human validated labels only": masks["train"] & hv,
}

print("\ntraining regimes")
for rname, m in regimes.items():
    print(f"  {rname}: n={int(m.sum())}, "
          f"prevalence={100 * y[m].mean():.2f}%")

results = {}
for flabel, X in features.items():
    for rlabel, train_mask in regimes.items():
        best = None
        for C in (0.001, 0.01, 0.1, 1.0):
            pipe = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=C, max_iter=5000, random_state=SEED),
            )
            pipe.fit(X[train_mask], y[train_mask])
            pv = pipe.predict_proba(X[masks["val"]])[:, 1]
            auc = roc_auc_score(y[masks["val"]], pv)
            if best is None or auc > best[0]:
                best = (auc, C, pipe)
        val_auc, C, pipe = best
        key = f"{flabel} | {rlabel}"
        print(f"\n{key}")
        print(f"  selected C={C} on the validation fold, "
              f"val AUROC {val_auc:.4f}")

        pt = pipe.predict_proba(X[masks["test"]])[:, 1]
        r = report(y[masks["test"]], pt, name=f"{key} | test fold 10")
        print_report(r)
        results[key] = dict(selected_C=C, val_auroc=val_auc,
                            n_train=int(train_mask.sum()), test=r)

with open(OUT / "linear_baselines.json", "w", encoding="utf-8") as fh:
    json.dump(results, fh, indent=2)
print(f"\nwrote {OUT / 'linear_baselines.json'}")
