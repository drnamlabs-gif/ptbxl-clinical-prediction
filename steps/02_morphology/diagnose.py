# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Diagnostics on the morphology feature set: where the measurement saturates,
where it is missing, and which measurements the model actually leans on."""

import sys
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
sys.path.insert(0, str(HERE))
from dataset import load_cohort, split_masks  # noqa: E402
import morphology as mo  # noqa: E402

RAW, CACHE, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
z = np.load(OUT / "morph_features.npz", allow_pickle=True)
X, names, ok = z["X"], list(z["names"]), z["ok"]
signals, frame = load_cohort(RAW, CACHE, verbose=False)
masks = split_masks(frame)
y = frame["y"].to_numpy()

print("1. saturation of the QRS offset search")
qd = X[:, names.index("qrs_dur")]
max_dur = (mo.PRE + int(0.12 * mo.FS) - 2) * 1000.0 / mo.FS
off_limit = int(0.12 * mo.FS) * 1000.0 / mo.FS
print(f"   the offset walk stops at J = R + {off_limit:.0f} ms by construction")
print(f"   QRS duration: median {np.nanmedian(qd):.0f} ms, "
      f"p90 {np.nanpercentile(qd, 90):.0f}, p99 {np.nanpercentile(qd, 99):.0f}, "
      f"max {np.nanmax(qd):.0f}")
sat = np.nansum(qd >= 200)
print(f"   records whose QRS offset hit the search limit: {int(sat)} "
      f"({100 * sat / len(qd):.2f}%)")
print(f"   in those records the J point, and therefore ST at J+60, is wrong")

print("\n2. missingness")
nan_per_feat = np.isnan(X).mean(axis=0)
print(f"   worst feature NaN rate: {100 * nan_per_feat.max():.3f}%")
print(f"   records with any NaN: "
      f"{100 * np.isnan(X).any(axis=1).mean():.3f}%")
print(f"   median beat failures: {int((~ok).sum())}")

print("\n3. redundancy check")
qrs_cols = [i for i, n in enumerate(names) if n.endswith("qrs_dur")]
block = X[:, qrs_cols]
identical = np.allclose(block, block[:, [0]], equal_nan=True)
print(f"   the 12 qrs_dur columns are identical copies: {identical}")
print(f"   so {len(qrs_cols) - 1} of the 113 features carry no extra "
      f"information")

print("\n4. what the linear model leans on (morphology + age + sex)")
Xd = np.column_stack([frame["age"].to_numpy(float),
                      frame["sex"].to_numpy(float)])
Xf = np.column_stack([Xd, X])
fnames = ["age", "sex"] + names
pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                     LogisticRegression(C=0.1, max_iter=5000, random_state=0))
pipe.fit(Xf[masks["train"]], y[masks["train"]])
coef = pipe[-1].coef_[0]
order = np.argsort(-np.abs(coef))[:20]
print(f"   {'feature':<18} {'coef':>8}   direction")
for i in order:
    sign = "raises MI risk" if coef[i] > 0 else "lowers MI risk"
    print(f"   {fnames[i]:<18} {coef[i]:>+8.3f}   {sign}")

print("\n5. which measurement families carry the weight")
fam = {}
for i, n in enumerate(fnames):
    key = n.split("_", 1)[1] if "_" in n and n not in ("age", "sex") else n
    fam.setdefault(key, []).append(abs(coef[i]))
for k in sorted(fam, key=lambda k: -np.sum(fam[k]))[:12]:
    print(f"   {k:<18} total |coef| {np.sum(fam[k]):>6.2f}  "
          f"over {len(fam[k])} features")
