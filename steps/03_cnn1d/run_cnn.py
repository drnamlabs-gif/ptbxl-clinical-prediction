# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Step 3. Does a convolutional net on the raw waveform beat measured morphology?

The comparison point is step 2: AUROC 0.9176 from 201 features, of which 103 are
quantities a cardiologist can name, with a Platt correction fitted on fold 9 as
established in step 2b. The reference model is refitted here rather than quoted,
so that the comparison is paired on the same test records.

Three axes, from step 2b, and all three have to be reported:
  AUROC            how well the model ranks
  calibration      whether the number can be read as a risk
  net benefit      whether acting at a given threshold is worthwhile

Three configurations, each at several seeds, so that any difference between them
can be told apart from seed noise:
  12 lead             the real model
  lead II only        does the network use the spatial information, or would one
                      lead do? Step 2 measured all 12 leads and the largest
                      coefficient was in aVL, so it should matter.
  no augmentation     is the augmentation doing anything, or is it decoration?
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
sys.path.insert(0, str(HERE))
import dl_common as dl  # noqa: E402
from eval_metrics import (calibration, calibration_curve_quantile,  # noqa: E402
                          net_benefit, print_report, report)
from cnn1d import ECGCNN  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("raw")
ap.add_argument("cache")
ap.add_argument("out")
ap.add_argument("fig")
ap.add_argument("--morph",
                default=str(HERE.parents[0] / "02_morphology" / "results"))
ap.add_argument("--epochs", type=int, default=80)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--smoke", action="store_true",
                help="one seed, 4 epochs, 100 bootstrap: wiring check only")
ap.add_argument("--figures-only", action="store_true",
                help="redraw from saved results, no training")
A = ap.parse_args()
if A.smoke:
    A.epochs, A.seeds, A.boot = 4, 1, 100
OUT, FIG = Path(A.out), Path(A.fig)
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

PT = 0.20                       # the decision threshold carried from step 0
NB_GRID = np.linspace(0.05, 0.50, 91)
COL = {"step 2 morphology + Platt": "#1f6fb4",
       "CNN 12 lead + Platt": "#b3324a",
       "CNN lead II only + Platt": "#e08a1e",
       "CNN 12 lead, no augmentation + Platt": "#5a5a5a"}


# ------------------------------------------------------------------- figures
def make_figures(preds, reports, runs, deltas, y_test):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    ax = axes[0]
    for k, c in COL.items():
        fpr, tpr, _ = roc_curve(y_test, preds[k])
        ax.plot(fpr, tpr, color=c, lw=1.8,
                label=f"{k.replace(' + Platt', '')}  {reports[k]['auroc']:.4f}")
    ax.plot([0, 1], [0, 1], color="black", lw=0.8, ls=":")
    ax.set_xlabel("1 - specificity")
    ax.set_ylabel("sensitivity")
    ax.set_title("Discrimination: the CNN wins here", fontsize=11)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)

    ax = axes[1]
    for k, c in [("step 2 morphology + Platt",
                  COL["step 2 morphology + Platt"]),
                 ("CNN 12 lead, raw", "#d9a3ad"),
                 ("CNN 12 lead + Platt", COL["CNN 12 lead + Platt"])]:
        rows = calibration_curve_quantile(y_test, preds[k], n_bins=10)
        ax.plot(100 * rows[:, 0], 100 * rows[:, 1], "o-", color=c, lw=1.6,
                ms=4, label=f"{k}  intercept "
                            f"{reports[k]['calibration_intercept']:+.3f}")
    ax.plot([0, 100], [0, 100], color="black", lw=0.8, ls=":")
    ax.set_xlabel("predicted risk, %")
    ax.set_ylabel("observed risk, %")
    ax.set_title("Calibration: the CNN over-predicts, Platt fixes it",
                 fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)

    ax = axes[2]
    for k, c in [("step 2 morphology + Platt",
                  COL["step 2 morphology + Platt"]),
                 ("CNN 12 lead + Platt", COL["CNN 12 lead + Platt"])]:
        nb, nb_all, nb_none = net_benefit(y_test, preds[k], NB_GRID)
        ax.plot(NB_GRID, nb, color=c, lw=1.8, label=k.replace(" + Platt", ""))
    _, nb_all, nb_none = net_benefit(y_test, preds["step 2 morphology + Platt"],
                                     NB_GRID)
    ax.plot(NB_GRID, nb_all, color="black", lw=1.0, ls="--", label="treat all")
    ax.plot(NB_GRID, nb_none, color="black", lw=1.0, ls=":", label="treat none")
    ax.axvline(PT, color="gray", lw=0.8)
    ax.set_ylim(-0.02, 0.30)
    ax.set_xlabel("threshold probability")
    ax.set_ylabel("net benefit")
    ax.set_title("Decision curve: the gap is inside the noise", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    da, dn = deltas["AUROC"], deltas[f"net benefit at pt = {PT}"]
    fig.suptitle(
        f"CNN on the raw waveform against 103 measured morphology features: "
        f"AUROC {da['point']:+.4f} [{da['lo']:+.4f}, {da['hi']:+.4f}], "
        f"but net benefit at {PT:g} only {dn['point']:+.4f} "
        f"[{dn['lo']:+.4f}, {dn['hi']:+.4f}], which includes zero",
        fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG / "cnn_three_axes.png", dpi=140)
    print(f"\nwrote {FIG / 'cnn_three_axes.png'}")

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for cname, c in [("12 lead", COL["CNN 12 lead + Platt"]),
                     ("lead II only", COL["CNN lead II only + Platt"]),
                     ("12 lead, no augmentation",
                      COL["CNN 12 lead, no augmentation + Platt"])]:
        for i, r in enumerate(runs[cname]["seeds"]):
            h = r["history"]
            ax.plot([e["epoch"] for e in h], [e["val_auroc"] for e in h],
                    color=c, lw=1.3, alpha=0.8, label=cname if i == 0 else None)
    ax.axhline(reports["step 2 morphology + Platt"]["auroc"], color="black",
               lw=1.0, ls="--", label="step 2 morphology, test")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation AUROC, fold 9")
    ax.set_title("Training, every seed shown", fontsize=11)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "cnn_training.png", dpi=140)
    print(f"wrote {FIG / 'cnn_training.png'}")


if A.figures_only:
    saved = json.load(open(OUT / "cnn_results.json"))
    z = np.load(OUT / "cnn_test_predictions.npz")
    y_test = z["y_test"]
    preds = {k[2:].replace("_", " "): z[k] for k in z.files
             if k.startswith("p_") and k != "p_ref"}
    make_figures(preds, saved["reports"], saved["runs"], saved["deltas"],
                 y_test)
    raise SystemExit(0)

device = dl.pick_device()

# ------------------------------------------------------------------- the data
print("\n=== data ===")
data = dl.load_tensors(A.raw, A.cache, verbose=True)
y, masks, frame = data["y"], data["masks"], data["frame"]
y_val, y_test = y[masks["val"]], y[masks["test"]]
pid_test = data["pid"][masks["test"]]
boot = dl.patient_bootstrap(pid_test, n_boot=A.boot, seed=0)
print(f"patient bootstrap: {len(np.unique(pid_test))} patients in the test "
      f"fold, {len(y_test)} records, {A.boot} resamples")

# -------------------------------------------------- the step 2 reference model
print("\n=== reference: step 2 morphology model, refitted ===")
zm = np.load(Path(A.morph) / "morph_features.npz", allow_pickle=True)
X_morph = zm["X"]
hyper = json.load(open(Path(A.morph) / "morphology_results.json"))[
    "morphology + stats + demographics + device | boosted trees"]["hyper"]

Xd = np.column_stack([frame["age"].to_numpy(float),
                      frame["sex"].to_numpy(float)])
dev = pd.get_dummies(frame["device"], dummy_na=True).to_numpy(float)
raw_sig = data["x"] * data["scale"][None, :, None]      # back to mV
f = raw_sig.transpose(0, 2, 1)
Xs = np.concatenate([f.mean(axis=1), f.std(axis=1), f.min(axis=1),
                     f.max(axis=1), np.percentile(f, 5, axis=1),
                     np.percentile(f, 95, axis=1),
                     np.sqrt((f ** 2).mean(axis=1))], axis=1)
X_ref = np.column_stack([Xd, dev, Xs, X_morph])
del f, raw_sig

ref = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                     max_leaf_nodes=31,
                                     l2_regularization=hyper,
                                     early_stopping=True, random_state=0)
ref.fit(X_ref[masks["train"]], y[masks["train"]])
p_ref_val = ref.predict_proba(X_ref[masks["val"]])[:, 1]
p_ref_test = ref.predict_proba(X_ref[masks["test"]])[:, 1]
platt_ref = dl.fit_platt(p_ref_val, y_val)
p_ref = platt_ref(p_ref_test)
print(f"  {X_ref.shape[1]} features, l2 = {hyper}")
print(f"  test AUROC {roc_auc_score(y_test, p_ref_test):.4f}")
print(f"  Platt from fold 9: a = {platt_ref.a:.3f}, b = {platt_ref.b:+.3f}")

# ----------------------------------------------------------------- the configs
CONFIGS = {
    "12 lead": dict(leads=None, aug=True),
    "lead II only": dict(leads=[1], aug=True),
    "12 lead, no augmentation": dict(leads=None, aug=False),
}

runs, logit_bank = {}, {}
for cname, cfg in CONFIGS.items():
    print(f"\n=== {cname} ===")
    x = (data["x"] if cfg["leads"] is None
         else np.ascontiguousarray(data["x"][:, cfg["leads"], :]))
    sub = dict(data, x=x)
    per_seed, logits = [], []
    for s in range(A.seeds):
        model = ECGCNN(n_leads=x.shape[1])
        model, hist = dl.train(model, sub, device, epochs=A.epochs, seed=s,
                               aug=cfg["aug"], label=f"[{cname} s{s}]")
        lv = dl.predict_logits(model, sub["x"][masks["val"]], device)
        lt = dl.predict_logits(model, sub["x"][masks["test"]], device)
        logits.append((lv, lt))
        per_seed.append(dict(
            seed=s, best_val_auroc=hist["best_val_auroc"],
            best_epoch=hist["best_epoch"], seconds=hist["seconds"],
            n_params=hist["n_params"],
            test_auroc=float(roc_auc_score(y_test, dl.sigmoid(lt))),
            history=hist["history"]))
        print(f"  seed {s}: val {hist['best_val_auroc']:.4f}  "
              f"test {per_seed[-1]['test_auroc']:.4f}  "
              f"({hist['seconds']:.0f}s, {hist['n_params'] / 1e6:.2f}M params)")
        del model
    # ensemble: mean of logits across seeds, the usual and the fairest
    lv = np.mean([a for a, _ in logits], axis=0)
    lt = np.mean([b for _, b in logits], axis=0)
    logit_bank[cname] = (lv, lt)
    runs[cname] = dict(n_leads=int(x.shape[1]), aug=bool(cfg["aug"]),
                       seeds=per_seed,
                       seed_test_mean=float(np.mean([r["test_auroc"]
                                                     for r in per_seed])),
                       seed_test_sd=float(np.std([r["test_auroc"]
                                                  for r in per_seed])),
                       ensemble_test_auroc=float(
                           roc_auc_score(y_test, dl.sigmoid(lt))))
    print(f"  seeds: test AUROC {runs[cname]['seed_test_mean']:.4f} "
          f"+- {runs[cname]['seed_test_sd']:.4f}   "
          f"ensemble {runs[cname]['ensemble_test_auroc']:.4f}")

# ------------------------------------------------------- three axis evaluation
print("\n=== three axes on the test fold, fold 10 ===")
preds = {"step 2 morphology + Platt": p_ref}
for cname, (lv, lt) in logit_bank.items():
    pv, ptest = dl.sigmoid(lv), dl.sigmoid(lt)
    preds[f"CNN {cname}, raw"] = ptest
    pl = dl.fit_platt(pv, y_val)
    preds[f"CNN {cname} + Platt"] = pl(ptest)
    runs[cname]["platt"] = dict(a=pl.a, b=pl.b)

reports = {}
for k, p in preds.items():
    reports[k] = report(y_test, p, name=k, thresholds=(0.10, 0.20, 0.30))
    print_report(reports[k])

# ------------------------------------------------------------ paired bootstrap
print("\n=== paired patient bootstrap, CNN 12 lead + Platt minus step 2 ===")
p_cnn = preds["CNN 12 lead + Platt"]


def abs_intercept(yy, pp):
    return -abs(calibration(yy, pp)[0])      # higher is better, like AUROC


def nb_at(yy, pp):
    m, _, _ = net_benefit(yy, pp, [PT])
    return float(m[0])


deltas = {}
for mname, mfun in [("AUROC", roc_auc_score),
                    ("negative absolute calibration intercept", abs_intercept),
                    (f"net benefit at pt = {PT}", nb_at)]:
    d = dl.paired_delta(y_test, p_ref, p_cnn, boot, mfun)
    deltas[mname] = d
    print(f"  {mname:<42} {d['point']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"
          f"{'  crosses zero' if d['crosses_zero'] else ''}")

print("\n  and the two ablations against the 12 lead CNN")
for cname in ("lead II only", "12 lead, no augmentation"):
    d = dl.paired_delta(y_test, p_cnn, preds[f"CNN {cname} + Platt"], boot,
                        roc_auc_score)
    deltas[f"AUROC, {cname} minus 12 lead"] = d
    print(f"  {cname:<42} {d['point']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"
          f"{'  crosses zero' if d['crosses_zero'] else ''}")

# ---------------------------------------------------------- device subgroups
print("\n=== by recording device, carried forward from step 1 ===")
dev_test = frame["device"].to_numpy()[masks["test"]]
by_device = {}
for d in pd.unique(dev_test):
    m = dev_test == d
    if m.sum() < 100 or len(np.unique(y_test[m])) < 2:
        continue
    by_device[str(d)] = dict(
        n=int(m.sum()), prevalence=float(y_test[m].mean()),
        ref_auroc=float(roc_auc_score(y_test[m], p_ref[m])),
        cnn_auroc=float(roc_auc_score(y_test[m], p_cnn[m])),
        cnn_intercept=float(calibration(y_test[m], p_cnn[m])[0]))
print(f"  {'device':<14} {'n':>6} {'prev%':>7} {'step 2':>8} {'CNN':>8} "
      f"{'CNN intercept':>14}")
for d, r in sorted(by_device.items(), key=lambda kv: -kv[1]["n"]):
    print(f"  {d:<14} {r['n']:>6} {100 * r['prevalence']:>7.2f} "
          f"{r['ref_auroc']:>8.4f} {r['cnn_auroc']:>8.4f} "
          f"{r['cnn_intercept']:>+14.3f}")

# -------------------------------------------------------------------- results
out = dict(
    config=dict(epochs=A.epochs, seeds=A.seeds, bootstrap=A.boot,
                threshold=PT, smoke=A.smoke),
    reference=dict(n_features=int(X_ref.shape[1]), l2=hyper,
                   test_auroc_raw=float(roc_auc_score(y_test, p_ref_test)),
                   platt=dict(a=platt_ref.a, b=platt_ref.b)),
    runs=runs, deltas=deltas, by_device=by_device,
    reports={k: {kk: vv for kk, vv in v.items() if kk != "operating_points"}
             for k, v in reports.items()},
)
with open(OUT / "cnn_results.json", "w") as fh:
    json.dump(out, fh, indent=1, default=float)
np.savez_compressed(OUT / "cnn_test_predictions.npz",
                    y_test=y_test, p_ref=p_ref,
                    **{f"p_{k.replace(' ', '_')}": v for k, v in preds.items()})
print(f"wrote {OUT / 'cnn_results.json'}")
print(f"wrote {OUT / 'cnn_test_predictions.npz'}")

make_figures(preds, reports, runs, deltas, y_test)
