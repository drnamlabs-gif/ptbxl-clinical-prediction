# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Step 4. Transformers, and what a token should be.

Step 3 left a convolutional net at AUROC 0.9359 whose advantage over 103
measured numbers did not reach the decision threshold. This step asks a
narrower question than "is a transformer better": it asks whether the choice of
token changes anything, holding the parameter budget and the training recipe
fixed.

  PatchFormer    token = a fixed 250 ms slice
  HybridFormer   token = a convolutional feature vector
  BeatFormer     token = one heartbeat, located by the step 2 R-peak detector

All three are trained with the identical recipe from step 3 and selected on
fold 9 validation AUROC, at five seeds each, then averaged in logit space.

One post hoc test is run on the trained BeatFormer and it is the sharpest thing
in this step: the beats of each test record are SHUFFLED and the model is asked
again. If the score does not fall, attention is not using the relationship
between beats at all, and the architecture is an expensive pooling layer.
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
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "03_cnn1d"))
import dl_common as dl  # noqa: E402
from eval_metrics import (calibration, calibration_curve_quantile,  # noqa: E402
                          net_benefit, print_report, report)
import beats as bt  # noqa: E402
from former import MODELS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("raw")
ap.add_argument("cache")
ap.add_argument("out")
ap.add_argument("fig")
ap.add_argument("--cnn", default=str(HERE.parents[0] / "03_cnn1d" / "results"))
ap.add_argument("--morph",
                default=str(HERE.parents[0] / "02_morphology"))
ap.add_argument("--epochs", type=int, default=80)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--figures-only", action="store_true")
A = ap.parse_args()
if A.smoke:
    A.epochs, A.seeds, A.boot = 4, 1, 100
OUT, FIG = Path(A.out), Path(A.fig)
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

PT = 0.20
NB_GRID = np.linspace(0.05, 0.50, 91)
COL = {"step 2 morphology + Platt": "#1f6fb4",
       "step 3 CNN + Platt": "#b3324a",
       "PatchFormer + Platt": "#e08a1e",
       "HybridFormer + Platt": "#2e8b57",
       "BeatFormer + Platt": "#7b4fa6",
       "CNN + HybridFormer + Platt": "#111111"}


# ------------------------------------------------------------------- figures
def make_figures(preds, reports, runs, deltas, y_test, shuffle_test, best_key):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    ax = axes[0]
    for k, c in COL.items():
        if k not in preds:
            continue
        fpr, tpr, _ = roc_curve(y_test, preds[k])
        ax.plot(fpr, tpr, color=c, lw=1.6,
                label=f"{k.replace(' + Platt', '')}  {reports[k]['auroc']:.4f}")
    ax.plot([0, 1], [0, 1], color="black", lw=0.8, ls=":")
    ax.set_xlim(0, 0.45)
    ax.set_ylim(0.55, 1.0)
    ax.set_xlabel("1 - specificity")
    ax.set_ylabel("sensitivity")
    ax.set_title("Discrimination, zoomed to where the curves differ",
                 fontsize=11)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)

    ax = axes[1]
    labels, points, los, his = [], [], [], []
    for k, d in deltas.items():
        if not k.startswith("AUROC vs CNN:"):
            continue
        labels.append(k.split(":", 1)[1].strip())
        points.append(d["point"])
        los.append(d["point"] - d["lo"])
        his.append(d["hi"] - d["point"])
    ypos = np.arange(len(labels))
    colors = ["#999999" if d["crosses_zero"] else "#b3324a"
              for k, d in deltas.items() if k.startswith("AUROC vs CNN:")]
    ax.errorbar(points, ypos, xerr=[los, his], fmt="o", color="black",
                ecolor="#555555", capsize=4, ms=0, lw=1.2)
    ax.scatter(points, ypos, c=colors, s=55, zorder=3)
    ax.axvline(0, color="black", lw=1.0)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("AUROC difference from the step 3 CNN")
    ax.set_title("Paired patient bootstrap, grey means it includes zero",
                 fontsize=11)
    ax.grid(alpha=0.25, axis="x")

    ax = axes[2]
    for k in ("step 2 morphology + Platt", "step 3 CNN + Platt",
              "HybridFormer + Platt", "BeatFormer + Platt"):
        if k not in preds:
            continue
        nb, nb_all, nb_none = net_benefit(y_test, preds[k], NB_GRID)
        ax.plot(NB_GRID, nb, color=COL[k], lw=1.7,
                label=k.replace(" + Platt", ""))
    _, nb_all, nb_none = net_benefit(y_test, preds["step 3 CNN + Platt"],
                                     NB_GRID)
    ax.plot(NB_GRID, nb_all, color="black", lw=1.0, ls="--", label="treat all")
    ax.plot(NB_GRID, nb_none, color="black", lw=1.0, ls=":", label="treat none")
    ax.axvline(PT, color="gray", lw=0.8)
    ax.set_ylim(-0.02, 0.30)
    ax.set_xlabel("threshold probability")
    ax.set_ylabel("net benefit")
    ax.set_title("Decision curve", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    best = best_key
    d = deltas[f"AUROC vs CNN: {best.replace(' + Platt', '')}"]
    fig.suptitle(
        f"What a token should be. Best transformer on fold 9 is "
        f"{best.replace(' + Platt', '')}, scoring {reports[best]['auroc']:.4f} "
        f"on fold 10 against the CNN's "
        f"{reports['step 3 CNN + Platt']['auroc']:.4f}: "
        f"{d['point']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"
        + ("  (includes zero)" if d["crosses_zero"] else ""),
        fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG / "former_three_axes.png", dpi=140)
    print(f"\nwrote {FIG / 'former_three_axes.png'}")

    # ------------------------------------------------ beat shuffle and curves
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    ax = axes[0]
    for name, c in [("PatchFormer", COL["PatchFormer + Platt"]),
                    ("HybridFormer", COL["HybridFormer + Platt"]),
                    ("BeatFormer", COL["BeatFormer + Platt"])]:
        for i, r in enumerate(runs[name]["seeds"]):
            h = r["history"]
            ax.plot([e["epoch"] for e in h], [e["val_auroc"] for e in h],
                    color=c, lw=1.2, alpha=0.8, label=name if i == 0 else None)
    ax.axhline(reports["step 3 CNN + Platt"]["auroc"], color="black", lw=1.0,
               ls="--", label="step 3 CNN, test")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation AUROC, fold 9")
    ax.set_title("Training, every seed shown", fontsize=11)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)

    ax = axes[1]
    names = ["in order", "beats shuffled"]
    vals = [shuffle_test["ordered_auroc"], shuffle_test["shuffled_auroc"]]
    ax.bar(names, vals, color=[COL["BeatFormer + Platt"], "#b9a7cf"],
           width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=10)
    lo = min(vals) - 0.02
    ax.set_ylim(lo, max(vals) + 0.015)
    ax.set_ylabel("test AUROC")
    drop = shuffle_test["delta"]
    verdict = ("no cost, so beat order is not used"
               if drop["crosses_zero"] or drop["point"] > 0
               else "a real cost, so beat order is used")
    ax.set_title(f"Shuffling the beats at test time: {verdict}\n"
                 f"{drop['point']:+.4f} "
                 f"[{drop['lo']:+.4f}, {drop['hi']:+.4f}]", fontsize=11)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "former_tokens.png", dpi=140)
    print(f"wrote {FIG / 'former_tokens.png'}")


if A.figures_only:
    saved = json.load(open(OUT / "former_results.json"))
    z = np.load(OUT / "former_test_predictions.npz")
    y_test = z["y_test"]
    preds = {k[2:].replace("_", " "): z[k] for k in z.files
             if k.startswith("p_")}
    for k in saved["reports"]:
        if k.startswith("CNN + "):
            COL.setdefault(k, "#111111")
    make_figures(preds, saved["reports"], saved["runs"], saved["deltas"],
                 y_test, saved["beat_shuffle"], saved["best_key"])
    raise SystemExit(0)

device = dl.pick_device()

# ------------------------------------------------------------------- the data
print("\n=== data ===")
data = dl.load_tensors(A.raw, A.cache, verbose=True)
y, masks, frame = data["y"], data["masks"], data["frame"]
y_val, y_test = y[masks["val"]], y[masks["test"]]
pid_test = data["pid"][masks["test"]]
boot = dl.patient_bootstrap(pid_test, n_boot=A.boot, seed=0)

print("\n=== beat tokens ===")
beat_x, beat_counts = bt.load_or_build(
    data["x"], Path(A.cache) / "beat_tokens.npz", Path(A.morph))
print(f"  beats per record: median {np.median(beat_counts):.0f}, "
      f"p5 {np.percentile(beat_counts, 5):.0f}, "
      f"p95 {np.percentile(beat_counts, 95):.0f}, "
      f"saturating the budget of {bt.MAX_BEATS}: "
      f"{100 * (beat_counts >= bt.MAX_BEATS).mean():.1f}%")
print(f"  records with no usable beat: {int((beat_counts == 0).sum())}")

# --------------------------------------------- references from steps 2 and 3
zc = np.load(Path(A.cnn) / "cnn_test_predictions.npz")
p_morph = zc["p_step_2_morphology_+_Platt"]
p_cnn = zc["p_CNN_12_lead_+_Platt"]
assert np.array_equal(zc["y_test"], y_test), "test fold changed since step 3"
print(f"\nreferences carried in: step 2 {roc_auc_score(y_test, p_morph):.4f}, "
      f"step 3 CNN {roc_auc_score(y_test, p_cnn):.4f}")

# ----------------------------------------------------------------- the models
CONFIGS = {
    "PatchFormer": dict(x=data["x"], aug_kwargs=None),
    "HybridFormer": dict(x=data["x"], aug_kwargs=None),
    # a circular time shift would move samples across beat boundaries in the
    # concatenated beat layout, so that one augmentation is switched off here
    "BeatFormer": dict(x=beat_x, aug_kwargs=dict(max_shift=0)),
}

runs, logit_bank, keep_models = {}, {}, {}
for name, cfg in CONFIGS.items():
    print(f"\n=== {name} ===")
    sub = dict(data, x=cfg["x"])
    per_seed, logits, models = [], [], []
    for s in range(A.seeds):
        model = MODELS[name]()
        if s == 0:
            print(f"  {dl.count_params(model) / 1e6:.2f}M parameters "
                  f"(step 3 CNN was 1.66M)")
        model, hist = dl.train(model, sub, device, epochs=A.epochs, seed=s,
                               aug=True, aug_kwargs=cfg["aug_kwargs"],
                               label=f"[{name} s{s}]")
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
              f"({hist['seconds']:.0f}s)")
        models.append(model)
    lv = np.mean([a for a, _ in logits], axis=0)
    lt = np.mean([b for _, b in logits], axis=0)
    logit_bank[name] = (lv, lt)
    keep_models[name] = models
    runs[name] = dict(seeds=per_seed,
                      n_params=per_seed[0]["n_params"],
                      seed_test_mean=float(np.mean([r["test_auroc"]
                                                    for r in per_seed])),
                      seed_test_sd=float(np.std([r["test_auroc"]
                                                 for r in per_seed])),
                      # selection between architectures uses THIS number, the
                      # validation fold, never the test fold
                      ensemble_val_auroc=float(
                          roc_auc_score(y_val, dl.sigmoid(lv))),
                      ensemble_test_auroc=float(
                          roc_auc_score(y_test, dl.sigmoid(lt))))
    print(f"  seeds: test AUROC {runs[name]['seed_test_mean']:.4f} "
          f"+- {runs[name]['seed_test_sd']:.4f}   "
          f"ensemble {runs[name]['ensemble_test_auroc']:.4f}")

# ------------------------------------------------- does attention use order?
print("\n=== BeatFormer with the beats shuffled at test time ===")
rng = np.random.default_rng(0)
L, K = bt.BEAT_LEN, bt.MAX_BEATS
bx_test = beat_x[masks["test"]].reshape(-1, 12, K, L).copy()
counts_test = beat_counts[masks["test"]]
for i in range(len(bx_test)):
    k = int(counts_test[i])
    if k > 1:
        src = bx_test[i, :, :k].copy()          # (12, k, beat_len)
        bx_test[i, :, :k] = src[:, rng.permutation(k)]
bx_test = np.ascontiguousarray(bx_test.reshape(-1, 12, K * L))
lt_shuf = np.mean([dl.predict_logits(m, bx_test, device)
                   for m in keep_models["BeatFormer"]], axis=0)
p_bf = dl.sigmoid(logit_bank["BeatFormer"][1])
p_bf_shuf = dl.sigmoid(lt_shuf)
shuffle_test = dict(
    ordered_auroc=float(roc_auc_score(y_test, p_bf)),
    shuffled_auroc=float(roc_auc_score(y_test, p_bf_shuf)),
    delta=dl.paired_delta(y_test, p_bf, p_bf_shuf, boot, roc_auc_score))
print(f"  in order  {shuffle_test['ordered_auroc']:.4f}")
print(f"  shuffled  {shuffle_test['shuffled_auroc']:.4f}")
d = shuffle_test["delta"]
print(f"  shuffled minus ordered: {d['point']:+.4f} "
      f"[{d['lo']:+.4f}, {d['hi']:+.4f}]"
      f"{'  crosses zero' if d['crosses_zero'] else ''}")
del keep_models

# ------------------------------------------------------- three axis evaluation
print("\n=== three axes on the test fold, fold 10 ===")
preds = {"step 2 morphology + Platt": p_morph, "step 3 CNN + Platt": p_cnn}
for name, (lv, lt) in logit_bank.items():
    pv, ptest = dl.sigmoid(lv), dl.sigmoid(lt)
    preds[f"{name}, raw"] = ptest
    pl = dl.fit_platt(pv, y_val)
    preds[f"{name} + Platt"] = pl(ptest)
    runs[name]["platt"] = dict(a=pl.a, b=pl.b)

# Which transformer is "best" is decided on fold 9, never on fold 10.
best_former = max(logit_bank, key=lambda k: runs[k]["ensemble_val_auroc"])
best_key = f"{best_former} + Platt"
print(f"\nbest transformer by VALIDATION AUROC: {best_former} "
      f"({runs[best_former]['ensemble_val_auroc']:.4f} on fold 9)")

# conv and attention together, in case they are complementary rather than rival.
# Both inputs are already Platt corrected, so averaging their logits needs no
# further correction and no second fit on fold 9.
MIX = f"CNN + {best_former} + Platt"
COL[MIX] = "#111111"


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


preds[MIX] = dl.sigmoid(0.5 * (_logit(preds[best_key]) + _logit(p_cnn)))

reports = {}
for k, p in preds.items():
    reports[k] = report(y_test, p, name=k, thresholds=(0.10, 0.20, 0.30))
    print_report(reports[k])

# ------------------------------------------------------------ paired bootstrap
print("\n=== paired patient bootstrap against the step 3 CNN ===")


def abs_intercept(yy, pp):
    return -abs(calibration(yy, pp)[0])


def nb_at(yy, pp):
    m, _, _ = net_benefit(yy, pp, [PT])
    return float(m[0])


deltas = {}
for key in [f"{n} + Platt" for n in CONFIGS] + [MIX]:
    d = dl.paired_delta(y_test, p_cnn, preds[key], boot, roc_auc_score)
    deltas[f"AUROC vs CNN: {key.replace(' + Platt', '')}"] = d
    print(f"  {key.replace(' + Platt', ''):<26} AUROC {d['point']:+.4f} "
          f"[{d['lo']:+.4f}, {d['hi']:+.4f}]"
          f"{'  crosses zero' if d['crosses_zero'] else ''}")

print(f"\n  {best_key} against the CNN on the other two axes")
for mname, mfun in [("negative absolute calibration intercept", abs_intercept),
                    (f"net benefit at pt = {PT}", nb_at)]:
    d = dl.paired_delta(y_test, p_cnn, preds[best_key], boot, mfun)
    deltas[f"{mname}: {best_key}"] = d
    print(f"  {mname:<42} {d['point']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"
          f"{'  crosses zero' if d['crosses_zero'] else ''}")

print(f"\n  and {best_key} against step 2 measured morphology")
d = dl.paired_delta(y_test, p_morph, preds[best_key], boot, roc_auc_score)
deltas[f"AUROC vs step 2: {best_key}"] = d
print(f"  AUROC {d['point']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"
      f"{'  crosses zero' if d['crosses_zero'] else ''}")

# ---------------------------------------------------------- device subgroups
print("\n=== by recording device ===")
dev_test = frame["device"].to_numpy()[masks["test"]]
by_device = {}
for dv in pd.unique(dev_test):
    m = dev_test == dv
    if m.sum() < 100 or len(np.unique(y_test[m])) < 2:
        continue
    by_device[str(dv)] = dict(
        n=int(m.sum()), prevalence=float(y_test[m].mean()),
        cnn_auroc=float(roc_auc_score(y_test[m], p_cnn[m])),
        best_auroc=float(roc_auc_score(y_test[m], preds[best_key][m])),
        best_intercept=float(calibration(y_test[m], preds[best_key][m])[0]))
print(f"  {'device':<14} {'n':>6} {'CNN':>8} {'best former':>12} "
      f"{'intercept':>11}")
for dv, r in sorted(by_device.items(), key=lambda kv: -kv[1]["n"]):
    print(f"  {dv:<14} {r['n']:>6} {r['cnn_auroc']:>8.4f} "
          f"{r['best_auroc']:>12.4f} {r['best_intercept']:>+11.3f}")

# -------------------------------------------------------------------- results
out = dict(
    config=dict(epochs=A.epochs, seeds=A.seeds, bootstrap=A.boot,
                threshold=PT, smoke=A.smoke, max_beats=bt.MAX_BEATS,
                beat_len=bt.BEAT_LEN),
    runs=runs, deltas=deltas, by_device=by_device,
    beat_shuffle=shuffle_test, best_key=best_key,
    beats=dict(median=float(np.median(beat_counts)),
               saturating_pct=float(100 * (beat_counts >= bt.MAX_BEATS).mean()),
               none=int((beat_counts == 0).sum())),
    reports={k: {kk: vv for kk, vv in v.items() if kk != "operating_points"}
             for k, v in reports.items()},
)
with open(OUT / "former_results.json", "w") as fh:
    json.dump(out, fh, indent=1, default=float)
np.savez_compressed(OUT / "former_test_predictions.npz", y_test=y_test,
                    p_beatformer_shuffled=p_bf_shuf,
                    **{f"p_{k.replace(' ', '_')}": v for k, v in preds.items()})
print(f"\nwrote {OUT / 'former_results.json'}")

make_figures(preds, reports, runs, deltas, y_test, shuffle_test, best_key)
