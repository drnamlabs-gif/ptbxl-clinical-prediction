# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Shared deep learning machinery for steps 3 and 4.

The point of putting this in one file is comparability. A convolutional net and
a transformer are only comparable if they see the same inputs, are trained with
the same optimiser and schedule, are selected on the same validation signal, and
are scored on the same three axes. Everything that could otherwise differ by
accident lives here, and the step scripts differ only in the model they pass in.

Three decisions worth stating, because they are not the defaults people reach
for and each one is a hypothesis that could be wrong.

1. NO PER-RECORD NORMALISATION. The usual reflex is to z-score each record. For
   this target that would destroy the signal: a pathological Q wave is defined
   by its amplitude relative to R in millivolts, and ST elevation is defined in
   millivolts. Per-record scaling makes those quantities unrecoverable. Instead
   a single per-lead scale is computed once on the training folds and applied
   everywhere, so the network sees millivolts in fixed units.

2. PLAIN BCE, NO CLASS WEIGHTING. Step 2b showed that encoding the cost ratio in
   the loss destroyed calibration and bought no net benefit. Repeating it here
   would repeat a known mistake.

3. SELECTION ON VALIDATION AUROC, CALIBRATION FIXED AFTERWARDS. Also from step
   2b: Platt scaling fitted on fold 9 costs nothing in discrimination and
   recovers most of the calibration error. So the training objective is left
   alone and calibration is a post hoc one-parameter correction.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy import signal as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import load_cohort, split_masks  # noqa: E402

FS = 100.0
HP_CUTOFF = 0.5          # as established in step 1
N_LEADS, N_SAMPLES = 12, 1000


# --------------------------------------------------------------------- data
def load_tensors(raw_dir, cache_dir, verbose=True):
    """Signals as (N, 12, 1000) float32 in fixed units, plus labels and splits.

    Returns a dict. The scale is computed on the training folds only, so no
    information from folds 9 or 10 reaches the preprocessing.
    """
    signals, frame = load_cohort(raw_dir, cache_dir, verbose=False)
    masks = split_masks(frame)
    y = frame["y"].to_numpy().astype(np.float32)
    pid = frame["patient_id"].to_numpy()

    sos = sps.butter(3, HP_CUTOFF, btype="highpass", fs=FS, output="sos")
    x = sps.sosfiltfilt(sos, signals, axis=1).astype(np.float32)
    x = np.ascontiguousarray(x.transpose(0, 2, 1))       # (N, 12, 1000)

    # one scale per lead, from the training folds, robust to outliers
    tr = x[masks["train"]]
    scale = np.percentile(np.abs(tr), 99, axis=(0, 2)).astype(np.float32)
    scale = np.maximum(scale, 1e-3)
    x = x / scale[None, :, None]

    if verbose:
        print(f"signals {x.shape} {x.dtype}, high passed at {HP_CUTOFF} Hz")
        print("per-lead scale (mV at the 99th percentile of |x| on train):")
        print("  " + "  ".join(f"{s:.2f}" for s in scale))
        for k, m in masks.items():
            print(f"  {k:<5} n={int(m.sum()):>6}  "
                  f"prevalence {100 * y[m].mean():.2f}%")

    return dict(x=x, y=y, pid=pid, frame=frame, masks=masks, scale=scale)


class Batches:
    """Keeps the whole fold on the GPU and yields shuffled slices.

    The cohort is about 1 GB in float32, which fits, so there is no dataloader
    and no host to device copy per batch. This is what makes a 40 epoch run
    take under a minute and makes several seeds affordable.
    """

    def __init__(self, x, y, device, batch_size=128, shuffle=True, seed=0):
        self.x = torch.as_tensor(x, device=device)
        self.y = torch.as_tensor(y, device=device)
        self.bs = batch_size
        self.shuffle = shuffle
        self.g = torch.Generator(device="cpu").manual_seed(seed)

    def __len__(self):
        return (len(self.y) + self.bs - 1) // self.bs

    def __iter__(self):
        n = len(self.y)
        order = (torch.randperm(n, generator=self.g).to(self.x.device)
                 if self.shuffle else torch.arange(n, device=self.x.device))
        for i in range(0, n, self.bs):
            idx = order[i:i + self.bs]
            yield self.x[idx], self.y[idx]


def augment(xb, gen, max_shift=100, scale_jitter=0.10, lead_drop_p=0.1):
    """Time shift, amplitude jitter, lead dropout. Applied on the GPU.

    A circular time shift is safe here because the window is 10 s of a roughly
    periodic signal and the models pool over time. Amplitude jitter of 10 per
    cent is deliberately small: amplitude carries diagnostic information, so
    jittering it hard would teach the model to ignore the thing it needs.
    Lead dropout is the one that mimics a real failure mode, a disconnected
    electrode.
    """
    b, c, t = xb.shape
    shift = torch.randint(-max_shift, max_shift + 1, (1,), generator=gen).item()
    if shift:
        xb = torch.roll(xb, shifts=int(shift), dims=2)
    amp = 1.0 + scale_jitter * (2 * torch.rand(b, 1, 1, device=xb.device) - 1)
    xb = xb * amp
    if lead_drop_p > 0:
        keep = (torch.rand(b, c, 1, device=xb.device) > lead_drop_p).float()
        xb = xb * keep
    return xb


# ------------------------------------------------------------------- training
@torch.no_grad()
def predict_logits(model, x, device, batch_size=512):
    model.eval()
    out = []
    xt = torch.as_tensor(x, device=device) if not torch.is_tensor(x) else x
    for i in range(0, len(xt), batch_size):
        out.append(model(xt[i:i + batch_size]).float().cpu())
    return torch.cat(out).numpy().ravel()


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def train(model, data, device, *, epochs=40, batch_size=128, lr=2e-3,
          weight_decay=1e-4, seed=0, patience=10, aug=True, aug_kwargs=None,
          verbose=True, label=""):
    """One training run. Selection is best validation AUROC, nothing else.

    Returns (model with the best validation weights restored, history).
    """
    from sklearn.metrics import roc_auc_score

    torch.manual_seed(seed)
    np.random.seed(seed)
    m = data["masks"]
    model = model.to(device)

    tr = Batches(data["x"][m["train"]], data["y"][m["train"]], device,
                 batch_size=batch_size, shuffle=True, seed=seed)
    xva = torch.as_tensor(data["x"][m["val"]], device=device)
    yva = data["y"][m["val"]]

    opt = torch.optim.AdamW(model.parameters(), lr=lr,
                            weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * len(tr), pct_start=0.25)
    lossf = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(seed)

    best = dict(auroc=-1.0, epoch=-1, state=None)
    history, t0 = [], time.time()
    for ep in range(epochs):
        model.train()
        tot, nb = 0.0, 0
        for xb, yb in tr:
            if aug:
                xb = augment(xb, gen, **(aug_kwargs or {}))
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(xb).ravel(), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += float(loss.item())
            nb += 1
        pv = sigmoid(predict_logits(model, xva, device))
        auc = float(roc_auc_score(yva, pv))
        history.append(dict(epoch=ep, train_loss=tot / max(nb, 1),
                            val_auroc=auc))
        if auc > best["auroc"]:
            best = dict(auroc=auc, epoch=ep,
                        state={k: v.detach().clone()
                               for k, v in model.state_dict().items()})
        if verbose and (ep % 5 == 0 or ep == epochs - 1):
            print(f"  {label} epoch {ep:>3}  loss {tot / max(nb, 1):.4f}  "
                  f"val AUROC {auc:.4f}  best {best['auroc']:.4f}  "
                  f"({time.time() - t0:.0f}s)")
        if ep - best["epoch"] >= patience:
            if verbose:
                print(f"  {label} stopped early at epoch {ep}")
            break

    model.load_state_dict(best["state"])
    return model, dict(history=history, best_val_auroc=best["auroc"],
                       best_epoch=best["epoch"],
                       seconds=time.time() - t0,
                       n_params=sum(p.numel() for p in model.parameters()))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ------------------------------------------------------- calibration, honestly
def fit_platt(p_val, y_val):
    """One-parameter-per-term logistic map fitted on fold 9, applied to fold 10.

    This is the step 2b conclusion carried forward: Platt scaling fitted on the
    validation fold, never on the test fold.
    """
    from sklearn.linear_model import LogisticRegression

    lp = np.log(np.clip(p_val, 1e-6, 1 - 1e-6)
                / (1 - np.clip(p_val, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    fit = LogisticRegression(C=1e12, solver="lbfgs", max_iter=1000)
    fit.fit(lp, y_val)
    a = float(fit.coef_[0, 0])
    b = float(fit.intercept_[0])

    def apply(p):
        z = np.log(np.clip(p, 1e-6, 1 - 1e-6)
                   / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        return sigmoid(a * z + b)

    apply.a, apply.b = a, b
    return apply


# ------------------------------------------------------------------ bootstrap
def patient_bootstrap(pid_test, n_boot=1000, seed=0):
    """Resample PATIENTS, not records. Patients contribute up to 10 recordings.

    Resampling records would treat repeat recordings of one patient as
    independent evidence and make every interval too narrow.
    """
    patients = np.unique(pid_test)
    rows_by = {q: np.flatnonzero(pid_test == q) for q in patients}
    rng = np.random.default_rng(seed)
    return [np.concatenate([rows_by[q] for q in
                            rng.choice(patients, len(patients), replace=True)])
            for _ in range(n_boot)]


def paired_delta(y, p_a, p_b, boot, metric):
    """Bootstrap interval for metric(b) - metric(a) on the same resamples."""
    d = []
    for idx in boot:
        yi = y[idx]
        if len(np.unique(yi)) < 2:
            continue
        try:
            d.append(metric(yi, p_b[idx]) - metric(yi, p_a[idx]))
        except ValueError:
            continue
    d = np.asarray(d)
    return dict(point=float(metric(y, p_b) - metric(y, p_a)),
                lo=float(np.percentile(d, 2.5)),
                hi=float(np.percentile(d, 97.5)),
                crosses_zero=bool(np.percentile(d, 2.5) <= 0
                                  <= np.percentile(d, 97.5)))


def pick_device():
    if torch.cuda.is_available():
        d = torch.device("cuda")
        print(f"device: {torch.cuda.get_device_name(0)} "
              f"(sm_{''.join(map(str, torch.cuda.get_device_capability(0)))})")
        return d
    print("device: cpu")
    return torch.device("cpu")
