# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Verify every PTB-XL header, then cache the 100 Hz signals as one array.

The WFDB headers are read and checked for uniformity before any signal is
trusted: channel count, sampling rate, record length, lead order, ADC gain,
baseline and units. Anything that deviates is reported rather than silently
coerced. Signals stay as raw int16 ADC counts in the cache; the gain is applied
at load time.
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

meta = pd.read_csv(RAW / "ptbxl_database.csv", index_col="ecg_id")
print(f"records in metadata: {len(meta)}")

EXPECT_LEADS = ["I", "II", "III", "AVR", "AVL", "AVF",
                "V1", "V2", "V3", "V4", "V5", "V6"]

sig_dir = RAW / "ptbxl"
shapes, rates, gains, baselines, units, leadsets = Counter(), Counter(), Counter(), Counter(), Counter(), Counter()
problems = []

paths = []
for ecg_id, rel in meta["filename_lr"].items():
    hea = sig_dir / f"{rel}.hea"
    dat = sig_dir / f"{rel}.dat"
    if not hea.exists() or not dat.exists():
        problems.append((ecg_id, "missing file"))
        continue
    paths.append((ecg_id, hea, dat))

print(f"records with both .hea and .dat present: {len(paths)}")
if problems:
    print(f"missing: {len(problems)}, first few: {problems[:5]}")

for ecg_id, hea, _ in paths:
    lines = hea.read_text().strip().splitlines()
    head = lines[0].split()
    n_sig, fs, n_samp = int(head[1]), int(head[2]), int(head[3])
    shapes[(n_sig, n_samp)] += 1
    rates[fs] += 1
    leads, fmt_ok = [], True
    for ln in lines[1:1 + n_sig]:
        f = ln.split()
        if f[1] != "16":
            fmt_ok = False
        gain_units = f[2]
        gain, _, unit = gain_units.partition("/")
        gains[gain] += 1
        units[unit] += 1
        baselines[f[4]] += 1
        leads.append(f[-1])
    leadsets[tuple(leads)] += 1
    if not fmt_ok:
        problems.append((ecg_id, "non 16-bit format"))

print("\nheader uniformity")
print(f"  (n_signals, n_samples): {dict(shapes)}")
print(f"  sampling rates: {dict(rates)}")
print(f"  adc gain strings: {dict(gains)}")
print(f"  units: {dict(units)}")
print(f"  baselines: {dict(baselines)}")
print(f"  distinct lead orders: {len(leadsets)}")
for ls, c in leadsets.items():
    print(f"    {c} records: {list(ls)}")
    print(f"    matches expected order: {list(ls) == EXPECT_LEADS}")

if len(shapes) != 1 or len(rates) != 1 or len(leadsets) != 1:
    print("\nheaders are NOT uniform. Stopping before caching.")
    sys.exit(1)

(n_sig, n_samp) = next(iter(shapes))
gain = float(next(iter(gains)).split("(")[0])
print(f"\nuniform: {n_sig} leads, {n_samp} samples, {next(iter(rates))} Hz, "
      f"gain {gain} ADU/mV")

ids = np.array([e for e, _, _ in paths], dtype=np.int64)
sig = np.zeros((len(paths), n_samp, n_sig), dtype=np.int16)

for i, (ecg_id, _, dat) in enumerate(paths):
    raw = np.fromfile(dat, dtype="<i2")
    if raw.size != n_samp * n_sig:
        problems.append((ecg_id, f"bad length {raw.size}"))
        continue
    sig[i] = raw.reshape(n_samp, n_sig)
    if (i + 1) % 5000 == 0:
        print(f"  read {i + 1} / {len(paths)}")

print(f"\nsignal array: {sig.shape} {sig.dtype}, "
      f"{sig.nbytes / 1e6:.0f} MB")
print(f"problems: {len(problems)}")
if problems:
    print(problems[:10])

flat = sig.astype(np.float32) / gain
print("\namplitude sanity, in mV")
print(f"  global min {flat.min():.3f}, max {flat.max():.3f}")
print(f"  per record absolute max: median {np.median(np.abs(flat).max(axis=(1, 2))):.3f}, "
      f"p99 {np.percentile(np.abs(flat).max(axis=(1, 2)), 99):.3f}")
allzero = int((np.abs(sig).max(axis=(1, 2)) == 0).sum())
print(f"  records that are entirely zero: {allzero}")
flatlead = int((np.abs(sig).max(axis=1) == 0).sum())
print(f"  individual flat leads across the cohort: {flatlead}")
nan = int(np.isnan(flat).sum())
print(f"  NaN samples: {nan}")

np.save(OUT / "signals_int16.npy", sig)
np.save(OUT / "ecg_ids.npy", ids)
with open(OUT / "cache_info.txt", "w", encoding="utf-8") as fh:
    fh.write(f"n_records={len(paths)}\nn_samples={n_samp}\nn_leads={n_sig}\n"
             f"fs={next(iter(rates))}\nadc_gain={gain}\n"
             f"lead_order={','.join(EXPECT_LEADS)}\n"
             f"dtype=int16 raw ADC counts, divide by adc_gain for mV\n")
print(f"\nwrote cache to {OUT}")
