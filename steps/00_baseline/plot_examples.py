# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Plot one normal and one infarction record, all twelve leads, to show what a
single row of this dataset physically is."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from dataset import LEADS, load_cohort  # noqa: E402

RAW, CACHE, FIG = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
signals, frame = load_cohort(RAW, CACHE, verbose=False)

norm = frame.index[(frame["y"] == 0)
                   & frame["superclasses"].apply(lambda s: s == ["NORM"])
                   & frame["validated_by_human"]][0]
mi = frame.index[(frame["y"] == 1)
                 & frame["superclasses"].apply(lambda s: s == ["MI"])
                 & frame["validated_by_human"]][0]
pos = {e: i for i, e in enumerate(frame.index)}

t = np.arange(1000) / 100.0
fig, axes = plt.subplots(12, 2, figsize=(13, 13), sharex=True)
for col, (ecg_id, title) in enumerate([
        (norm, f"ecg_id {norm}: NORM, no infarction"),
        (mi, f"ecg_id {mi}: MI, infarction present")]):
    x = signals[pos[ecg_id]]
    row = frame.loc[ecg_id]
    for j, lead in enumerate(LEADS):
        ax = axes[j, col]
        ax.plot(t, x[:, j], lw=0.8, color="#b3324a" if col else "#1f6fb4")
        ax.set_ylabel(lead, rotation=0, labelpad=18, fontsize=9, va="center")
        ax.set_ylim(-2.0, 2.0)
        ax.grid(alpha=0.25)
        if j == 0:
            age = row["age"]
            age_s = "over 89" if np.isnan(age) else f"{age:.0f}"
            ax.set_title(f"{title}\nage {age_s}, "
                         f"sex {'female' if row['sex'] == 1 else 'male'}, "
                         f"device {row['device']}", fontsize=10)
        if j == 11:
            ax.set_xlabel("seconds")

fig.suptitle("One row of PTB-XL is this: 10 seconds, 12 leads, 100 Hz, "
             "amplitude in mV", fontsize=12, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.985])
fig.savefig(FIG / "example_records.png", dpi=110)
print(f"wrote {FIG / 'example_records.png'}")
print(f"NORM record shape {signals[pos[norm]].shape}, "
      f"MI record shape {signals[pos[mi]].shape}")
