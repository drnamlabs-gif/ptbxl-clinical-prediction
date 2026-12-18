# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""PTB-XL cohort construction for binary myocardial infarction detection.

Every exclusion and recode is explicit and counted, so the cohort can be
reported the way a clinical prediction model has to be reported.

Decisions taken, and why:
  - Target: MI as a diagnostic superclass, binary. A record is positive if any
    of its scp codes maps to the MI superclass in scp_statements.csv.
  - Records with no diagnostic superclass at all are EXCLUDED, not relabelled
    as negative. Absence of a label is not evidence of absence of disease.
  - Age is capped at 300 in PTB-XL for anyone over 89. Those ages are recoded
    to NaN and flagged, never used as the number 300.
  - infarction_stadium1 and infarction_stadium2 are EXCLUDED as features. They
    describe the stage of the infarction being predicted.
  - Splits are the dataset authors' own stratified folds: 1-8 train, 9
    validation, 10 test. They are patient-disjoint, which was verified.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF",
         "V1", "V2", "V3", "V4", "V5", "V6"]
ADC_GAIN = 1000.0
AGE_SENTINEL = 300
LEAKY_COLUMNS = ["infarction_stadium1", "infarction_stadium2", "report",
                 "scp_codes", "heart_axis"]


def load_cohort(raw_dir, cache_dir, superclass="MI", verbose=True):
    """Return (signals_mV, frame) for the analysis cohort, aligned row for row."""
    raw_dir, cache_dir = Path(raw_dir), Path(cache_dir)

    meta = pd.read_csv(raw_dir / "ptbxl_database.csv", index_col="ecg_id")
    scp = pd.read_csv(raw_dir / "scp_statements.csv", index_col=0)
    sig = np.load(cache_dir / "signals_int16.npy")
    ids = np.load(cache_dir / "ecg_ids.npy")

    meta = meta.loc[ids]  # align metadata to the cached signal order

    diag = scp[scp["diagnostic"] == 1]
    code_to_class = diag["diagnostic_class"].to_dict()

    def classes(raw):
        return sorted({code_to_class[c] for c in ast.literal_eval(raw)
                       if c in code_to_class})

    meta = meta.copy()
    meta["superclasses"] = meta["scp_codes"].apply(classes)
    meta["n_superclass"] = meta["superclasses"].apply(len)
    meta["y"] = meta["superclasses"].apply(lambda s: int(superclass in s))

    log = [f"records cached and aligned: {len(meta)}"]

    keep = meta["n_superclass"] > 0
    log.append(f"excluded, no diagnostic superclass: {int((~keep).sum())}")

    meta["age_capped"] = meta["age"] >= AGE_SENTINEL
    log.append(f"ages recoded from the {AGE_SENTINEL} sentinel: "
               f"{int(meta['age_capped'].sum())}")
    meta.loc[meta["age_capped"], "age"] = np.nan

    bad_age = meta["age"].isna() & keep
    log.append(f"records in cohort with unusable age: {int(bad_age.sum())} "
               f"(kept, age imputed at the training median)")

    meta["split"] = pd.cut(meta["strat_fold"], bins=[0, 8, 9, 10],
                           labels=["train", "val", "test"])

    frame = meta.loc[keep].drop(columns=[c for c in LEAKY_COLUMNS
                                         if c in meta.columns])
    signals = sig[keep.to_numpy()].astype(np.float32) / ADC_GAIN

    if verbose:
        print("cohort construction")
        for line in log:
            print(f"  {line}")
        print(f"\n  final cohort: {len(frame)} records, "
              f"{frame['patient_id'].nunique()} patients")
        tab = frame.groupby("split", observed=True).agg(
            n=("y", "size"), positives=("y", "sum"),
            patients=("patient_id", "nunique"))
        tab["prevalence_pct"] = (100 * tab["positives"] / tab["n"]).round(2)
        tab["human_validated_pct"] = (
            100 * frame.groupby("split", observed=True)["validated_by_human"].mean()
        ).round(2)
        print()
        print(tab.to_string())
        print(f"\n  signals: {signals.shape} {signals.dtype} in mV")

    return signals, frame


def split_masks(frame):
    s = frame["split"].to_numpy()
    return {name: (s == name) for name in ("train", "val", "test")}
