# PTB-XL: a clinical prediction model, reported honestly

Myocardial infarction detection from 12-lead ECG, built as a sequence of steps
in which each step tests one claim and several of them overturned the
expectation going in. Reported the way the clinical literature asks, on three
axes rather than one. Started 2026-12-11.

Data: **PTB-XL v1.0.3**, 21,799 twelve-lead ECGs from 18,869 patients recorded
at the Physikalisch-Technische Bundesanstalt between 1984 and 2001. Open access
under ODC-BY, no credentialing. Downloaded from PhysioNet,
sha256 `2d98687a9c69c8df03dbd69e0c569b3363981a0f667861c279c747d4aec29812`.

## The three axes

![three axes](steps/03_cnn1d/figures/cnn_three_axes.png)

Every model in this project is reported on all three, because steps 2b, 3 and 4
each found a case where they disagree. The figure above is the whole argument in
one line: a discrimination gain that is real on the left, and invisible on the
right, where the decision is actually made.

- **AUROC**: how well the model ranks.
- **Calibration**: whether the predicted number can be read as a risk.
- **Net benefit** at a threshold (Vickers and Elkin): whether acting at that cut
  is worth it, against treating everyone and treating no one.

## Cohort

| | n | patients | MI | human validated |
| --- | --- | --- | --- | --- |
| train, folds 1-8 | 17,084 | 14,823 | 25.63% | 67.85% |
| val, fold 9 | 2,146 | 1,917 | 25.16% | 100% |
| test, fold 10 | 2,158 | 1,877 | 25.49% | 100% |

411 records carry no diagnostic superclass and are dropped rather than
relabelled negative. 293 ages are the PTB-XL sentinel of 300 for anyone over 89
and are recoded to missing. `infarction_stadium1`, `infarction_stadium2`, the
free text report, `scp_codes` and `heart_axis` are excluded as leakage. The ten
folds were checked pairwise and share **zero** patients. All 21,799 WFDB headers
were verified for uniformity before any signal was trusted.

Confidence intervals everywhere are bootstrap replicates resampled over
**patients**, not records, because some patients contribute up to ten
recordings.

## The ladder

| Step | What it adds | test AUROC |
| --- | --- | --- |
| 0 | age and sex | 0.693 |
| 0 | distributional signal statistics, no morphology | 0.795 |
| 1 | high pass, device, spectral shape | 0.806 |
| 2 | **103 measured morphology features** | **0.9176** |
| 3 | 1D CNN on the raw waveform, 5 seeds | **0.9359** |
| 4 | best transformer at matched budget | 0.9356 |

Learned representations are worth about **+0.018 AUROC** over measured
cardiology. Three architectures at matched parameter count agree on that number.
At pt = 0.20, where someone would act, the gain does not clear the noise.

## What each step found, and what it overturned

**Step 0, labels.** PTB-XL ships `validated_by_human` on only 73.65% of records,
and the two groups differ by 13 percentage points in MI prevalence. Dropping the
machine-labelled third improves AUROC by 0.008 and **wrecks calibration**, the
intercept moving from +0.006 to +0.279: the noisy labels were propping up the
base rate. Correction made during this step: folds 9 and 10 are 100%
human-validated by the authors' design, so published benchmarks are **not**
tested against machine labels, contrary to what I first claimed.

**Step 1, artifact.** Baseline wander is not what sets the feature floor. The
probe originally named "measured artifact" was renamed to "spectral shape",
because low and high frequency power shares partly reflect cardiac morphology
rather than noise. Device is a real but non-fatal confound.

**Step 2, morphology.** Measuring what a cardiologist measures takes AUROC from
0.806 to 0.9176. Locating the fiducials took three attempts, two of them wrong,
and the fix was asymmetric: a **threshold** for QRS onset because the PR segment
is quiet along its whole length, a **trough** for the J point because there is
genuine electrical silence there. Q wave amplitude and duration carry more
weight than every other measurement family, which is the right answer for a
cohort of healed infarctions.

**Step 2b, calibration.** The model under-predicts on both held-out folds, and
the cause traces back to step 0: training folds are 67.85% human-validated at
20.59% prevalence in that subset, while folds 9 and 10 are 100% validated at
25%. **My prediction that fixing calibration would improve net benefit was
wrong.** Recalibration is a monotone map, so it cannot change ranking; it only
slides records across the cut, and here that netted to nothing. Cost-weighted
training was a clean negative: it destroyed calibration in the other direction
and bought no net benefit.

**Step 3, CNN.** A real discrimination gain, +0.0184 [+0.0073, +0.0294], that
**does not reach the decision**: net benefit at 0.20 moves +0.0046
[-0.0044, +0.0136]. The CNN's miscalibration runs opposite to the trees' and
Platt repairs it completely, +0.004 against the trees' residual +0.13. One lead
instead of twelve costs 0.109 AUROC. Augmentation bought nothing. And the
globally perfect calibration hides device intercepts running from -0.49 to
+0.66.

**Step 4, transformers.** No transformer beat the CNN. The convolutional stem is
worth 0.0127 AUROC and the attention on top of it is worth nothing measurable.
The sharpest result in the project: **shuffling the beats at test time costs the
beat-tokenised transformer nothing**, +0.0010 [-0.0002, +0.0022], so its
self-attention is an expensive permutation-invariant pooling layer. No metric
would have revealed that; it took an intervention on the input.

## Layout

```
common/      dataset.py, eval_metrics.py, dl_common.py
data_prep/   audit_metadata.py, extract_records100.py, build_cache.py
data_raw/    ptbxl_database.csv, scp_statements.csv, ptbxl/, archive/
cache/       signals_int16.npy, ecg_ids.npy, beat_tokens.npz
steps/00_baseline/      labels, the demographic floor, net benefit
steps/01_artifact/      high pass, device, spectral shape
steps/02_morphology/    morphology.py, fiducials, 103 measurements
steps/02b_calibration/  Platt, isotonic, cost weighting
steps/03_cnn1d/         cnn1d.py, residual 1D CNN, ablations
steps/04_former/        former.py, beats.py, three tokenisations
```

Each step folder has its own README with the result, the figure and the
carry-forward. Steps 0 to 2b run on CPU in minutes. Steps 3 and 4 need a torch
build matching the GPU and take about twenty and forty minutes respectively on
an RTX 5090; the CPU build works and is roughly forty times slower.

## Reproducing

The dataset is **not** redistributed here. PTB-XL is 2.3 GB and is published by
PhysioNet under ODC-BY, so `data_raw/` and `cache/` are left out of the
repository and rebuilt locally:

```
# 1. fetch PTB-XL v1.0.3 from PhysioNet into data_raw/
#    https://physionet.org/content/ptb-xl/1.0.3/
python -I -X utf8 data_prep/audit_metadata.py      data_raw
python -I -X utf8 data_prep/extract_records100.py  data_raw
python -I -X utf8 data_prep/build_cache.py         data_raw cache

# 2. then each step, in order, from inside its own folder
```

What **is** in the repository: every script, every figure, every results file,
the 103-column derived morphology feature matrix, and the test-fold predictions
of every model, so the comparisons and bootstrap intervals can be re-checked
without downloading anything.

## Attribution

Code under the MIT license. The PTB-XL dataset is by Wagner et al., PhysioNet,
ODC-BY 1.0, https://doi.org/10.13026/kfzx-aw45 ; the derived feature matrices
and predictions in `steps/*/results/` carry that attribution.

Nam H. Le, University of Vermont, Department of Computer Science and the
Vermont Complex Systems Institute. nam.le@uvm.edu, drnamlabs.com

## What is deployable

For this target on this cohort, **the step 2 measured morphology model**, unless
the extra 0.018 AUROC can be shown to matter for a specific decision. It can be
audited, its failures attribute to a named measurement, and it is 201 numbers
rather than 1.7 million parameters.

## Not done

- **Temporal validation.** `recording_date` spans 1984-11-09 to 2001-06-11, so a
  train early, test late split is available inside this dataset and is the
  external validation TRIPOD+AI asks for.
- **Per-device recalibration.** Two architectures now agree that the global
  correction hides a full logit of spread across recording devices.
- **The 500 Hz copy.** Q duration is quantised to 10 ms at 100 Hz, which bounds
  the morphology model and therefore the gap being measured against it.
- External validation on a second cohort.
- Symbolic regression over signal operators, and a rendered-image plus
  vision-language model route, both of which would be read against the same
  three axes.
