# Step 2. Real morphology

**Question.** Steps 0 and 1 used features that contain no cardiology: mean, sd,
min, max, percentiles, RMS. The diagnosis of myocardial infarction is made from
specific, measurable things. What happens if the model is given those instead?

**Answer.** AUROC goes from the 0.806 floor to **0.918**, a gain of
+0.111 [+0.094, +0.128] on a patient-level bootstrap. The features the model
leans on are the ones a cardiologist would name.

![median beat fiducials](figures/median_beat_fiducials.png)

## What is measured

Per record: high pass at 0.5 Hz (step 1), detect R peaks on the vector magnitude
of the eight independent leads, cut a window from 250 ms before to 400 ms after
each R, take the **median beat** per lead, then locate fiducials and measure.

Per lead, 8 measurements: ST level at J+60 ms, ST slope, Q amplitude, Q duration,
Q to R ratio, R amplitude, S amplitude, T amplitude. Per record, 5 more: heart
rate, RR standard deviation, beats used, QRS axis, QRS duration, plus a J point
quality number. 103 features in total.

Baseline reference is the median of the PR segment from 200 to 120 ms before R,
taken per lead, so every amplitude is measured against that record's own
isoelectric line.

## Finding the fiducials took three attempts, two of which were wrong

Worth recording, because the failures were informative and the fixes were not
cosmetic.

**Attempt 1, threshold on both sides, 120 ms search limit.** The J point was
taken where the vector magnitude first fell below 10% of its value at R.
Result: the limit was hit in **14.7%** of records, so for one record in seven the
J point sat inside the QRS and ST was measured in the wrong place.

**Attempt 2, same threshold, limit widened to 200 ms.** This made it **worse**:
saturation rose to 30.3%, median QRS duration reached 180 ms, and test AUROC fell
from 0.916 to 0.906. The reason is that on many beats the T wave never falls
below any fraction of the R peak that also sits below the ST segment, so a wider
window simply let the search run through the ST segment and into the T wave.

**Attempt 3, which is what is used.** Different rules for the two sides, because
the physiology differs:

- **Offset, the J point: trough.** There is genuine electrical quiet between the
  end of depolarisation and the start of repolarisation, so the magnitude has a
  local minimum there. A trough search finds it without needing any scale.
  Result: the magnitude at the located J point is a median of **5.2%** of the
  magnitude at R, p90 9.8%. The trough is real.
- **Onset: threshold.** A trough search fails here, because the PR segment is
  quiet along its whole length, so the minimum lands arbitrarily in flat noise
  and drags the onset to the search limit. That inflated QRS duration and, more
  seriously, widened the Q wave measurement window until it swallowed the P
  wave, corrupting the two features the model relies on most.

Fixing the onset raised the linear model from 0.820 to 0.836 on morphology alone,
which is what should happen when a measurement becomes more valid.

## Known remaining defects

- **QRS duration is biased long.** Median 120 ms against a normal range of
  roughly 80 to 100 ms. Usable as a relative feature, but it should not be
  quoted as a clinical QRS duration.
- **10 ms resolution.** A pathological Q wave is defined as lasting at least
  40 ms, which is four samples at 100 Hz. Q duration is a coarse estimate. The
  archive holds a 500 Hz copy of every record if this becomes binding.
- Heart rate is implausible in 0.28% of records, and the median beat could not be
  built for 6 records out of 21,388.

## Results, test fold 10

| Feature set | model | n | test AUROC |
| --- | --- | --- | --- |
| step 1 floor: stats + demographics + device | logistic | 98 | 0.8064 |
| step 1 floor | boosted trees | 98 | 0.8497 |
| morphology only | logistic | 103 | 0.8359 |
| morphology only | boosted trees | 103 | 0.9118 |
| morphology + demographics | boosted trees | 105 | 0.9162 |
| morphology + demographics + device | boosted trees | 117 | 0.9137 |
| **morphology + stats + demographics + device** | **boosted trees** | 201 | **0.9176** |

Paired patient bootstrap against the step 1 floor:

| Comparison | delta AUROC |
| --- | --- |
| morphology instead of statistics, logistic | +0.0399 [+0.0241, +0.0538] |
| morphology instead of statistics, boosted trees | +0.1072 [+0.0909, +0.1247] |
| everything together, boosted trees | +0.1112 [+0.0939, +0.1280] |

For scale: published deep learning benchmarks on the PTB-XL MI superclass sit
around 0.93. Measured morphology plus gradient boosting lands within roughly
0.015 of that, using quantities that can be printed, checked and argued with.

## What the model leans on, and why it is reassuring

Summed absolute standardised coefficients of the linear model, by measurement
family:

| Family | total weight |
| --- | --- |
| R amplitude | 2.76 |
| **Q duration** | 2.70 |
| S amplitude | 2.60 |
| **Q amplitude** | 2.42 |
| ST level at J+60 | 1.89 |
| T amplitude | 1.86 |

Q wave amplitude and duration together outweigh every other family. That is the
right answer for this cohort: PTB-XL infarctions are largely **healed or old**
infarctions, and the ECG signature of an old infarction is a pathological Q wave,
not ST elevation, which marks the acute event. A model that had latched onto an
artifact would not have reproduced that ordering.

The single largest coefficient is aVL R amplitude, and aVL is the high lateral
lead. Among the top twenty are Q duration in aVF, V3 and lead I, ST level at J+60
in leads I and V2, and T amplitude in III, aVR and V4. These are the leads and the
measurements that infarction localisation actually uses.

## Run

```
python -I -X utf8 run_morphology.py ../../data_raw ../../cache results figures
python -I -X utf8 diagnose.py ../../data_raw ../../cache results
```

Feature extraction takes about 30 seconds for the full cohort on CPU and is
cached to `results/morph_features.npz`. Delete that file to force re-extraction.

## Carry forward

- The floor for step 3 is **0.918**, not 0.806.
- Calibration is still the weak point: the best model's intercept is +0.357,
  predicting a mean risk of 22.2% against an observed 25.5%. Discrimination keeps
  improving while calibration does not. That is now the third time in this
  project, and it is the thing worth fixing rather than chasing AUROC.
- A 1D CNN should be compared against 0.918 from interpretable measurements, and
  the honest question is not whether it wins but whether it wins by enough to
  give up being able to read the model.
