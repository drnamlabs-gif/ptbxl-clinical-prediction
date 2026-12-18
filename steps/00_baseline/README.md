# Step 0. The floor, and what a third of the labels is worth

**Question.** PTB-XL ships a flag, `validated_by_human`, and only **73.65%** of
records carry it. The rest were labelled from an automatically generated report.
The two groups disagree sharply about how common myocardial infarction is:

| Label source | n | MI prevalence |
| --- | --- | --- |
| validated by a cardiologist | 16,056 | 21.7% |
| not validated, machine report | 5,743 | 34.7% |

Thirteen percentage points apart. So: is a third of the training data worth
keeping, when a third of it is labelled by a machine that over-calls the disease?

**Answer.** Keep it. Dropping it improves AUROC by 0.008, an interval that barely
clears zero, and clearly damages calibration.

![decision curve](figures/decision_curve_and_calibration.png)

## Correction worth recording

The first version of this step claimed that published PTB-XL benchmarks are
partly tested against machine labels. That is **wrong**. The dataset authors put
only human-validated records into folds 9 and 10, which was verified here: both
are 100% validated. The label-quality problem is a property of the **training**
set, where 32% of labels are machine-made, and the experiment was redesigned
around that.

## Models, deliberately weak

The point of this step is the evaluation, not the architecture.

- **M0, demographics**: age and sex. The floor any clinical model must clear.
- **M1, distributional signal statistics**: per lead mean, sd, min, max, 5th and
  95th percentile, RMS. 84 features carrying **no ECG morphology at all**: no R
  peak detection, no ST measurement, no interval timing.

Logistic regression, regularisation picked on fold 9, reported once on fold 10.
Each trained twice, on all training labels and on validated labels only.

## Results, test fold 10

Intervals are 2000 bootstrap replicates resampled over **patients**, not
records, because some patients contribute up to ten recordings.

| Model | AUROC | calibration intercept | slope |
| --- | --- | --- | --- |
| demographics, all labels | 0.693 [0.667, 0.720] | -0.049 [-0.162, +0.056] | 1.165 |
| demographics, validated only | 0.710 [0.684, 0.735] | +0.281 [+0.166, +0.387] | 1.164 |
| signal stats, all labels | 0.795 [0.773, 0.817] | **+0.006** [-0.114, +0.120] | 0.906 |
| signal stats, validated only | 0.803 [0.781, 0.824] | +0.279 [+0.154, +0.398] | 0.896 |

Paired bootstrap, dropping the machine labels minus keeping them:

| | delta AUROC | delta absolute calibration intercept |
| --- | --- | --- |
| demographics | +0.016 [+0.007, +0.026] | +0.219 [+0.005, +0.335] |
| signal statistics | +0.008 [+0.000, +0.015] | +0.229 [+0.042, +0.292] |

## What this says

**Age and sex alone reach 0.693.** Any ECG result reported without this floor is
quietly crediting the waveform for work the demographics did.

**Amplitude statistics with no morphology reach 0.795.** Nothing here knows what
an ST segment is, so the headroom that genuinely belongs to learned ECG
morphology is narrower than a bare AUROC suggests.

**The cleaner-label model is the one you cannot act on.** It wins on AUROC and
systematically under-predicts, intercept +0.279, mean predicted risk 21.7%
against an observed 25.5%, because the validated subset of the training folds
has a lower base rate (20.6%) than the validated test fold (25.5%). The noisy
labels were accidentally propping up the base rate.

![net benefit difference](figures/net_benefit_difference.png)

**Net benefit resolves it.** Across 120 thresholds from 0.02 to 0.60 the
difference between the two training regimes is smaller than the bootstrap
uncertainty at **107 of them**. Only below about 0.11 does dropping the machine
labels help, by under 0.006. In decision terms: keep the labels, spend the
effort on calibration instead.

That under-prediction is picked up again in
[step 2b](../02b_calibration/README.md), where it turns out to be the cause of
the calibration failure of a far stronger model.

## Run

```
python -I -X utf8 run_linear.py   ../../data_raw ../../cache results
python -I -X utf8 run_figures.py  ../../data_raw ../../cache results figures
python -I -X utf8 plot_examples.py ../../data_raw ../../cache figures
```
