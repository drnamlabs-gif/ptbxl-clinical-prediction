# Step 2b. Calibration

Three times the project had improved discrimination while calibration stayed bad
or got worse. This step stops and fixes it, and the result is partly not what was
expected.

![calibration and net benefit](figures/calibration_and_net_benefit.png)

## 1. Diagnosis: a model property, and the cause traces back to step 0

| Fold | mean predicted | observed | intercept | slope | AUROC |
| --- | --- | --- | --- | --- | --- |
| training folds 1-8 | 25.57% | 25.63% | +0.007 | **2.334** | 0.990 |
| validation fold 9 | 23.09% | 25.16% | +0.225 | 0.956 | 0.910 |
| test fold 10 | 22.15% | 25.49% | **+0.355** | 0.997 | 0.914 |

The slope of 2.33 and AUROC of 0.990 on the training folds are the usual
boosted-tree overfit and mean nothing. What matters is that the model
under-predicts on **both** held-out folds, so this is a property of the model,
not a peculiarity of fold 10.

The three folds have nearly identical MI prevalence: 25.63%, 25.16%, 25.49%. So
this is not a simple base rate shift. The thing that does differ is the share of
human-validated labels: **67.85% in training, 100% in folds 9 and 10**.

That closes a loop opened in step 0. Within the training folds the
human-validated subset has a prevalence of 20.59%, while folds 9 and 10, which
are entirely human-validated, run at about 25%. The model learns a risk function
for human-validated-looking records that is calibrated to 20.6%, then is
evaluated only on such records at 25.5%. The label-quality finding from step 0
turns out to be the cause of the calibration failure in step 2.

## 2. Recalibration, every mapping fitted on fold 9 and never on fold 10

| Variant | mean predicted | intercept | slope | Brier | AUROC |
| --- | --- | --- | --- | --- | --- |
| uncalibrated | 22.15% | +0.355 | 0.997 | 0.1026 | 0.9139 |
| intercept shift, +0.225 in logit | 24.23% | +0.130 | 0.996 | 0.1007 | 0.9139 |
| Platt scaling | 24.25% | **+0.124** | 1.042 | 0.1007 | 0.9139 |
| isotonic | 24.20% | +0.132 | 0.980 | 0.1014 | 0.9126 |

Paired patient bootstrap, isotonic minus uncalibrated:

| | delta | crosses zero |
| --- | --- | --- |
| absolute calibration intercept | **-0.2206 [-0.2356, -0.2046]** | no |
| Brier | -0.0011 [-0.0026, +0.0003] | yes |
| AUROC | -0.0013 [-0.0024, -0.0002] | no |
| net benefit at pt = 0.20 | +0.0011 [-0.0041, +0.0075] | **yes** |

A one-parameter intercept shift recovers most of what isotonic does. The extra
flexibility is not needed here.

Note the residual: the intercept lands at about +0.13, not 0. The correction can
only be as large as what fold 9 reveals, and fold 9 was off by +0.225 while fold
10 was off by +0.355. You cannot recalibrate away a difference between the fold
you tuned on and the fold you are judged on.

## 3. Does the selection criterion change the model?

Hyperparameter chosen on fold 9 three different ways:

| l2 | val AUROC | absolute intercept | mean net benefit, 0.10 to 0.30 |
| --- | --- | --- | --- |
| 0.0 | 0.9104 | 0.225 | 0.1788 |
| 0.1 | 0.9114 | **0.197** | 0.1796 |
| 1.0 | 0.9125 | 0.232 | 0.1803 |
| 10.0 | **0.9137** | 0.238 | **0.1805** |

Selecting by AUROC and by net benefit both pick l2 = 10. Selecting by calibration
picks l2 = 0.1. So the criterion does change the answer, but the spread across
the grid is small enough that this is a weak demonstration, not a strong one.
Reported as it is rather than inflated.

## 4. Training with the cost ratio, and a clean negative result

At a threshold of 0.20 a false positive costs 0.25 of a true positive, so the
positive class was weighted four to one to encode that asymmetry in the loss.

| | mean predicted | intercept | net benefit at 0.20 |
| --- | --- | --- | --- |
| cost weighted, raw | 32.62% | **-0.674** | 0.1834 |
| cost weighted, then isotonic | 24.14% | +0.135 | 0.1834 |
| plain training, then isotonic | 24.20% | +0.132 | **0.1833** |

Cost weighting bought **nothing**. It destroyed calibration in the other
direction, over-predicting instead of under-predicting, and once that was
repaired by recalibration it landed on the same net benefit as plain training
plus recalibration, to four decimal places.

## 5. The finding that was not expected

The prediction going into this step was that fixing calibration would improve net
benefit. **It did not.**

Net benefit across the whole threshold band is unchanged within noise:
+0.0011 [-0.0041, +0.0075] at pt = 0.20, and in the figure the recalibrated and
uncalibrated curves lie on top of each other.

The reason is structural rather than accidental. Net benefit at a fixed threshold
depends on the ranking and on which records sit either side of that threshold.
Recalibration is a monotone map, so it cannot change the ranking at all; it can
only slide records across the cut. Here the sliding helped some and hurt others
and the net was nil.

So calibration and threshold decisions are a third separate axis, not two names
for the same thing:

- **AUROC** says how well the model ranks.
- **Calibration** says whether the number can be read as a risk.
- **Net benefit at a threshold** says whether acting at that cut is worthwhile.

Recalibration is still necessary, because without it the predicted 22% is simply
not 22% and no one can set a threshold from it or combine it with anything else.
It is just not sufficient, and claiming it improves decisions would have been
wrong on this evidence.

## Carry forward

- Use **Platt scaling fitted on fold 9**. One parameter, best intercept, zero
  AUROC cost. Isotonic is not worth its small discrimination loss here.
- Report the residual intercept honestly: about +0.13 after correction.
- Do not use cost-weighted training as a substitute for recalibration.
- For step 3, the comparison point is AUROC 0.918 from step 2 with a Platt
  correction applied, and any claimed improvement needs to be shown on all three
  axes, not only the first.

## Run

```
python -I -X utf8 run_calibration.py ../../data_raw ../../cache \
       ../02_morphology/results results figures
```
