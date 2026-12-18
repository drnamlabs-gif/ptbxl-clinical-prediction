# Step 3. A 1D CNN on the raw waveform

**Question.** Step 2 reached AUROC 0.9176 from 103 measured quantities a
cardiologist can name. Does a network that reads the raw 12-lead waveform beat
that, and if so, by enough to be worth giving up a model you can read?

**Answer.** It beats it on discrimination, by a margin that is real rather than
noise: **AUROC +0.0184 [+0.0073, +0.0294]** on a paired patient bootstrap. It
does not beat it where the decision is made: **net benefit at pt = 0.20 changes
by +0.0046 [-0.0044, +0.0136]**, which includes zero.

![three axes](figures/cnn_three_axes.png)

## Setup

Five seeds per configuration, each selected on fold 9 validation AUROC, then
averaged in logit space. The reference is step 2 refitted here, not quoted, so
every comparison is paired on the same test records. Platt scaling is fitted on
fold 9 and applied to fold 10, as decided in step 2b.

The preprocessing carries one decision that is not the default and matters:
**no per-record normalisation**. A pathological Q wave is defined by amplitude
relative to R in millivolts and ST elevation is defined in millivolts, so
z-scoring each record would delete the target. Instead one scale per lead is
computed on the training folds and applied everywhere.

1.66M parameters, about 1 second per epoch on an RTX 5090 with the whole cohort
resident on the GPU. Fifteen training runs in under twenty minutes, which is why
five seeds were affordable and the seed spread can be reported rather than
guessed at.

## Results, test fold 10

| Model | n features or params | test AUROC | intercept after Platt | NB at 0.20 |
| --- | --- | --- | --- | --- |
| step 2 morphology + Platt | 201 features | 0.9176 | +0.116 | 0.1855 |
| **CNN 12 lead + Platt** | 1.66M params | **0.9359** | **+0.004** | 0.1901 |
| CNN 12 lead, no augmentation | 1.66M | 0.9332 | +0.007 | 0.1914 |
| CNN lead II only | 1.65M | 0.8271 | +0.071 | 0.1435 |

Per seed, the 12-lead CNN gives test AUROC **0.9288 +- 0.0016**; the five-seed
ensemble gives 0.9359. The ensemble is worth about +0.007, more than the seed
spread, so the ensembling is doing real work and a single seed would have
understated the model.

Paired patient bootstrap, CNN minus step 2:

| Axis | delta | crosses zero |
| --- | --- | --- |
| AUROC | **+0.0184 [+0.0073, +0.0294]** | no |
| negative absolute calibration intercept | +0.1123 [-0.1211, +0.1696] | yes |
| net benefit at pt = 0.20 | +0.0046 [-0.0044, +0.0136] | **yes** |

## The three findings

**1. The AUROC gain is real and does not reach the decision.** This is the step
2b lesson arriving from the other direction. There the ranking was held fixed
and the probabilities were corrected, and net benefit did not move. Here the
ranking genuinely improved, and net benefit still did not move detectably. At
pt = 0.20 the model flags about 37% of records either way; what the CNN changes
is the ordering deep inside each side of the cut, which is where AUROC looks and
where a threshold decision does not. **A model is only better at the threshold
where you are going to act, and AUROC does not know where that is.**

**2. The CNN's miscalibration runs the opposite way, and Platt fixes it
completely.** Boosted trees under-predict here, intercept +0.355 before
correction and +0.116 after. The CNN **over**-predicts, intercept -0.211, and
after Platt lands at **+0.004**. Two different model families, two opposite
calibration errors, and the one-parameter correction works far better on the
network. The reason is that the CNN's error really is a monotone squash of the
logit, slope 0.711, which is exactly what Platt is shaped to undo. The tree's
residual error is not, so it survives the correction. Step 2b said recalibration
could not repair a train-versus-test label-quality difference; it can repair an
overconfident logit scale.

**3. Twelve leads are not decoration: one lead costs 0.109 AUROC.** Lead II
alone gives 0.8271, a paired loss of **-0.1088 [-0.1276, -0.0905]**. That is
consistent with step 2, where the single largest linear coefficient was aVL R
amplitude, a high lateral lead that lead II cannot see. Infarction localisation
is a spatial problem and both models independently say so.

## The negative result

**Augmentation bought nothing**: -0.0027 [-0.0068, +0.0015], which includes
zero. Time shift, 10% amplitude jitter and lead dropout left discrimination
where it was. The honest reading is that the cohort is large enough relative to
a 1.66M parameter network that this particular augmentation set is not the
binding constraint. It is kept in the default configuration only because lead
dropout mimics a disconnected electrode, which is a real failure mode in
deployment, not because it improves the number here.

The augmented runs did train longer before early stopping, 30 to 40 epochs
against 22 to 30, which is the usual sign of a mild regulariser that does not
happen to pay.

## The deployment warning

| device | n | prevalence | step 2 AUROC | CNN AUROC | CNN intercept |
| --- | --- | --- | --- | --- | --- |
| CS-12 | 686 | 32.22% | 0.8997 | 0.9188 | +0.130 |
| CS-12 E | 437 | 12.59% | 0.9234 | 0.9600 | **+0.660** |
| AT-6 C 5.5 | 382 | 20.94% | 0.9284 | 0.9529 | **-0.487** |
| AT-6 6 | 236 | 21.19% | 0.9181 | 0.9457 | -0.473 |
| AT-60 3 | 171 | 34.50% | 0.9324 | 0.9257 | +0.300 |

The CNN discriminates better on four devices of five. But the **globally
perfect calibration of +0.004 is an average over device-specific intercepts that
run from -0.49 to +0.66 and cancel**. On a CS-12 E the model under-predicts
badly; on an AT-6 it over-predicts badly. A single global Platt correction
cannot fix offsets that point in opposite directions by subgroup.

So the headline calibration number is true and misleading at the same time, and
anyone deploying this on a single-vendor fleet would get the subgroup intercept,
not the average. Step 1 found device to be a real but non-fatal confound for
discrimination. For calibration it is worse than that.

## Run

```
python -I -X utf8 run_cnn.py ../../data_raw ../../cache results figures \
       --epochs 80 --seeds 5
python -I -X utf8 run_cnn.py ../../data_raw ../../cache results figures \
       --figures-only
```

`--smoke` runs one seed for four epochs as a wiring check. Requires a torch
build matching the GPU; the CPU build works and takes roughly forty times
longer.

## Carry forward

- The number to beat in step 4 is **0.9359**, the five-seed CNN ensemble, and it
  must be beaten on the same three axes.
- Any step 4 comparison must be at matched parameter count and matched training
  recipe, otherwise it measures the budget rather than the architecture.
- Report seed spread, not a single run. Here it was +-0.0016, small enough that
  a 0.003 difference between architectures would be meaningless at one seed.
- **Device-stratified calibration is now a required output**, not an extra. The
  global intercept hides a 1.1 logit spread across devices.
