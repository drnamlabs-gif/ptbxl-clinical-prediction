# Step 1. Artifact control

**Question.** Step 0 reached AUROC 0.795 using only mean, sd, min, max,
percentiles and RMS per lead. Every one of those is inflated by baseline wander
and broadband noise, and the example plot showed heavy wander in the inferior
leads of an infarction record. So: is the floor reading how the recording was
made rather than what the heart was doing?

**Answer: no.** The hypothesis is refuted by direct intervention. A separate and
unexpected confound did turn up, and it is also not fatal.

![artifact probes](figures/artifact_probes.png)

## Probes

| Probe | What it asks | Strength |
| --- | --- | --- |
| P1 | Do the dataset's own artifact annotations predict MI? | Correlational, confounded: a flag exists only where a human looked |
| P2 | Does artifact measured from the signal predict MI? | Correlational |
| P3 | Does the recording device alone predict MI? | Correlational |
| P4 | Does the step 0 model hold on records with no artifact annotation? | Correlational |
| P5 | High pass at 0.5 Hz, recompute identical features, refit | **Intervention** |
| P6 | Does the waveform still add once device is known? | Controlled comparison |

## Results, test fold 10, 2158 records

| Model | features | AUROC | AUROC, un-annotated subset |
| --- | --- | --- | --- |
| artifact annotation flags only | 6 | 0.538 | 0.500 |
| recording device only | 12 | 0.634 | 0.630 |
| demographics only | 2 | 0.693 | 0.691 |
| spectral shape only | 36 | 0.708 | 0.720 |
| demographics + device | 14 | 0.716 | 0.716 |
| step 0 features | 86 | 0.795 | 0.805 |
| step 0 features, high passed | 86 | 0.798 | 0.811 |
| high passed + demographics + device | 98 | **0.806** | 0.818 |

Paired patient-level bootstrap, 1000 replicates:

| Comparison | delta AUROC | crosses zero |
| --- | --- | --- |
| P5. remove baseline wander | +0.0035 [-0.0069, +0.0138] | **yes** |
| P6. device added to age and sex | +0.0227 [+0.0080, +0.0371] | no |
| P6b. waveform added on top of device and demographics | +0.0901 [+0.0694, +0.1139] | no |

## Reading

**P5 settles it.** The high pass cut median low-frequency power share from 0.0128
to 0.0043, a threefold reduction, so the wander really was removed. AUROC did not
move: +0.0035 with an interval straddling zero. The floor is not wander. The
suspicion raised at the end of step 0 was wrong, and it is worth having tested
rather than carried forward as a worry.

**P1 is nearly uninformative, and its 0.500 on the un-annotated subset is a
tautology, not a finding.** The un-annotated subset is by definition the one
where every flag is zero, so the model sees a constant and must score chance.
Noting this because the number looks like evidence and is not. The one
association worth keeping is `extra_beats`: 37.9% MI where annotated against
24.4% where not. That is very likely physiology, since ventricular ectopy
accompanies ischaemic heart disease, not a recording defect.

**P3 and P6 found a genuine confound that was not the one being looked for.**
Knowing only which of twelve machines recorded the ECG gives AUROC 0.634, and
adds a real +0.023 on top of age and sex. Device stands in for era, site and
referral population across a dataset collected over seventeen years. It has to be
reported, and in a prospective setting it would not be available as a feature.

**P6b is the reassuring one.** With both demographics and device already in the
model, the waveform still adds +0.090 [+0.069, +0.114]. The signal carries real
information about the patient that is not explained by who they are or where they
were recorded. That is the permission slip to build the rest of the ladder.

**Note on naming.** The P2 probe was originally called "measured artifact". That
name was wrong and has been corrected to "spectral shape". Low and high frequency
power shares are not purely artifact: wide Q waves and ST shifts move energy down
in frequency, and QRS sharpness sets the high frequency content. Given P5, most
of what that probe sees is likely cardiac rather than noise.

## Consequence for later steps

1. Report device-stratified performance in every later model. It is a real
   confound, measured here at +0.023.
2. Keep the 0.5 Hz high pass in the preprocessing chain. It costs nothing,
   removes a nuisance, and makes the morphology measurements in step 2 cleaner.
3. The floor to beat is now **0.806**, not 0.795: high passed features plus
   demographics plus device. Any later model should be compared against that, not
   against the weaker number.

## Run

```
python -I -X utf8 run_artifact.py ../../data_raw ../../cache results figures
```
