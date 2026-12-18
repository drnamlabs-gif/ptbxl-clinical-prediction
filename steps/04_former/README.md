# Step 4. Transformers, and what a token should be

**Question.** Not "is a transformer better", which is unanswerable as posed, but
a narrower one: holding the parameter budget and the training recipe fixed, does
the choice of **what a token is** change anything?

**Answer.** No transformer beat the step 3 CNN, and the one that came closest is
the one with a convolutional stem. Attention over raw patches loses by a real
margin. Attention over convolutional features ties. And on the beat-tokenised
model, **shuffling the beats at test time costs nothing**, which says the
attention mechanism is not using the one thing it was given attention for.

![three axes](figures/former_three_axes.png)

## The three tokenisations

| | a token is | parameters |
| --- | --- | --- |
| PatchFormer | a fixed 250 ms slice of all 12 leads | 1.56M |
| HybridFormer | a convolutional feature vector | 1.77M |
| BeatFormer | **one heartbeat**, located by the step 2 R-peak detector | 1.59M |
| step 3 CNN, the reference | not a sequence model | 1.66M |

Only BeatFormer's tokenisation is a claim about the domain: that the natural
unit of an ECG is the beat, and that what matters is how beats differ from one
another. Beat tokens come from the same detector audited in step 2, giving a
median of 11 beats per record, 8.6% of records hitting the budget of 16, and 7
records of 21,388 with no usable beat at all.

Everything else is held fixed: the same preprocessing, the same optimiser and
one-cycle schedule, the same augmentation, five seeds each, selection on fold 9
validation AUROC, logit averaging across seeds, Platt on fold 9.

## Results, test fold 10

| Model | per seed | ensemble | intercept after Platt | NB at 0.20 |
| --- | --- | --- | --- | --- |
| step 2 morphology | | 0.9176 | +0.116 | 0.1855 |
| **step 3 CNN** | 0.9288 +- 0.0016 | **0.9359** | +0.004 | 0.1901 |
| PatchFormer | 0.9091 +- 0.0065 | 0.9229 | +0.090 | 0.1840 |
| HybridFormer | 0.9281 +- 0.0037 | 0.9356 | +0.038 | 0.1946 |
| BeatFormer | 0.9243 +- 0.0020 | 0.9312 | +0.035 | 0.1903 |
| CNN + HybridFormer | | 0.9372 | +0.030 | 0.1939 |

Paired patient bootstrap against the step 3 CNN:

| | delta AUROC | crosses zero |
| --- | --- | --- |
| PatchFormer | **-0.0130 [-0.0206, -0.0060]** | no |
| HybridFormer | -0.0003 [-0.0036, +0.0030] | yes |
| BeatFormer | -0.0047 [-0.0103, +0.0012] | yes |
| CNN + HybridFormer | +0.0013 [-0.0004, +0.0030] | yes |

HybridFormer was the one selected on fold 9, where it scored 0.9427, the highest
validation number in the project. On fold 10 it is 0.9356 against the CNN's
0.9359. The validation lead did not survive the test fold, which is what model
selection does and why selection was kept on fold 9 and reported from fold 10.

Against the step 2 measured morphology, HybridFormer gives
**+0.0181 [+0.0069, +0.0287]**, which is the same gain the CNN found. The
deep models agree with each other about how much headroom exists above 103
measured numbers, and it is about 0.018 AUROC.

## 1. The convolution is doing the work, not the attention

PatchFormer and HybridFormer differ in exactly one thing: whether a short
convolutional stem runs before attention. That one difference is worth
**0.0127 AUROC**, from 0.9229 to 0.9356, and it is the difference between losing
to the CNN by a margin that excludes zero and tying it.

Read the other way round: adding attention on top of convolution bought nothing
measurable, while adding convolution under attention bought a lot. For a 10 s
signal sampled at 100 Hz, with the diagnostic evidence living inside a 100 ms
window, translation equivariance is the useful prior and global token mixing is
not. A patch embedding has to learn equivariance from 17,084 records; a
convolution is given it for free.

PatchFormer also needed far longer to train, stopping between epoch 19 and 71
against 13 to 35 for HybridFormer, and had the widest seed spread, +-0.0065
against +-0.0037. Both are the signature of a model spending capacity learning
structure it could have been given.

## 2. The sharp negative: BeatFormer does not use beat order

![tokens](figures/former_tokens.png)

The beats of every test record were randomly permuted and the trained model was
asked again. If attention were using the relationship between beats, this should
hurt.

| | test AUROC |
| --- | --- |
| beats in order | 0.9312 |
| beats shuffled | **0.9322** |

Difference **+0.0010 [-0.0002, +0.0022]**. Shuffling does not hurt, and if
anything is a hair better.

So BeatFormer's self-attention over beats is functioning as a permutation
invariant pooling layer over beat morphology. Its defining machinery is idle.
Nothing is attending from one beat to another in a way that affects the output.

Two readings, and both are worth keeping:

- **The task does not need it.** MI in PTB-XL is largely healed infarction, whose
  signature is a pathological Q wave, which is a property of a single beat. Step
  2 found exactly this, with Q amplitude and Q duration outweighing every other
  measurement family. Beat-to-beat relations are a rhythm question, and this is
  not a rhythm task. Order invariance is arguably the **correct** inductive bias
  here and the model found it.
- **The architecture is unjustified anyway.** If a permutation invariant pooling
  is what is wanted, mean pooling over beat encodings would do it with a fraction
  of the parameters. Keeping 1.59M parameters of attention to implement a mean is
  not a defensible design, and no AUROC table would have revealed this. **It took
  an intervention on the test input, not a metric.**

The same test should be run before any sequence model over beats is claimed to
model rhythm. It costs one forward pass.

## 3. Calibration repeats what step 3 found, including the warning

Every transformer over-predicts before correction and Platt repairs all of them,
slopes moving to 0.975 to 0.981. HybridFormer's raw slope is 0.737, nearly the
same overconfidence as the CNN's 0.711. Two architectures, one failure mode, one
cure.

And the device warning from step 3 reproduces exactly, which is what makes it a
property of the data rather than of one model:

| device | n | CNN | HybridFormer | HybridFormer intercept |
| --- | --- | --- | --- | --- |
| CS-12 | 686 | 0.9188 | 0.9192 | +0.173 |
| CS-12 E | 437 | 0.9600 | 0.9626 | **+0.574** |
| AT-6 C 5.5 | 382 | 0.9529 | 0.9491 | **-0.469** |
| AT-6 6 | 236 | 0.9457 | 0.9404 | -0.424 |
| AT-60 3 | 171 | 0.9257 | 0.9293 | +0.376 |

A global intercept of +0.038 sitting on top of a device spread of a full logit.
Step 3 found -0.49 to +0.66; step 4 finds -0.47 to +0.57. Same data, same
cancellation, different architecture.

## 4. No complementarity

Averaging the calibrated logits of the CNN and HybridFormer gives 0.9372 against
0.9359, a delta of +0.0013 [-0.0004, +0.0030]. Two models of different families
at the same budget, and combining them adds nothing detectable. They are making
the same mistakes on the same records, which puts the ceiling in the data rather
than in the architecture.

## Run

```
python -I -X utf8 run_former.py ../../data_raw ../../cache results figures \
       --epochs 80 --seeds 5
python -I -X utf8 run_former.py ../../data_raw ../../cache results figures \
       --figures-only
```

The first run builds and caches `cache/beat_tokens.npz`, about 1 GB. Fifteen
training runs take roughly forty minutes on an RTX 5090.

## Where this leaves the project

The ladder from step 0 to step 4, test fold 10:

| | AUROC | what it costs to read the model |
| --- | --- | --- |
| age and sex | 0.693 | nothing |
| distributional signal statistics | 0.806 | nothing |
| **103 measured morphology features** | **0.9176** | every feature has a name |
| 1D CNN on the raw waveform | 0.9359 | 1.66M opaque parameters |
| best transformer | 0.9356 | 1.77M opaque parameters |

Learned representations are worth **+0.018 AUROC** over measured cardiology, and
that is the whole of it: three architectures at matched budget agree on the
number. At the threshold where someone would act, pt = 0.20, that gain does not
clear the bootstrap noise.

The honest summary is that for this target on this cohort, **the measured
morphology model is the one to deploy** unless the extra 0.018 can be shown to
matter for a specific decision, because it can be audited, its failures can be
attributed to a named measurement, and it is 201 numbers instead of 1.7 million.

## Not done

- Temporal validation on `recording_date`, 1984 to 2001. That is the external
  validation TRIPOD+AI asks for and it is available inside this dataset.
- Per-device recalibration, now that two architectures have shown the global
  correction hides a full logit of spread.
- The 500 Hz copy of every record. Q duration is quantised to 10 ms at 100 Hz,
  which is the binding limit on the morphology model and therefore on the gap
  being measured here.
