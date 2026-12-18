# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Cut every record into individual beats, so that a beat can be a token.

The R-peak detector is the one from step 2, reused rather than rewritten, so
the BeatFormer inherits exactly the detection quality that was audited there:
median 10 beats per 10 s record, median beat construction failing on 6 records
out of 21,388.

Output layout: (N, 12, max_beats * beat_len), beats laid end to end along time.
That shape is a lie about time, since the gaps between beats are discarded, and
it is chosen anyway because it lets the shared training code treat this tensor
like any other signal tensor. The model reshapes it back to (B, K, 12, L) in its
own forward pass. Records with fewer than max_beats beats are zero padded, and
a zero beat is the padding marker.

WHAT THIS REPRESENTATION THROWS AWAY, stated because it bounds the result:
  - the interval between beats, so rhythm is gone except through beat order
  - any abnormality between beats rather than within one
  - the first and last partial beats at the window edges
Heart rate and RR variability were features in step 2 and carried real weight.
A BeatFormer that loses to the others may be losing to this, not to attention.
"""

import sys
from pathlib import Path

import numpy as np

BEAT_PRE, BEAT_POST = 25, 40        # 250 ms before R to 400 ms after, as step 2
BEAT_LEN = BEAT_PRE + BEAT_POST + 1  # 66 samples
MAX_BEATS = 16


def build_beat_tensor(x, morph_dir, max_beats=MAX_BEATS, verbose=True):
    """x is (N, 12, 1000) already high passed and scaled. Returns the tensor."""
    sys.path.insert(0, str(Path(morph_dir)))
    import morphology as mo

    n = len(x)
    out = np.zeros((n, 12, max_beats * BEAT_LEN), dtype=np.float32)
    counts = np.zeros(n, dtype=np.int32)
    for i in range(n):
        sig = x[i].T                                  # (1000, 12) for step 2 API
        vm = np.sqrt((sig[:, mo.INDEPENDENT] ** 2).sum(axis=1))
        peaks = mo.refine_on_raw(vm, mo.detect_r_peaks(vm))
        usable = [p for p in peaks
                  if p - BEAT_PRE >= 0 and p + BEAT_POST + 1 <= sig.shape[0]]
        for k, p in enumerate(usable[:max_beats]):
            w = sig[p - BEAT_PRE: p + BEAT_POST + 1].T    # (12, 66)
            out[i, :, k * BEAT_LEN:(k + 1) * BEAT_LEN] = w
        counts[i] = min(len(usable), max_beats)
        if verbose and (i + 1) % 5000 == 0:
            print(f"  {i + 1} / {n}")
    return out, counts


def load_or_build(x, cache_path, morph_dir, verbose=True):
    cache_path = Path(cache_path)
    if cache_path.exists():
        z = np.load(cache_path)
        if verbose:
            print(f"loaded cached beat tokens {z['beats'].shape}")
        return z["beats"], z["counts"]
    beats, counts = build_beat_tensor(x, morph_dir, verbose=verbose)
    np.savez(cache_path, beats=beats, counts=counts)
    if verbose:
        print(f"wrote {cache_path}  {beats.shape}")
    return beats, counts
