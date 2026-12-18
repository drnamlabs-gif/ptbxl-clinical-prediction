# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Measure the things a cardiologist actually measures.

The step 0 and step 1 features carry no cardiology at all. The diagnostic
criteria for myocardial infarction are explicit and measurable: ST segment
deviation, pathological Q waves, T wave inversion. This module measures them.

Pipeline per record:
  1. high pass at 0.5 Hz, as established in step 1
  2. detect R peaks on a vector magnitude built from the eight independent leads
  3. cut a window around every R peak and take the MEDIAN beat per lead, which
     suppresses ectopy and noise without discarding the recording
  4. locate the isoelectric baseline, QRS onset and QRS offset (the J point)
  5. measure, per lead: ST level at J+60 ms, ST slope, Q amplitude and duration,
     R and S amplitude, T amplitude, QRS duration
  6. measure, per record: heart rate, RR variability, QRS axis, beat count

RESOLUTION CAVEAT, stated here because it limits what follows. These records are
100 Hz, so one sample is 10 ms. A pathological Q wave is defined as lasting at
least 40 ms, which is four samples. Q duration is therefore measured coarsely
and should be read as a 10 ms-quantised estimate. The archive also contains a
500 Hz copy of every record if this turns out to bind.
"""

import numpy as np
from scipy import signal as sps

FS = 100.0
PRE_MS, POST_MS = 250, 400          # median beat window around R
PRE = int(PRE_MS * FS / 1000)       # 25 samples
POST = int(POST_MS * FS / 1000)     # 40 samples
ISO_FROM, ISO_TO = -200, -120       # isoelectric reference, ms before R
ST_OFFSET_MS = 60                   # ST measured at J + 60 ms
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF",
         "V1", "V2", "V3", "V4", "V5", "V6"]
# III, AVR, AVL, AVF are fixed linear combinations of I and II, so the vector
# magnitude is built from the eight independent leads only.
INDEPENDENT = [0, 1, 6, 7, 8, 9, 10, 11]


def highpass(x, cutoff=0.5):
    sos = sps.butter(3, cutoff, btype="highpass", fs=FS, output="sos")
    return sps.sosfiltfilt(sos, x, axis=0)


def detect_r_peaks(beat_source):
    """Pan-Tompkins style detection on one channel. Returns peak indices."""
    sos = sps.butter(3, [5.0, 15.0], btype="bandpass", fs=FS, output="sos")
    band = sps.sosfiltfilt(sos, beat_source)
    diff = np.diff(band, prepend=band[0])
    energy = diff ** 2
    win = max(1, int(0.12 * FS))
    integ = np.convolve(energy, np.ones(win) / win, mode="same")
    if integ.max() <= 0:
        return np.array([], dtype=int)
    peaks, _ = sps.find_peaks(integ, distance=int(0.20 * FS),
                              height=0.25 * np.mean(integ[integ > 0])
                              + 0.1 * integ.max())
    return peaks


def refine_on_raw(x_vm, peaks, radius=5):
    """Move each detection onto the true vector magnitude maximum nearby."""
    out = []
    for p in peaks:
        lo, hi = max(0, p - radius), min(len(x_vm), p + radius + 1)
        if hi > lo:
            out.append(lo + int(np.argmax(x_vm[lo:hi])))
    return np.array(sorted(set(out)), dtype=int)


def median_beat(x, peaks):
    """Median beat, shape (PRE + POST + 1, n_leads). None if no usable beat."""
    n = x.shape[0]
    windows = [x[p - PRE: p + POST + 1]
               for p in peaks
               if p - PRE >= 0 and p + POST + 1 <= n]
    if not windows:
        return None, 0
    return np.median(np.stack(windows), axis=0), len(windows)


OFFSET_LIMIT_MS = 200   # widest physiological QRS, allows bundle branch block
ONSET_LIMIT_MS = 100


def _qrs_bounds(beat):
    """QRS onset and offset on the median beat. R is at index PRE.

    Found as the TROUGH of the vector magnitude on each side of R, not by
    crossing an amplitude threshold. A threshold rule was tried first and
    failed: on many beats the T wave never falls below any fraction of the R
    peak that also sits below the ST segment, so the search ran through the ST
    segment and into the T wave, and widening the search window made it worse.
    The electrical silence between the end of depolarisation and the start of
    repolarisation is a minimum of the magnitude, so a trough search finds it
    without needing a scale.

    Returns onset, offset, and a quality number: the magnitude at the J point
    as a fraction of the magnitude at R. Small is good. Large means no clear
    trough was present and the J point should be distrusted.
    """
    vm = np.sqrt((beat[:, INDEPENDENT] ** 2).sum(axis=1))
    peak = max(vm[PRE], 1e-6)

    # Onset uses a threshold, not a trough. The PR segment is quiet along its
    # whole length, so a trough search there picks an arbitrary point in flat
    # noise and drags the onset back to the search limit. That inflated QRS
    # duration to a median of 180 ms and, worse, widened the Q wave window
    # until it swallowed the P wave. Walking back to the first sample below a
    # small fraction of the R magnitude finds the true start of depolarisation.
    onset_floor = max(0, PRE - int(120 * FS / 1000))
    onset = PRE
    while onset > onset_floor and vm[onset] > 0.08 * peak:
        onset -= 1

    hi_a = min(len(vm) - 2, PRE + int(30 * FS / 1000))
    hi_b = min(len(vm) - 1, PRE + int(160 * FS / 1000))
    offset = hi_a + int(np.argmin(vm[hi_a:hi_b])) if hi_b > hi_a else PRE + 4

    if PRE - onset < 2:
        onset = max(0, PRE - 4)
    if offset - PRE < 2:
        offset = min(len(vm) - 1, PRE + 4)
    j_quality = float(vm[offset] / peak)
    return onset, offset, j_quality


def measure(beat):
    """Per lead morphology from one median beat. Returns (values, names)."""
    iso_lo = PRE + int(ISO_FROM * FS / 1000)
    iso_hi = PRE + int(ISO_TO * FS / 1000)
    iso_lo, iso_hi = max(0, iso_lo), max(1, iso_hi)
    iso = np.median(beat[iso_lo:iso_hi], axis=0)        # per lead baseline
    b = beat - iso                                       # baseline corrected

    onset, offset, j_quality = _qrs_bounds(b)
    j = offset
    st_idx = min(b.shape[0] - 1, j + int(ST_OFFSET_MS * FS / 1000))
    st_late = min(b.shape[0] - 1, st_idx + int(20 * FS / 1000))

    qrs = b[onset:offset + 1]
    st_level = b[st_idx]
    st_slope = (b[st_late] - b[st_idx]) / max(1, st_late - st_idx)

    r_amp = qrs.max(axis=0)
    s_amp = qrs.min(axis=0)
    # Q wave: the negative deflection before R within the QRS
    pre_r = b[onset:PRE + 1]
    q_amp = pre_r.min(axis=0) if pre_r.shape[0] else np.zeros(b.shape[1])
    q_dur = (pre_r < -0.02).sum(axis=0).astype(float) * (1000.0 / FS)
    q_ratio = np.abs(q_amp) / np.maximum(np.abs(r_amp), 1e-3)

    t_lo = min(b.shape[0] - 1, j + int(80 * FS / 1000))
    t_win = b[t_lo:]
    if t_win.shape[0] < 3:
        t_amp = np.zeros(b.shape[1])
    else:
        hi = t_win.max(axis=0)
        lo = t_win.min(axis=0)
        t_amp = np.where(np.abs(hi) >= np.abs(lo), hi, lo)

    qrs_dur = np.full(b.shape[1], (offset - onset) * 1000.0 / FS)

    blocks = [("st60", st_level), ("stslope", st_slope), ("q_amp", q_amp),
              ("q_dur", q_dur), ("q_ratio", q_ratio), ("r_amp", r_amp),
              ("s_amp", s_amp), ("t_amp", t_amp)]
    names = [f"{lead}_{bn}" for bn, _ in blocks for lead in LEADS]
    values = np.concatenate([v for _, v in blocks])
    # QRS duration is one global measurement, not twelve copies of one
    values = np.concatenate([values, [qrs_dur[0], j_quality]])
    names = names + ["qrs_dur", "j_point_quality"]
    return values, names, onset, offset


def record_features(x_raw):
    """Full morphology vector for one record, shape (1000, 12) in mV."""
    x = highpass(x_raw)
    vm = np.sqrt((x[:, INDEPENDENT] ** 2).sum(axis=1))
    peaks = refine_on_raw(vm, detect_r_peaks(vm))

    if len(peaks) >= 2:
        rr = np.diff(peaks) / FS
        hr = 60.0 / np.median(rr)
        rr_sd = float(np.std(rr))
    else:
        hr, rr_sd = np.nan, np.nan

    beat, n_beats = median_beat(x, peaks)
    if beat is None:
        n_lead_feats = 8 * len(LEADS) + 2
        vals = np.full(n_lead_feats, np.nan)
        _, names, _, _ = measure(np.zeros((PRE + POST + 1, len(LEADS))))
        ok = False
        onset = offset = -1
    else:
        vals, names, onset, offset = measure(beat)
        ok = True

    # frontal plane QRS axis from the net deflections in I and aVF
    if ok:
        net_i = vals[names.index("I_r_amp")] + vals[names.index("I_s_amp")]
        net_f = vals[names.index("AVF_r_amp")] + vals[names.index("AVF_s_amp")]
        axis = float(np.degrees(np.arctan2(net_f, net_i)))
    else:
        axis = np.nan

    glob = np.array([hr, rr_sd, float(n_beats), axis, float(len(peaks))])
    glob_names = ["heart_rate", "rr_sd", "n_beats_used", "qrs_axis_deg",
                  "n_peaks_detected"]
    return (np.concatenate([vals, glob]), names + glob_names, ok, beat,
            onset, offset)
