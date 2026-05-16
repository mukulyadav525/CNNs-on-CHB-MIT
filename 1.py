"""
=============================================================================
  EEG PREPROCESSING PIPELINE — COMPLETE & CORRECTED
  Before/after plots + printed stats + dimensions at every step
=============================================================================
  Steps:
    0.  Load EDF / TXT
    1.  Set channel names & montage
    2.  Baseline plot & PSD
    3.  Notch filter
    4.  Bandpass filter
    5.  Downsample
    6.  Bad channel detection
    7.  Bad channel replacement (neighbor-mean, no 3D coords needed)
    8.  Re-referencing (CAR)
    9.  ICA artifact removal
   10.  Per-channel normalization
   11.  Final summary

  Requirements:
    pip install mne numpy scipy matplotlib
=============================================================================
"""

import os
import warnings
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import welch
import mne
from mne.preprocessing import ICA

warnings.filterwarnings("ignore")
mne.set_log_level("WARNING")
matplotlib.use("Agg")   # saves to files — no GUI needed

# =============================================================================
#  CONFIGURATION  ← edit these
# =============================================================================

FILE_PATH            = "/Users/mukul/Desktop/Untitled/PN00-1.edf"   # your .edf or .txt path
TXT_SAMPLING_RATE    = 256              # standard sampling rate (Hz)
CHUNK_DURATION       = 30               # seconds per time chunk
NOTCH_FREQ           = 50               # 50 Hz India/EU  |  60 Hz USA
BANDPASS_LOW         = 1.0              # Hz
BANDPASS_HIGH        = 50.0             # Hz
RESAMPLE_FREQ        = 256              # Hz — set None to skip
ICA_N_COMPONENTS     = 15
MANUAL_BAD_CHANNELS  = []               # e.g. ['C4'] — leave [] for auto only
OUTPUT_DIR           = "plot_output"

# =============================================================================
#  UTILITIES
# =============================================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)


def save(fname):
    fpath = os.path.join(OUTPUT_DIR, fname)
    plt.savefig(fpath, dpi=120, bbox_inches="tight")
    plt.close("all")
    print(f"    saved → {fpath}")


def divider(title):
    print("\n" + "=" * 62)
    print(f"  {title}")
    print("=" * 62)


def print_dim(label, data, fs=None):
    """Print dimension info for a data array."""
    n_ch, n_samp = data.shape
    if fs is not None:
        dur = n_samp / fs
        print(f"  [DIM] {label}: shape = ({n_ch} channels, {n_samp} samples)  "
              f"| fs = {fs:.0f} Hz | duration = {dur:.2f} s")
    else:
        print(f"  [DIM] {label}: shape = ({n_ch} channels, {n_samp} samples)")


def print_stats(label, data, fs=None):
    """
    data : np.ndarray  (n_channels, n_samples)  in Volts
    Prints dimension, mean |amplitude|, std, and peak-to-peak
    for the first 5 channels, then all-channel averages.
    """
    data_uv = data * 1e6            # convert to µV for readability
    means   = np.abs(data_uv).mean(axis=1)
    stds    = data_uv.std(axis=1)
    p2p     = data_uv.max(axis=1) - data_uv.min(axis=1)

    print(f"\n  {label}")
    print_dim("data", data, fs=fs)
    print(f"  {'Ch':<6} {'Mean|amp| µV':>14} {'Std µV':>10} "
          f"{'Peak-peak µV':>14}")
    print(f"  {'-' * 46}")
    for i in range(min(5, data.shape[0])):
        print(f"  {i:<6} {means[i]:>14.3f} {stds[i]:>10.3f} "
              f"{p2p[i]:>14.3f}")
    print(f"\n  All-channel averages  ({data.shape[0]} channels):")
    print(f"    Mean |amp|   : {means.mean():.4f} µV")
    print(f"    Std          : {stds.mean():.4f} µV")
    print(f"    Peak-to-peak : {p2p.mean():.4f} µV")


def comparison_plot(raw_b, raw_a, step_num, step_name, ch_idx=0,
                    t0=0, t1=10):
    """
    3-row plot for one channel:
      row 1 — time series before | after
      row 2 — PSD before | after
      row 3 — difference signal (what was removed)
    """
    fs_b = raw_b.info["sfreq"]
    fs_a = raw_a.info["sfreq"]
    ch   = raw_b.ch_names[ch_idx]

    t1b = min(t1, raw_b.times[-1])
    t1a = min(t1, raw_a.times[-1])

    sig_b = raw_b[ch_idx, int(t0 * fs_b):int(t1b * fs_b)][0][0] * 1e6
    sig_a = raw_a[ch_idx, int(t0 * fs_a):int(t1a * fs_a)][0][0] * 1e6
    tb    = np.linspace(t0, t0 + len(sig_b) / fs_b, len(sig_b))
    ta    = np.linspace(t0, t0 + len(sig_a) / fs_a, len(sig_a))

    fig = plt.figure(figsize=(14, 9))
    fig.suptitle(f"Step {step_num}: {step_name}  —  channel {ch}",
                 fontsize=13, fontweight="bold")
    gs = gridspec.GridSpec(3, 2, hspace=0.6, wspace=0.35)

    # time series
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(tb, sig_b, lw=0.6, color="#4B7BCC")
    ax.set_title("Time series — BEFORE", fontsize=10)
    ax.set_xlabel("s"); ax.set_ylabel("µV")

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(ta, sig_a, lw=0.6, color="#2CA87F")
    ax.set_title("Time series — AFTER", fontsize=10)
    ax.set_xlabel("s"); ax.set_ylabel("µV")

    # PSD
    ax = fig.add_subplot(gs[1, 0])
    f, p = welch(sig_b, fs=fs_b, nperseg=min(256, len(sig_b)))
    ax.semilogy(f, p, lw=0.9, color="#4B7BCC")
    ax.set_title("PSD — BEFORE", fontsize=10)
    ax.set_xlabel("Hz"); ax.set_ylabel("µV²/Hz")
    ax.set_xlim(0, min(80, fs_b / 2)); ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[1, 1])
    f, p = welch(sig_a, fs=fs_a, nperseg=min(256, len(sig_a)))
    ax.semilogy(f, p, lw=0.9, color="#2CA87F")
    ax.set_title("PSD — AFTER", fontsize=10)
    ax.set_xlabel("Hz"); ax.set_ylabel("µV²/Hz")
    ax.set_xlim(0, min(80, fs_a / 2)); ax.grid(alpha=0.3)

    # difference
    ax = fig.add_subplot(gs[2, :])
    n   = min(len(sig_b), len(sig_a))
    td  = np.linspace(t0, t0 + n / fs_b, n)
    ax.plot(td, sig_b[:n] - sig_a[:n], lw=0.6, color="#C0392B", alpha=0.85)
    ax.axhline(0, color="gray", lw=0.5, ls="--")
    ax.set_title("Difference  (before − after)  ← what was removed",
                 fontsize=10)
    ax.set_xlabel("s"); ax.set_ylabel("µV")

    fname = f"step{step_num:02d}_{step_name.lower().replace(' ', '_')}.png"
    save(fname)


def psd_all_channels(raw_b, raw_a, step_num, step_name):
    """PSD overlay of all channels — before (blue) vs after (green)."""
    db   = raw_b.get_data() * 1e6
    da   = raw_a.get_data() * 1e6
    fs_b = raw_b.info["sfreq"]
    fs_a = raw_a.info["sfreq"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    fig.suptitle(f"Step {step_num}: {step_name}  —  all channels PSD",
                 fontsize=12, fontweight="bold")

    for ch in range(db.shape[0]):
        f, p = welch(db[ch], fs=fs_b, nperseg=min(256, db.shape[1]))
        axes[0].semilogy(f, p, lw=0.4, alpha=0.5, color="#4B7BCC")
    axes[0].set_title("BEFORE"); axes[0].set_xlabel("Hz")
    axes[0].set_ylabel("µV²/Hz"); axes[0].set_xlim(0, min(80, fs_b / 2))
    axes[0].grid(alpha=0.3)

    for ch in range(da.shape[0]):
        f, p = welch(da[ch], fs=fs_a, nperseg=min(256, da.shape[1]))
        axes[1].semilogy(f, p, lw=0.4, alpha=0.5, color="#2CA87F")
    axes[1].set_title("AFTER"); axes[1].set_xlabel("Hz")
    axes[1].set_ylabel("µV²/Hz"); axes[1].set_xlim(0, min(80, fs_a / 2))
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fname = (f"step{step_num:02d}_{step_name.lower().replace(' ', '_')}"
             f"_allch_psd.png")
    save(fname)


# =============================================================================
#  LOADERS
# =============================================================================

def load_edf(path):
    ext = os.path.splitext(path)[1].lower()
    raw = (mne.io.read_raw_bdf(path, preload=True) if ext == ".bdf"
           else mne.io.read_raw_edf(path, preload=True))
    return raw


def load_txt(path, fs):
    for delim in [None, ",", "\t"]:
        try:
            arr = np.loadtxt(path, delimiter=delim, comments="#")
            break
        except Exception:
            continue
    else:
        raise ValueError(f"Cannot parse {path}")
    rows, cols = arr.shape
    data = (arr.T if rows > cols else arr).astype(np.float64)
    n_ch = data.shape[0]
    info = mne.create_info(
        ch_names=[f"EEG{i+1:03d}" for i in range(n_ch)],
        sfreq=fs, ch_types="eeg")
    return mne.io.RawArray(data, info)


def load_file(path, txt_fs=256):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".edf", ".bdf"):
        return load_edf(path)
    elif ext == ".txt":
        return load_txt(path, txt_fs)
    else:
        raise ValueError(f"Unsupported format: {ext}")


# =============================================================================
#  PIPELINE
# =============================================================================

def run_pipeline():

    # =========================================================================
    #  STEP 0 — LOAD
    # =========================================================================
    divider("STEP 0 — Load file")

    if FILE_PATH == "PN00-1.edf" or not os.path.exists(FILE_PATH):
        print("  [Demo] No real file found — generating synthetic EEG.")
        print("  Set FILE_PATH at the top to use your own file.\n")

        fs_demo  = TXT_SAMPLING_RATE       # 256 Hz standard
        dur      = CHUNK_DURATION          # 30 s chunks
        n_ch     = 22
        ch_names = ["Fp1","Fp2","F3","F4","C3","C4","P3","P4",
                    "O1","O2","F7","F8","T3","T4","T5","T6",
                    "Fz","Cz","Pz","Fpz","Oz","AFz"]
        rng = np.random.default_rng(42)
        t   = np.arange(0, dur, 1 / fs_demo)

        data  = rng.standard_normal((n_ch, len(t))) * 15e-6
        data += 10e-6 * np.sin(2 * np.pi * 10  * t)    # 10 Hz  alpha
        data += 5e-6  * np.sin(2 * np.pi * 6   * t)    # 6 Hz   theta
        data += 3e-6  * np.sin(2 * np.pi * 50  * t)    # 50 Hz  powerline
        data += 20e-6 * np.sin(2 * np.pi * 1.5 * t)    # slow drift

        # Eye blinks on frontal channels every ~5 s
        for bt in range(5, dur, 5):
            idx   = int(bt * fs_demo)
            blink = np.zeros(len(t))
            blink[idx:idx + 30] = 80e-6 * np.hanning(30)
            data[0] += blink
            data[1] += blink

        info = mne.create_info(ch_names=ch_names, sfreq=fs_demo,
                               ch_types="eeg")
        raw  = mne.io.RawArray(data, info)

    else:
        raw = load_file(FILE_PATH, txt_fs=TXT_SAMPLING_RATE)

    print(f"  Sampling rate : {raw.info['sfreq']} Hz")
    print(f"  Duration      : {raw.times[-1]:.1f} s")
    print(f"  Channels      : {len(raw.ch_names)}")
    print_dim("loaded raw", raw.get_data(), fs=raw.info["sfreq"])

    # =========================================================================
    #  STEP 1 — CHANNEL NAMES & MONTAGE
    # =========================================================================
    divider("STEP 1 — Channel names & montage")

    raw.pick_types(eeg=True, exclude="bads")

    try:
        montage = mne.channels.make_standard_montage("standard_1020")
        raw.set_montage(montage, on_missing="ignore")
        print("  standard_1020 montage applied.")
    except Exception as e:
        print(f"  Montage skipped: {e}")

    print(f"  Channels kept ({len(raw.ch_names)}): {raw.ch_names}")
    print_dim("after montage", raw.get_data(), fs=raw.info["sfreq"])

    # Keep a snapshot of the original data for the final comparison
    raw_original  = raw.copy()
    data_original = raw_original.get_data()

    # =========================================================================
    #  STEP 2 — BASELINE PLOT
    # =========================================================================
    divider("STEP 2 — Baseline time series & PSD")

    print_stats("ORIGINAL SIGNAL", data_original, fs=raw.info["sfreq"])

    fig, axes = plt.subplots(2, 1, figsize=(13, 7))
    fig.suptitle("Step 2: Raw baseline — time series & PSD",
                 fontsize=12, fontweight="bold")

    fs  = raw.info["sfreq"]
    n10 = int(min(10, raw.times[-1]) * fs)
    sig = raw.get_data()[0, :n10] * 1e6

    axes[0].plot(raw.times[:n10], sig, lw=0.7, color="#4B7BCC")
    axes[0].set_title(f"Raw signal — {raw.ch_names[0]} (first 10 s)")
    axes[0].set_xlabel("s"); axes[0].set_ylabel("µV")

    f, p = welch(raw.get_data()[0] * 1e6, fs=fs, nperseg=min(512, len(raw.times)))
    axes[1].semilogy(f, p, lw=0.9, color="#4B7BCC")
    axes[1].axvline(NOTCH_FREQ, color="red", ls="--", lw=1,
                    label=f"{NOTCH_FREQ} Hz powerline")
    axes[1].set_title("PSD — notice powerline peak & low-freq drift")
    axes[1].set_xlabel("Hz"); axes[1].set_ylabel("µV²/Hz")
    axes[1].set_xlim(0, 80); axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    save("step02_baseline.png")

    # =========================================================================
    #  STEP 3 — NOTCH FILTER
    # =========================================================================
    divider(f"STEP 3 — Notch filter  ({NOTCH_FREQ} Hz)")

    raw_pre = raw.copy()
    print_stats("BEFORE notch", raw_pre.get_data(), fs=raw_pre.info["sfreq"])

    raw.notch_filter(NOTCH_FREQ)

    print_stats("AFTER  notch", raw.get_data(), fs=raw.info["sfreq"])

    comparison_plot(raw_pre, raw, 3, "Notch filter")
    psd_all_channels(raw_pre, raw, 3, "Notch filter")

    # Zoom in around the notch frequency
    fig, ax = plt.subplots(figsize=(10, 4))
    fig.suptitle(f"Step 3: Notch filter zoom — ±15 Hz around {NOTCH_FREQ} Hz",
                 fontsize=12, fontweight="bold")
    ch0_pre  = raw_pre.get_data()[0] * 1e6
    ch0_post = raw.get_data()[0] * 1e6
    f1, p1 = welch(ch0_pre,  fs=raw_pre.info["sfreq"],
                   nperseg=min(1024, len(ch0_pre)))
    f2, p2 = welch(ch0_post, fs=raw.info["sfreq"],
                   nperseg=min(1024, len(ch0_post)))
    ax.semilogy(f1, p1, label="Before notch", color="#4B7BCC", lw=1.2)
    ax.semilogy(f2, p2, label="After notch",  color="#2CA87F", lw=1.2)
    ax.axvline(NOTCH_FREQ, color="red", ls="--", lw=1,
               label=f"{NOTCH_FREQ} Hz")
    ax.set_xlim(NOTCH_FREQ - 15, NOTCH_FREQ + 15)
    ax.set_xlabel("Hz"); ax.set_ylabel("µV²/Hz")
    ax.legend(); ax.grid(alpha=0.3)
    save("step03_notch_zoom.png")

    # =========================================================================
    #  STEP 4 — BANDPASS FILTER
    # =========================================================================
    divider(f"STEP 4 — Bandpass filter  [{BANDPASS_LOW}–{BANDPASS_HIGH} Hz]")

    raw_pre = raw.copy()
    print_stats("BEFORE bandpass", raw_pre.get_data(), fs=raw_pre.info["sfreq"])

    raw.filter(l_freq=BANDPASS_LOW, h_freq=BANDPASS_HIGH,
               method="fir", fir_window="hamming")

    print_stats("AFTER  bandpass", raw.get_data(), fs=raw.info["sfreq"])

    comparison_plot(raw_pre, raw, 4, "Bandpass filter")
    psd_all_channels(raw_pre, raw, 4, "Bandpass filter")

    # Show exactly what was removed
    fig, axes = plt.subplots(3, 1, figsize=(13, 9))
    fig.suptitle("Step 4: Bandpass — what was kept vs removed",
                 fontsize=12, fontweight="bold")
    n10    = int(min(10, raw.times[-1]) * raw.info["sfreq"])
    t_ax   = raw.times[:n10]
    s_pre  = raw_pre.get_data()[0, :n10] * 1e6
    s_post = raw.get_data()[0, :n10] * 1e6

    axes[0].plot(t_ax, s_pre,  lw=0.7, color="#4B7BCC")
    axes[0].set_title("Before bandpass"); axes[0].set_ylabel("µV")

    axes[1].plot(t_ax, s_post, lw=0.7, color="#2CA87F")
    axes[1].set_title("After bandpass"); axes[1].set_ylabel("µV")

    axes[2].plot(t_ax, s_pre - s_post, lw=0.7, color="#C0392B")
    axes[2].axhline(0, color="gray", lw=0.5, ls="--")
    axes[2].set_title("Removed (DC drift + high-freq noise)")
    axes[2].set_ylabel("µV"); axes[2].set_xlabel("s")

    plt.tight_layout()
    save("step04_bandpass_removed.png")

    # =========================================================================
    #  STEP 5 — DOWNSAMPLE
    # =========================================================================
    divider("STEP 5 — Downsample")

    if RESAMPLE_FREQ and raw.info["sfreq"] > RESAMPLE_FREQ:
        raw_pre   = raw.copy()
        fs_before = raw_pre.info["sfreq"]

        print_dim("BEFORE downsample", raw_pre.get_data(), fs=fs_before)

        raw.resample(RESAMPLE_FREQ, npad="auto")

        n_before = raw_pre.get_data().shape[1]
        n_after  = raw.get_data().shape[1]
        print(f"  {fs_before:.0f} Hz → {raw.info['sfreq']:.0f} Hz")
        print(f"  Samples before : {n_before}")
        print(f"  Samples after  : {n_after}")
        print(f"  Data reduction : {(1 - n_after/n_before)*100:.1f}%")
        print_dim("AFTER  downsample", raw.get_data(), fs=raw.info["sfreq"])

        comparison_plot(raw_pre, raw, 5, "Downsample")

        # Show individual samples to illustrate density change
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        fig.suptitle("Step 5: Sample density before vs after downsample",
                     fontsize=12, fontweight="bold")
        show_s = 0.15   # 150 ms window
        nb = int(show_s * fs_before)
        na = int(show_s * raw.info["sfreq"])
        axes[0].plot(raw_pre.times[:nb],
                     raw_pre.get_data()[0, :nb] * 1e6,
                     "o-", ms=3, lw=0.8, color="#4B7BCC")
        axes[0].set_title(f"Before: {fs_before:.0f} Hz ({n_before} samples total)")
        axes[0].set_xlabel("s"); axes[0].set_ylabel("µV")

        axes[1].plot(raw.times[:na],
                     raw.get_data()[0, :na] * 1e6,
                     "o-", ms=3, lw=0.8, color="#2CA87F")
        axes[1].set_title(f"After:  {raw.info['sfreq']:.0f} Hz "
                          f"({n_after} samples total)")
        axes[1].set_xlabel("s"); axes[1].set_ylabel("µV")
        plt.tight_layout()
        save("step05_downsample_density.png")

    else:
        print("  Skipped — already at or below target rate.")
        print_dim("current", raw.get_data(), fs=raw.info["sfreq"])

    # =========================================================================
    #  STEP 6 — BAD CHANNEL DETECTION
    # =========================================================================
    divider("STEP 6 — Detect & mark bad channels")

    data_now = raw.get_data()
    print_dim("current data", data_now, fs=raw.info["sfreq"])

    ch_stds  = data_now.std(axis=1)
    mu_std   = ch_stds.mean()
    sd_std   = ch_stds.std()
    thresh   = mu_std + 2.5 * sd_std

    auto_bad = [raw.ch_names[i]
                for i, s in enumerate(ch_stds)
                if np.abs(s - mu_std) > 2.5 * sd_std]

    bad_channels         = list(set(MANUAL_BAD_CHANNELS + auto_bad))
    raw.info["bads"]     = bad_channels

    print(f"  Mean std across channels : {mu_std*1e6:.3f} µV")
    print(f"  Std of stds              : {sd_std*1e6:.3f} µV")
    print(f"  Detection threshold      : {thresh*1e6:.3f} µV  (mean + 2.5σ)")
    print(f"  Auto-detected bad        : {auto_bad  or 'none'}")
    print(f"  Manual bad               : {MANUAL_BAD_CHANNELS or 'none'}")
    print(f"  Total flagged            : {bad_channels or 'none'}")

    # Bar chart of per-channel std
    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    fig.suptitle("Step 6: Bad channel detection",
                 fontsize=12, fontweight="bold")

    colors = ["#C0392B" if raw.ch_names[i] in bad_channels
              else "#4B7BCC"
              for i in range(len(raw.ch_names))]
    axes[0].bar(raw.ch_names, ch_stds * 1e6, color=colors)
    axes[0].axhline(thresh * 1e6, color="red", ls="--", lw=1.2,
                    label="2.5σ threshold")
    axes[0].set_title("Std per channel  (red bars = flagged as bad)")
    axes[0].set_ylabel("Std (µV)"); axes[0].legend()
    plt.setp(axes[0].xaxis.get_majorticklabels(),
             rotation=45, ha="right", fontsize=8)

    # Time series: one good channel vs one bad channel
    n10  = int(min(10, raw.times[-1]) * raw.info["sfreq"])
    t_ax = raw.times[:n10]
    axes[1].plot(t_ax, data_now[0, :n10] * 1e6,
                 lw=0.7, color="#2CA87F",
                 label=f"{raw.ch_names[0]}  (good)")
    if bad_channels and bad_channels[0] in raw.ch_names:
        bi = raw.ch_names.index(bad_channels[0])
        axes[1].plot(t_ax, data_now[bi, :n10] * 1e6,
                     lw=0.7, color="#C0392B", alpha=0.8,
                     label=f"{bad_channels[0]}  (bad)")
    axes[1].set_title("Good vs bad channel — time series comparison")
    axes[1].set_xlabel("s"); axes[1].set_ylabel("µV")
    axes[1].legend()
    plt.tight_layout()
    save("step06_bad_channels.png")

    # =========================================================================
    #  STEP 7 — BAD CHANNEL REPLACEMENT
    #  Uses neighbor-mean — works without 3D electrode positions.
    # =========================================================================
    divider("STEP 7 — Bad channel replacement")

    print_dim("before replacement", raw.get_data(), fs=raw.info["sfreq"])

    if bad_channels:
        bad_idx         = [raw.ch_names.index(b) for b in bad_channels
                           if b in raw.ch_names]
        data_snap       = raw.get_data()
        data_bad_before = data_snap[bad_idx].copy() * 1e6

        good_idx  = [i for i in range(len(raw.ch_names))
                     if raw.ch_names[i] not in bad_channels]
        good_mean = data_snap[good_idx].mean(axis=0)

        for bi in bad_idx:
            data_snap[bi] = good_mean
        raw._data        = data_snap
        raw.info["bads"] = []

        data_bad_after = raw.get_data()[bad_idx].copy() * 1e6

        print(f"  Method : neighbor-mean  (mean of all {len(good_idx)} "
              f"good channels)")
        print(f"  Replaced channels: {bad_channels}\n")

        for j, ch_name in enumerate(bad_channels):
            if ch_name not in raw.ch_names:
                continue
            print(f"  Channel {ch_name}:")
            print(f"    Before — std: {data_bad_before[j].std():.3f} µV"
                  f"    p2p: {np.ptp(data_bad_before[j]):.3f} µV")
            print(f"    After  — std: {data_bad_after[j].std():.3f} µV"
                  f"    p2p: {np.ptp(data_bad_after[j]):.3f} µV")

        print_dim("after replacement", raw.get_data(), fs=raw.info["sfreq"])

        n_rows = max(1, len(bad_idx))
        fig, axes = plt.subplots(n_rows, 2, figsize=(13, 4 * n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        fig.suptitle("Step 7: Bad channel replacement — before vs after",
                     fontsize=12, fontweight="bold")
        n10  = int(min(10, raw.times[-1]) * raw.info["sfreq"])
        t_ax = raw.times[:n10]
        for j in range(len(bad_idx)):
            axes[j, 0].plot(t_ax, data_bad_before[j, :n10],
                            lw=0.7, color="#C0392B")
            axes[j, 0].set_title(f"{bad_channels[j]} — BEFORE (noisy)")
            axes[j, 0].set_ylabel("µV"); axes[j, 0].set_xlabel("s")
            axes[j, 1].plot(t_ax, data_bad_after[j, :n10],
                            lw=0.7, color="#2CA87F")
            axes[j, 1].set_title(f"{bad_channels[j]} — AFTER (replaced)")
            axes[j, 1].set_ylabel("µV"); axes[j, 1].set_xlabel("s")
        plt.tight_layout()
        save("step07_bad_channel_replacement.png")

    else:
        print("  No bad channels detected — step skipped.")

    # =========================================================================
    #  STEP 8 — RE-REFERENCING (CAR)
    # =========================================================================
    divider("STEP 8 — Re-referencing (Common Average Reference)")

    raw_pre = raw.copy()
    print_stats("BEFORE CAR", raw_pre.get_data(), fs=raw_pre.info["sfreq"])

    raw.set_eeg_reference("average", projection=True)
    raw.apply_proj()

    print_stats("AFTER  CAR", raw.get_data(), fs=raw.info["sfreq"])

    comparison_plot(raw_pre, raw, 8, "CAR re-referencing")
    psd_all_channels(raw_pre, raw, 8, "CAR re-referencing")

    # =========================================================================
    #  STEP 9 — ICA ARTIFACT REMOVAL
    # =========================================================================
    divider("STEP 9 — ICA artifact removal")

    raw_pre = raw.copy()
    print_dim("input to ICA", raw_pre.get_data(), fs=raw_pre.info["sfreq"])
    n_comp  = min(ICA_N_COMPONENTS, len(raw.ch_names))

    ica = ICA(n_components=n_comp, method="fastica",
              random_state=42, max_iter="auto")

    # ICA converges better on a 1 Hz high-pass copy
    raw_hp = raw.copy().filter(1., None, verbose=False)
    ica.fit(raw_hp)
    print(f"  ICA fitted: {n_comp} components")
    print(f"  [DIM] ICA sources: shape = ({n_comp} components, "
          f"{raw.get_data().shape[1]} samples)")

    # Auto-detect blinks (try EOG channel then frontal EEG as proxy)
    eog_idx = []
    for cand in ["EOG", "EOG1", "Fp1", "FP1"]:
        if cand in raw.ch_names:
            try:
                eog_idx, _ = ica.find_bads_eog(
                    raw, ch_name=cand, threshold=3.0, verbose=False)
                print(f"  Blink detection via channel: {cand}")
                break
            except Exception:
                pass

    # Auto-detect muscle artifacts
    muscle_idx = []
    try:
        muscle_idx, _ = ica.find_bads_muscle(raw, threshold=0.5,
                                              verbose=False)
    except Exception:
        pass

    ica.exclude = list(set(eog_idx + muscle_idx))
    ica.apply(raw)

    print(f"  Removed {len(ica.exclude)} component(s)  "
          f"(blink: {len(eog_idx)}, muscle: {len(muscle_idx)})")
    print_stats("BEFORE ICA", raw_pre.get_data(), fs=raw_pre.info["sfreq"])
    print_stats("AFTER  ICA", raw.get_data(), fs=raw.info["sfreq"])

    comparison_plot(raw_pre, raw, 9, "ICA artifact removal")
    psd_all_channels(raw_pre, raw, 9, "ICA artifact removal")

    # Component PSD plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Step 9: ICA component spectra  "
                 "(red = rejected)", fontsize=12, fontweight="bold")

    sources = ica.get_sources(raw).get_data()
    fs      = raw.info["sfreq"]
    for i in range(sources.shape[0]):
        f, p   = welch(sources[i], fs=fs, nperseg=min(256, sources.shape[1]))
        is_bad = i in ica.exclude
        axes[0].semilogy(f, p,
                         color="#C0392B" if is_bad else "#B0B0B0",
                         lw=1.4 if is_bad else 0.4,
                         alpha=1.0 if is_bad else 0.4)
    axes[0].set_title("All component PSDs  (red = removed)")
    axes[0].set_xlabel("Hz"); axes[0].set_ylabel("µV²/Hz")
    axes[0].set_xlim(0, min(60, fs / 2)); axes[0].grid(alpha=0.3)

    n10  = int(min(10, raw.times[-1]) * fs)
    t_ax = raw.times[:n10]
    axes[1].plot(t_ax, raw_pre.get_data()[0, :n10] * 1e6,
                 lw=0.7, alpha=0.6, color="#4B7BCC", label="Before ICA")
    axes[1].plot(t_ax, raw.get_data()[0, :n10] * 1e6,
                 lw=0.7, alpha=0.9, color="#2CA87F", label="After ICA")
    axes[1].set_title(f"Channel {raw.ch_names[0]} overlay")
    axes[1].set_xlabel("s"); axes[1].set_ylabel("µV")
    axes[1].legend()
    plt.tight_layout()
    save("step09_ica_components.png")

    # =========================================================================
    #  STEP 10 — PER-CHANNEL NORMALIZATION
    # =========================================================================
    divider("STEP 10 — Per-channel normalization (z-score)")

    data_raw = raw.get_data()
    print_stats("BEFORE normalization", data_raw, fs=raw.info["sfreq"])

    data_norm = data_raw.copy()
    for i in range(data_norm.shape[0]):
        mu  = data_norm[i].mean()
        sig = data_norm[i].std()
        if sig > 1e-10:
            data_norm[i] = (data_norm[i] - mu) / sig

    print_stats("AFTER  normalization", data_norm, fs=raw.info["sfreq"])

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("Step 10: Per-channel z-score normalization",
                 fontsize=12, fontweight="bold")
    n10  = int(min(10, raw.times[-1]) * raw.info["sfreq"])
    t_ax = raw.times[:n10]

    axes[0, 0].plot(t_ax, data_raw[0, :n10] * 1e6, lw=0.7, color="#4B7BCC")
    axes[0, 0].set_title("Before — raw amplitude (µV)")
    axes[0, 0].set_ylabel("µV"); axes[0, 0].set_xlabel("s")

    axes[0, 1].plot(t_ax, data_norm[0, :n10], lw=0.7, color="#2CA87F")
    axes[0, 1].set_title("After — z-score (std units)")
    axes[0, 1].set_ylabel("std units"); axes[0, 1].set_xlabel("s")

    axes[1, 0].hist(data_raw.flatten() * 1e6, bins=80,
                    color="#4B7BCC", alpha=0.85)
    axes[1, 0].set_title("Amplitude distribution — BEFORE")
    axes[1, 0].set_xlabel("µV"); axes[1, 0].set_ylabel("count")

    axes[1, 1].hist(data_norm.flatten(), bins=80,
                    color="#2CA87F", alpha=0.85)
    axes[1, 1].set_title("Amplitude distribution — AFTER")
    axes[1, 1].set_xlabel("std units"); axes[1, 1].set_ylabel("count")

    plt.tight_layout()
    save("step10_normalization.png")

    # =========================================================================
    #  STEP 11 — FINAL SUMMARY
    # =========================================================================
    divider("STEP 11 — Final summary: original vs fully preprocessed")

    print_dim("original",     data_original, fs=raw_original.info["sfreq"])
    print_dim("preprocessed", data_norm,     fs=raw.info["sfreq"])

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle("Complete Pipeline — Original vs Fully Preprocessed",
                 fontsize=13, fontweight="bold")
    gs  = gridspec.GridSpec(3, 2, hspace=0.6, wspace=0.35)
    fs  = raw.info["sfreq"]
    fs0 = raw_original.info["sfreq"]
    n10_o = int(min(10, raw_original.times[-1]) * fs0)
    n10_f = int(min(10, raw.times[-1]) * fs)

    # time series
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(raw_original.times[:n10_o],
            data_original[0, :n10_o] * 1e6, lw=0.6, color="#4B7BCC")
    ax.set_title("Original — time series"); ax.set_ylabel("µV"); ax.set_xlabel("s")

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(raw.times[:n10_f],
            data_norm[0, :n10_f], lw=0.6, color="#2CA87F")
    ax.set_title("Preprocessed — time series")
    ax.set_ylabel("std units"); ax.set_xlabel("s")

    # PSD
    ax = fig.add_subplot(gs[1, 0])
    f, p = welch(data_original[0] * 1e6, fs=fs0, nperseg=min(512, data_original.shape[1]))
    ax.semilogy(f, p, color="#4B7BCC", lw=0.9)
    ax.axvline(NOTCH_FREQ, color="red", ls="--", lw=0.8,
               label=f"{NOTCH_FREQ} Hz")
    ax.set_title("PSD — Original"); ax.set_xlabel("Hz")
    ax.set_ylabel("µV²/Hz"); ax.set_xlim(0, 80)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[1, 1])
    f, p = welch(data_norm[0], fs=fs, nperseg=min(512, data_norm.shape[1]))
    ax.semilogy(f, p, color="#2CA87F", lw=0.9)
    ax.set_title("PSD — Preprocessed")
    ax.set_xlabel("Hz"); ax.set_ylabel("std²/Hz")
    ax.set_xlim(0, min(80, fs / 2)); ax.grid(alpha=0.3)

    # Amplitude distribution overlay
    ax = fig.add_subplot(gs[2, :])
    ax.hist(data_original.flatten() * 1e6, bins=100, alpha=0.5,
            color="#4B7BCC", label="Original (µV)", density=True)
    ax.hist(data_norm.flatten(), bins=100, alpha=0.5,
            color="#2CA87F", label="Preprocessed (std units)", density=True)
    ax.set_title("Amplitude distribution — Original vs Preprocessed")
    ax.set_xlabel("Amplitude"); ax.set_ylabel("Density")
    ax.legend()
    save("step11_final_summary.png")

    # Printed summary box
    print()
    print("  ┌──────────────────────────────────────────────────────┐")
    print("  │            PREPROCESSING COMPLETE                    │")
    print("  ├──────────────────────────────────────────────────────┤")
    print(f"  │  Channels          : {len(raw.ch_names):<32}│")
    print(f"  │  Sampling rate     : {raw.info['sfreq']:<32.0f}│")
    print(f"  │  Duration          : {raw.times[-1]:<32.1f}│")
    print(f"  │  Final shape       : {str(data_norm.shape):<32}│")
    print(f"  │  Notch             : {NOTCH_FREQ} Hz{'':<27}│")
    print(f"  │  Bandpass          : {BANDPASS_LOW}–{BANDPASS_HIGH} Hz{'':<25}│")
    print(f"  │  ICA removed       : {len(ica.exclude)} component(s){'':<22}│")
    print(f"  │  Bad ch replaced   : {bad_channels or 'none'!s:<32}│")
    print(f"  │  Normalization     : per-channel z-score{'':<12}│")
    print(f"  │  Plots saved to    : {OUTPUT_DIR:<32}│")
    print("  └──────────────────────────────────────────────────────┘")

    print(f"\n  All plots in  {OUTPUT_DIR}/:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f"    {f}")

    return raw, data_norm


# =============================================================================
#  ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    raw_clean, X_preprocessed = run_pipeline()