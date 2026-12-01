"""Electrophysiology recording (Section 5.4): Gaussian-model rate vs compression, raw AP band.

Data: data/np_ap_100_120s.npy from fetch.py (DANDI 001290, macaque V1, int16, 30 kHz,
Delta = 1 ADC unit = 2.34 uV). Per channel:

  gauss_rate   Gaussian-model rate: classical formula on the Welch spectrum of the
               integer stream, no floor added (Sec 3.6 recipe); the rate of a Gaussian
               process with the data's spectrum, quantized at the data's step
  win_*        the same in 1 s windows (nonstationarity)
  gpred        ideal code length of an arithmetic coder driven by a Gaussian
               linear predictor (order 32, fitted on the first half, scored on the
               second half): -log2 P(y_t | past) with the Gaussian cell probability
  gpred_spike  the same restricted to +-1 ms around threshold crossings; and outside
  codecs       FLAC-8, LPC(32)+ANS, delta+ANS, zstd-19, lzma-9 on the full stream
  band_below   fraction of the band where S_Y < 2v (that is, S_X < v, v = 1/12)

Usage: python analyze.py [channels...]   (default: four channels)
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import welch
from scipy.special import log_ndtr

from egp.compression import compress_benchmark

HERE = Path(__file__).parent
STREAM = os.environ.get("STREAM", "ap")
RATE = 30000 if STREAM == "ap" else 2500
DATA = "np_ap_100_120s.npy" if STREAM == "ap" else "np_lf_0_599s.npy"
WIN_SEC = 1.0 if STREAM == "ap" else 10.0
C = 0.5 * math.log2(2 * math.pi * math.e)
V = 1 / 12
ORDER = 32
CH0 = 128  # first channel in the saved block
CODECS = ["flac-8", "ans", "zstd-19", "lzma-9"]
if os.environ.get("FAST"):
    CODECS = ["flac-8", "ans"]


def gauss_rate(y, nperseg=4096):
    yf = y.astype(float)
    _, p = welch(yf - yf.mean(), nperseg=nperseg, return_onesided=False, detrend=False)
    return C + 0.5 * float(np.mean(np.log2(p))), p


def windowed(y, sec=None):
    sec = sec or WIN_SEC
    w = int(sec * RATE)
    return np.array([gauss_rate(y[i:i + w], 1024)[0] for i in range(0, y.size - w + 1, w)])


def log_cell(lo, hi):
    """log P(lo < Z < hi) for standard normal Z, stable in both tails."""
    a = log_ndtr(hi)
    b = log_ndtr(lo)
    upper = a + np.log1p(-np.exp(np.minimum(b - a, -1e-300)))
    # mirror for the upper tail
    a2 = log_ndtr(-lo)
    b2 = log_ndtr(-hi)
    lower = a2 + np.log1p(-np.exp(np.minimum(b2 - a2, -1e-300)))
    return np.where(lo > 0, lower, upper)


def gaussian_predictive(y):
    y = y.astype(float)
    m = y.size // 2
    fit = y[:m] - y[:m].mean()
    r = np.array([np.dot(fit[: m - k], fit[k:]) / m for k in range(ORDER + 1)])
    a = solve_toeplitz(r[:ORDER], r[1:ORDER + 1])
    s2 = r[0] - np.dot(a, r[1:ORDER + 1])
    mu = y[:m].mean()
    z = y - mu
    # yhat_t = sum_k a_k z_{t-k}
    pred = np.zeros_like(z)
    for k in range(1, ORDER + 1):
        pred[k:] += a[k - 1] * z[:-k]
    test = slice(m, y.size)
    s = math.sqrt(s2)
    e = z[test] - pred[test]
    bits = -log_cell((e - 0.5) / s, (e + 0.5) / s) / math.log(2)
    return bits, s


def spike_mask(y, thr=5.0, half=30):
    x = y.astype(float) - np.median(y)
    mad = np.median(np.abs(x)) / 0.6745
    idx = np.flatnonzero((x[1:] < -thr * mad) & (x[:-1] >= -thr * mad)) + 1
    mask = np.zeros(y.size, bool)
    for i in idx:
        mask[max(0, i - half): i + half] = True
    return mask, idx.size


def main():
    chans = [int(c) for c in sys.argv[1:]] or [132, 144, 156, 188]
    X = np.load(HERE / "data" / DATA, mmap_mode="r")
    rows = []
    for ch in chans:
        y = np.asarray(X[:, ch - CH0], dtype=np.int64)
        g, p = gauss_rate(y)
        win = windowed(y)
        bits, s = gaussian_predictive(y)
        mask, nsp = spike_mask(y)
        mtest = mask[y.size // 2:]
        res = {r.transform + "+" + r.method: r.bits_per_sample
               for r in compress_benchmark(y, lpc_order=ORDER, transforms=["raw", "delta", "lpc"], methods=CODECS)}
        row = dict(channel=ch, sd=float(y.std()), spikes_per_s=nsp / (y.size / RATE),
                   band_below=float(np.mean(p < 2 * V)), gauss_rate=g,
                   win_mean=float(win.mean()), win_sd=float(win.std()), win_min=float(win.min()), win_max=float(win.max()),
                   gpred=float(bits.mean()), pred_sd=s,
                   gpred_spike=float(bits[mtest].mean()) if mtest.any() else None,
                   gpred_rest=float(bits[~mtest].mean()), spike_frac=float(mtest.mean()),
                   codecs=res)
        rows.append(row)
        best = min(res, key=res.get)
        print(f"ch {ch}: sd {row['sd']:.2f}  spikes/s {row['spikes_per_s']:.1f}  band<v {row['band_below']:.2f}  "
              f"gauss {g:.3f}  win {row['win_mean']:.3f}+/-{row['win_sd']:.3f} [{row['win_min']:.3f},{row['win_max']:.3f}]  "
              f"gpred {row['gpred']:.3f} (spike {row['gpred_spike'] or float('nan'):.2f} on {100 * row['spike_frac']:.2f}%, rest {row['gpred_rest']:.3f})  "
              f"best {best} {res[best]:.3f}  flac {res.get('raw+flac-8', float('nan')):.3f}", flush=True)
    out = HERE / "results" / (f"analyze_{STREAM}_" + ("all" if len(chans) > 8 else "_".join(map(str, chans))) + ".json")
    json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
