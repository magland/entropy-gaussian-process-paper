"""Electrophysiology recording (Section 5.4), filtered case: AP data band-pass filtered 300-6000 Hz (3rd-order Butterworth,
zero phase, a common spike-sorting preprocessing step), then rounded to integers at the
original step (Delta = 1 ADC unit) as a pipeline would store it.

The filtered real-valued signal is available before rounding, so its spectrum S_X can be
estimated and both formulas evaluated:
  classical  (1/4pi) int log2(2 pi e S_X)            (Delta = 1)
  approx     (1/4pi) int log2(2 pi e (S_X + 1/12))
  gauss_Y    classical formula on the spectrum of the rounded integers (Sec 3.6 recipe)
and compared with the Gaussian predictive coder and the codecs on the rounded integers.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

import analyze as A
from egp.compression import compress_benchmark

HERE = Path(__file__).parent


def main():
    chans = [int(c) for c in sys.argv[1:]] or [132, 144, 156, 188]
    X = np.load(HERE / "data" / "np_ap_100_120s.npy", mmap_mode="r")
    sos = butter(3, [300, 6000], btype="bandpass", fs=30000, output="sos")
    rows = []
    for ch in chans:
        x = sosfiltfilt(sos, np.asarray(X[:, ch - A.CH0], dtype=float))
        y = np.round(x).astype(np.int64)
        _, px = welch(x, nperseg=4096, return_onesided=False, detrend=False)
        classical = A.C + 0.5 * float(np.mean(np.log2(px)))
        approx = A.C + 0.5 * float(np.mean(np.log2(px + A.V)))
        gy, py = A.gauss_rate(y)
        bits, _ = A.gaussian_predictive(y)
        res = {r.transform + "+" + r.method: r.bits_per_sample
               for r in compress_benchmark(y, lpc_order=A.ORDER, transforms=["raw", "delta", "lpc"], methods=A.CODECS)}
        best = min(res, key=res.get)
        row = dict(channel=ch, sd=float(x.std()), band_below=float(np.mean(px < A.V)), classical=classical, approx=approx,
                   gauss_Y=gy, gpred=float(bits.mean()), codecs=res)
        rows.append(row)
        print(f"ch {ch}: sd {row['sd']:.2f}  band S_X<v {row['band_below']:.2f}  classical {classical:.3f}  approx {approx:.3f}  "
              f"gauss_Y {gy:.3f}  gpred {row['gpred']:.3f}  best {best} {res[best]:.3f}  flac {res['raw+flac-8']:.3f}", flush=True)
    json.dump(rows, open(HERE / "results" / ("filtered_" + ("all" if len(chans) > 8 else "_".join(map(str, chans))) + ".json"), "w"), indent=1)


if __name__ == "__main__":
    main()
