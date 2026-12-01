"""Sensitivity to the spectral estimate (Section 3.6): the approximation from a Welch estimate.

For each process, step, data length n and Welch segment length, simulate R
realizations and compute the approximation from three plug-in spectra:

  X    Welch on the continuous X (idealized: the unquantized signal is seen)
  Y    Welch on Delta*Y with NO floor added: (1/4pi) int log2(2 pi e S_Y / Delta^2).
       The practical case: measured data are already quantized, and the
       quantization error itself contributes roughly Delta^2/12 to S_Y.
  Y+v  Welch on Delta*Y with the floor added again (double counting).

Reports bias and spread (mbit) against the approximation from the true S.
Section 3.6 quotes the 1024-sample segments at delta = sigma/4.

    python welch_sensitivity.py     # writes results/welch_sensitivity.json (several minutes)
"""
import json
import math
import time

import numpy as np
from scipy.signal import lfilter, welch

import egp
from common import RESULTS_DIR

PROCESSES = {
    "ma8": lambda: egp.from_preset("ma", taps=8),
    "ar1_0.9": lambda: egp.from_preset("ar1", rho=0.9, taps=64),
    "gauss1": lambda: egp.from_preset("gaussian", tau=1.0, taps=9),
    "lowpass0.2": lambda: egp.from_preset("lowpass", cutoff=0.2, fs=1.0, taps=33),
}
DELTAS = [0.25, 1.0]
NS = [10_000, 100_000, 1_000_000]
NPERSEG = [64, 256, 1024]
R = 16
C = 0.5 * math.log2(2 * math.pi * math.e)


def approx_from_psd(p, delta, add_floor):
    s = p + (delta**2 / 12.0 if add_floor else 0.0)
    return C + 0.5 * float(np.mean(np.log2(s))) - math.log2(delta)


def main():
    rng = np.random.default_rng(1)
    out = []
    for name, build in PROCESSES.items():
        spec = build()
        h = spec.taps
        truth = {d: egp.entropy_rate_approx(h, d) for d in DELTAS}
        for n in NS:
            t0 = time.time()
            vals = {}  # (delta, nperseg, variant) -> list
            for _ in range(R):
                w = rng.standard_normal(n + h.size)
                x = lfilter(h, [1.0], w)[h.size:]
                for nps in NPERSEG:
                    _, px = welch(x, nperseg=nps, return_onesided=False)
                    for d in DELTAS:
                        vals.setdefault((d, nps, "X"), []).append(approx_from_psd(px, d, True))
                for d in DELTAS:
                    yq = d * np.round(x / d)
                    for nps in NPERSEG:
                        _, py = welch(yq, nperseg=nps, return_onesided=False)
                        vals.setdefault((d, nps, "Y"), []).append(approx_from_psd(py, d, False))
                        vals.setdefault((d, nps, "Y+v"), []).append(approx_from_psd(py, d, True))
            for (d, nps, var), v in vals.items():
                v = np.array(v)
                out.append(dict(process=name, delta=d, n=n, nperseg=nps, variant=var,
                                truth=truth[d], bias_mbit=1000 * (v.mean() - truth[d]),
                                sd_mbit=1000 * v.std(ddof=1)))
            print(f"{name} n={n} ({time.time() - t0:.0f}s)", flush=True)
    with open(RESULTS_DIR / "welch_sensitivity.json", "w") as f:
        json.dump(out, f, indent=1)
    # compact table
    print(f"\n{'process':11}{'D':>5}{'n':>9}{'seg':>6} | " + " | ".join(f"{v:>14}" for v in ["X", "Y", "Y+v"]))
    key = {(r["process"], r["delta"], r["n"], r["nperseg"], r["variant"]): r for r in out}
    for name in PROCESSES:
        for d in DELTAS:
            for n in NS:
                for nps in NPERSEG:
                    cells = []
                    for var in ["X", "Y", "Y+v"]:
                        r = key[(name, d, n, nps, var)]
                        cells.append(f"{r['bias_mbit']:+7.1f}±{r['sd_mbit']:5.1f}")
                    print(f"{name:11}{d:5}{n:9}{nps:6} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
