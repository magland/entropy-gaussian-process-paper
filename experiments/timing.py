"""Running time of the particle filter (Section 5.1) vs N, L, n, and batch size R.

Process: AR(1)-shaped taps rho^j (rho = 0.9) truncated to L taps, normalized to
sigma = 1, Delta = 0.25 sigma. The arithmetic per step does not depend on the
taps beyond their number, so one shape serves for all L.

Each configuration is timed once after a warm-up dispatch (shader compile).
Reported: seconds per call, and throughput in particle-steps per second
(R n N / t) and in samples per second per replicate (n / t).

Sweeps vary one factor at a time around the base point of Sec 5.2
(GPU: N = 8000, L = 33, n = 10000, R = 16; CPU: N = 2000, L = 33, n = 2000, R = 1).

Usage:
    python timing.py --engine gpu --out results/timing_gpu_<host>.json
    python timing.py --engine cpu --out results/timing_cpu_<host>.json
    python timing.py --engine gpu --quick ...   (smaller grid for a laptop check)
    python timing.py --paper-runs               (total and range of the Section 5.2 running times)

results/timing_gpu_office.json is the workstation run quoted in Section 5.1
(NVIDIA RTX 6000 Ada); its log also holds a separate run at R = 64, 128, 256.
"""
import argparse
import json
import platform
import time

import numpy as np

from egp.process import generate_quantized

DELTA = 0.25
RHO = 0.9


def taps_for(L):
    h = RHO ** np.arange(L)
    return h / np.sqrt(np.sum(h**2))


def data(L, n, R, seed=0):
    rng = np.random.default_rng(seed)
    taps = taps_for(L)
    ys = np.stack([generate_quantized(taps, n, DELTA, rng)[1] for _ in range(R)])
    return taps, ys


def time_gpu(N, L, n, R):
    from egp.pf_gpu import particle_filter_loglik_gpu
    taps, ys = data(L, n, R)
    seeds = np.arange(R, dtype=np.uint32) + 1
    t0 = time.perf_counter()
    particle_filter_loglik_gpu(ys, taps, DELTA, N, seeds)
    return time.perf_counter() - t0


def time_cpu(N, L, n, R):
    from egp.pf import particle_filter_loglik
    taps, ys = data(L, n, R)
    rng = np.random.default_rng(1)
    t0 = time.perf_counter()
    for y in ys:
        particle_filter_loglik(y, taps, DELTA, N, rng)
    return time.perf_counter() - t0


def grid(engine, quick):
    if engine == "gpu":
        base = dict(N=8000, L=33, n=10000, R=16)
        sweeps = {
            "N": [1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000],
            "L": [2, 9, 33, 64, 128, 256],
            "n": [1000, 2500, 5000, 10000, 20000],
            "R": [1, 2, 4, 8, 16, 32, 64],
        }
        if quick:
            base = dict(N=8000, L=33, n=2000, R=16)
            sweeps = {"N": [1000, 4000, 16000, 64000], "L": [9, 33, 128], "n": [1000, 2000, 4000], "R": [1, 4, 16, 64]}
    else:
        base = dict(N=2000, L=33, n=2000, R=1)
        sweeps = {"N": [500, 1000, 2000, 4000, 8000, 16000], "L": [2, 9, 33, 64, 128], "n": [500, 1000, 2000, 4000]}
        if quick:
            sweeps = {"N": [500, 2000, 8000], "L": [9, 33, 128], "n": [1000, 2000]}
    return base, sweeps


def paper_runs():
    """Running times of the filtered points of Section 5.2 (results/family_curves.json)."""
    from common import RESULTS_DIR

    panels = json.loads((RESULTS_DIR / "family_curves.json").read_text())["panels"]
    # white noise (one tap) is computed exactly, without the filter
    secs = [run["result"]["elapsed_sec"] for p in panels.values() for run in p["mc"] if run["result"]["n_taps"] > 1]
    print(f"{len(secs)} points, {sum(secs) / 3600:.2f} h in total, {min(secs):.1f} to {max(secs):.1f} s each")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["gpu", "cpu"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--paper-runs", action="store_true")
    a = ap.parse_args()
    if a.paper_runs:
        paper_runs()
        return
    if not a.engine or not a.out:
        ap.error("--engine and --out are required")
    fn = time_gpu if a.engine == "gpu" else time_cpu
    base, sweeps = grid(a.engine, a.quick)
    meta = {"engine": a.engine, "host": platform.node(), "cpu": platform.processor() or platform.machine(), "base": base, "delta": DELTA}
    if a.engine == "gpu":
        from egp.pf_gpu import gpu_description
        meta["gpu"] = gpu_description()
        fn(1000, 9, 200, 2)  # warm-up: shader compile, device init
    else:
        fn(100, 9, 100, 1)
    rows = []
    for factor, values in sweeps.items():
        for v in values:
            cfg = dict(base, **{factor: v})
            t = fn(**cfg)
            row = dict(factor=factor, **cfg, seconds=t,
                       particle_steps_per_s=cfg["R"] * cfg["n"] * cfg["N"] / t,
                       samples_per_s_per_rep=cfg["n"] / t * (cfg["R"] if a.engine == "cpu" else 1))
            rows.append(row)
            print(f"{factor}={v:>7}  N={cfg['N']:>6} L={cfg['L']:>3} n={cfg['n']:>6} R={cfg['R']:>3}  "
                  f"{t:8.2f} s  {row['particle_steps_per_s']:.3g} particle-steps/s", flush=True)
            json.dump({"meta": meta, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
