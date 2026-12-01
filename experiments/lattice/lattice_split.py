"""Split the error of the approximation into lattice error and Gaussian term (Section 5.2).

    approx - Hbar = [approx - Hbar_dith] + [Hbar_dith - Hbar]
                  =  Gaussian term (>= 0) + lattice error

Hbar_dith, the entropy rate of the subtractively dithered quantizer given its
dither, is estimated with the particle filter run on cells shifted by the
known dither (dither_pf.py on the CPU, pf_cells_gpu.py on the GPU), using the
particle count, sequence length, and number of replicates of the Section 5.2
point.  Hbar is the Section 5.2 estimate (../results/family_curves*.json) and
the approximation is recomputed here.

    python lattice_split.py --engine gpu --out results/lattice_split.json \\
        diff:0:1 diff:0:2 diff:0:4 ma:8:0.25 ma:8:1 ma:8:2 ma:32:1 ma:32:2 \\
        ar1:0.9:0.25 ar1:0.9:1 ar1:0.9:2 ar1:0.95:1 ar1:0.95:2 \\
        gaussian:1:0.25 gaussian:1:1 gaussian:1:2 gaussian:1.3:0.25 gaussian:1.3:1 gaussian:1.3:2 \\
        lowpass:0.36:0.25 lowpass:0.36:1 lowpass:0.36:2
    python lattice_split.py --engine gpu --out results/lattice_split_lowpass.json \\
        lowpass:0.25:0.25 lowpass:0.25:1 lowpass:0.25:2 lowpass:0.12:0.25 lowpass:0.12:1 lowpass:0.12:2
    python lattice_split.py --check-white      # the dithered filter against the exact rate of white noise

Points are family:value:delta (value ignored for diff and white).  The
committed results were produced on an NVIDIA RTX 6000 Ada (main points) and an
integrated laptop GPU (lowpass points).
"""

import argparse
import json
import math
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common import load_family_curves  # noqa: E402
from dither_pf import particle_filter_loglik_cells  # noqa: E402
from egp.approx import entropy_rate_approx  # noqa: E402
from egp.process import generate  # noqa: E402
from family_curves import FAMILIES  # noqa: E402


def build(family, value):
    if family in ("white", "diff"):
        return FAMILIES[family]["build"]()
    return FAMILIES[family]["build"](value)


def reference(panels, family, value, delta):
    """The Section 5.2 run at this point (reruns override)."""
    for run in panels[family]["mc"]:
        res = run["result"]
        if math.isclose(res["delta"], delta) and (family in ("white", "diff") or math.isclose(run["value"], value)):
            return res
    raise KeyError((family, value, delta))


def dithered_samples(spec, delta, n, rng):
    x = generate(spec.taps, n, rng)
    u = rng.uniform(-delta / 2, delta / 2, n)
    q = np.round((x + u) / delta)
    return (q - 0.5) * delta - u  # lower edge of the cell containing x_t


def dithered_rate_cpu(spec, delta, n, N, reps, seed):
    rng = np.random.default_rng(seed)
    vals, lost = [], 0
    for _ in range(reps):
        r = particle_filter_loglik_cells(dithered_samples(spec, delta, n, rng), spec.taps, delta, N, rng)
        if r.lost_lock:
            lost += 1
        else:
            vals.append(r.entropy_rate_bits)
    v = np.array(vals)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size)), lost


def dithered_rate_gpu(spec, delta, n, N, reps, seed):
    import pf_cells_gpu as G

    rng = np.random.default_rng(seed)
    lowers = np.array([dithered_samples(spec, delta, n, rng) for _ in range(reps)])
    seeds = rng.integers(0, 2**32, reps, dtype=np.uint64).astype(np.uint32)
    per = max(1, min(reps, G.max_batch(N, spec.n_taps, n)))
    results = []
    for i in range(0, reps, per):
        results += G.particle_filter_loglik_gpu(lowers[i : i + per], spec.taps, delta, N, seeds[i : i + per])
    v = np.array([r.entropy_rate_bits for r in results if not r.lost_lock])
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size)), sum(r.lost_lock for r in results)


def exact_dithered_white(delta):
    """h(X + U) - log2(delta) for X ~ N(0, 1), by quadrature."""
    z = np.linspace(-12 - delta, 12 + delta, 400001)
    g = (ndtr(z + delta / 2) - ndtr(z - delta / 2)) / delta
    g = g[g > 0]
    return float(-np.sum(g * np.log2(g)) * (z[1] - z[0]) - np.log2(delta))


def check_white(engine):
    fn = dithered_rate_gpu if engine == "gpu" else dithered_rate_cpu
    spec = build("white", None)
    for delta in (1.0, 2.0, 4.0):
        m, se, lost = fn(spec, delta, 5000, 2000, 16, seed=zlib.crc32(f"white:{delta}".encode()))
        print(f"white, delta {delta:g}: filter {m:.4f} +/- {se:.4f} (lost {lost}), exact {exact_dithered_white(delta):.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("points", nargs="*", help="family:value:delta, e.g. ma:8:2")
    ap.add_argument("--out", help="JSON results file")
    ap.add_argument("--engine", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--check-white", action="store_true", help="compare with the exact dithered rate of white noise")
    a = ap.parse_args()
    if a.check_white:
        check_white(a.engine)
        return
    if not a.points or not a.out:
        ap.error("give points and --out, or --check-white")
    panels = load_family_curves()
    fn = dithered_rate_gpu if a.engine == "gpu" else dithered_rate_cpu
    out = []
    for pt in a.points:
        fam, val, d = pt.split(":")
        val, d = float(val), float(d)
        spec = build(fam, val)
        ref = reference(panels, fam, val, d)
        est, est_se = ref["entropy_rate_bits"], ref["stderr_bits"]
        approx = entropy_rate_approx(spec.taps, d)
        N, n, reps = ref["n_particles"], ref["n"], ref["n_repeats"]
        t0 = time.time()
        m, se, lost = fn(spec, d, n, N, reps, seed=zlib.crc32(pt.encode()))
        rec = dict(point=pt, family=fam, value=val, delta=d, h0=spec.h0, N=N, n=n, reps=reps,
                   dith=m, dith_se=se, dith_lost=lost, est=est, est_se=est_se, approx=approx)
        rec["lattice_mbit"] = 1000 * (m - est)
        rec["slack_mbit"] = 1000 * (approx - m)
        rec["total_mbit"] = 1000 * (approx - est)
        rec["se_mbit"] = 1000 * float(np.hypot(se, est_se))
        out.append(rec)
        print(f"{pt:18} est {est:.4f}  dith {m:.4f}+/-{se:.4f}  approx {approx:.4f}  "
              f"lattice {rec['lattice_mbit']:+6.1f}  Gaussian {rec['slack_mbit']:+6.1f}  total {rec['total_mbit']:+6.1f}  "
              f"(se {rec['se_mbit']:.1f}, lost {lost})  {time.time() - t0:.0f}s", flush=True)
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
