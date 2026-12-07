"""The lowpass stopband relative to the quantization noise power (Section 6), and the failure of the classical formula (a table not in the paper).

For seven processes from the families of Section 5.2 at delta = sigma/4, prints
the fraction of the band on which S < delta^2/12, the classical formula
1/2 log2(2 pi e h0^2 / delta^2), the approximation of Section 3, and the
particle-filter estimate from results/family_curves*.json.  Then prints, for
the strongest lowpass filters, how far the stopband lies below the
quantization noise power (the "four to six orders of magnitude" of Section 6).

    python classical_failure.py        # writes results/classical_failure.md
"""

import math

import numpy as np

from common import RESULTS_DIR, load_family_curves
from egp.approx import entropy_rate_approx, innovation_variance, psd
from family_curves import FAMILIES

DELTA = 0.25
ROWS = [
    ("lowpass", 0.45, "lowpass, cutoff 0.45 fs"),
    ("ar1", 0.95, "AR(1), rho = 0.95"),
    ("ma", 8, "moving average, w = 8"),
    ("lowpass", 0.36, "lowpass, cutoff 0.36 fs"),
    ("gaussian", 1.3, "Gaussian, tau = 1.3"),
    ("lowpass", 0.25, "lowpass, cutoff 0.25 fs"),
    ("lowpass", 0.12, "lowpass, cutoff 0.12 fs"),
]


def estimate(panels, family, value, delta):
    for run in panels[family]["mc"]:
        res = run["result"]
        if math.isclose(res["delta"], delta) and math.isclose(run["value"], value):
            return res["entropy_rate_bits"], res["stderr_bits"]
    raise KeyError((family, value, delta))


def main() -> None:
    panels = load_family_curves()
    v = DELTA**2 / 12
    lines = [
        f"## Classical formula, approximation and estimate at delta = sigma/{1 / DELTA:g}",
        "",
        "| process | band with S < v | classical | approximation | estimate |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for family, value, name in ROWS:
        taps = FAMILIES[family]["build"](value).taps
        _, S = psd(taps, 16384, midpoint=True)
        frac = float(np.mean(S < v))
        classical = 0.5 * math.log2(2 * math.pi * math.e * innovation_variance(taps) / DELTA**2)
        approx = entropy_rate_approx(taps, DELTA)
        est, se = estimate(panels, family, value, DELTA)
        lines.append(f"| {name} | {frac:.2f} | {classical:.3f} | {approx:.3f} | {est:.3f} +/- {se:.3f} |")

    lines += [
        "",
        "## Lowpass stopband relative to the quantization noise power v",
        "",
        "| cutoff | delta/sigma | median S/v beyond cutoff + 0.06 | band with S < v | band with S < 1e-3 v |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for cutoff in (0.12, 0.25):
        taps = FAMILIES["lowpass"]["build"](cutoff).taps
        omega, S = psd(taps, 16384, midpoint=True)
        f = omega / (2 * np.pi)  # cycles per sample
        for delta in (0.25, 1.0):
            v = delta**2 / 12
            stop = S[f > cutoff + 0.06]
            lines.append(
                f"| {cutoff} | {delta:g} | {np.median(stop) / v:.1e} | {np.mean(S < v):.2f} | {np.mean(S < 1e-3 * v):.2f} |"
            )

    text = "\n".join(lines) + "\n"
    print(text)
    (RESULTS_DIR / "classical_failure.md").write_text(text)


if __name__ == "__main__":
    main()
