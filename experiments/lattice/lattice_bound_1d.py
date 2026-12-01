"""Poisson-summation view of the lattice error, scalar case X ~ N(0, sigma^2).

g = density of X + U, U uniform on [-D/2, D/2]; p_y = D g(D y) exactly.
F = -g log2 g. Then H(Y) = D sum_y F(D y) - log2 D and h(X+U) = int F, so

    eps_lat = H_dith - H = int F - D sum_y F(D y) = -sum_{k != 0} Fhat(2 pi k / D)

(Poisson summation, Fhat(xi) = int F(x) e^{-i xi x} dx). Two explicit consequences:

  first-mode estimate   eps ~ -2 Re Fhat(2 pi / D)
  smoothness bound      |eps| <= |B_2m| D^2m / (2m)! * int |F^(2m)|,   m = 1, 2, ...
                        (from |Fhat(xi)| <= |xi|^-2m int|F^(2m)| and sum_{k!=0} (2 pi k)^-2m = |B_2m|/(2m)!)

Derivatives by FFT on a wide periodic grid (F is smooth and decays like a Gaussian).
"""
import numpy as np
from math import factorial
from scipy.special import ndtr, bernoulli

SIGMA = 1.0
DELTAS = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
MS = [1, 2, 3, 4]


def g_of(x, d):
    return (ndtr((x + d / 2) / SIGMA) - ndtr((x - d / 2) / SIGMA)) / d


def F_of(x, d):
    g = g_of(x, d)
    out = np.zeros_like(g)
    pos = g > 0
    out[pos] = -g[pos] * np.log2(g[pos])
    return out


def exact_eps(d):
    # int F by fine trapezoid; lattice sum directly (offset 0)
    L = 12 * SIGMA + 2 * d
    x = np.linspace(-L, L, 2_000_001)
    integral = np.trapezoid(F_of(x, d), x)
    y = np.arange(-int(L / d) - 2, int(L / d) + 3) * d
    return integral - d * F_of(y, d).sum()


def spectral(d, n=2**16):
    L = 14 * SIGMA + 2 * d
    x = np.linspace(-L, L, n, endpoint=False)
    dx = x[1] - x[0]
    F = F_of(x, d)
    xi = 2 * np.pi * np.fft.fftfreq(n, dx)
    Fh = np.fft.fft(F)
    Fh[np.abs(Fh) < 1e-12 * np.abs(Fh).max()] = 0  # drop round-off before differentiating
    # continuous FT at xi0: dx * sum F(x) e^{-i xi0 x}
    xi0 = 2 * np.pi / d
    first = -2 * (dx * np.sum(F * np.exp(-1j * xi0 * x))).real
    bounds = {}
    for m in MS:
        D2m = np.fft.ifft(((1j * xi) ** (2 * m)) * Fh).real
        bounds[m] = abs(float(bernoulli(2 * m)[-1])) * d ** (2 * m) / factorial(2 * m) * np.sum(np.abs(D2m)) * dx
    return first, bounds


def main():
    print(f"sigma = {SIGMA}; millibits. eps = exact lattice error; first = first-mode estimate; B_m = smoothness bound of order 2m")
    print(f"{'D/sigma':>8} {'eps':>12} {'first':>12} " + " ".join(f"{'B_' + str(m):>12}" for m in MS) + f" {'best':>12}")
    for d in DELTAS:
        e = exact_eps(d) * 1e3
        first, b = spectral(d)
        bs = [b[m] * 1e3 for m in MS]
        print(f"{d / SIGMA:8.2f} {e:12.4g} {first * 1e3:12.4g} " + " ".join(f"{v:12.4g}" for v in bs) + f" {min(bs):12.4g}")


if __name__ == "__main__":
    main()
