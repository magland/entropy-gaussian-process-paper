"""Particle filter with arbitrary cell lower edges, used by lattice_split.py.

Identical to egp.pf.particle_filter_loglik except that it takes the lower
edge of each observed cell instead of the symbol, so that the cell for step t
can be shifted by a known dither: for the subtractively dithered quantizer
q_t = round((x_t + u_t) / delta), x_t lies in [(q_t - 1/2) delta - u_t,
(q_t + 1/2) delta - u_t).  With lower = (y - 1/2) delta it reproduces the
undithered filter exactly.
"""
from __future__ import annotations

import numpy as np

from egp.pf import (  # noqa: F401
    DEFAULT_COLLAPSE_MARGIN, FilterResult, _cell_stats, _draw, collapse_threshold, log_cell_prob)


def particle_filter_loglik_cells(
    lower,
    taps,
    delta: float,
    n_particles: int,
    rng: np.random.Generator,
    burn_in: int = 0,
    collapse_margin: float = DEFAULT_COLLAPSE_MARGIN,
    progress=None,
) -> FilterResult:
    """Estimate log P(y_1..y_n) for the quantized FIR process.

    Parameters
    ----------
    y : integer array
        Observed symbols, ``y_t = round(x_t / delta)``.
    taps : array
        Minimum-phase FIR taps; ``taps[0]`` must be positive.
    delta : float
        Quantization step.
    n_particles : int
        Number of particles N.  Ignored when the process is white (L = 1), for
        which the filter is exact.
    burn_in : int
        Number of leading steps excluded from ``loglik_counted``.  The filter
        still runs them, so the excluded part is what lets the particle cloud
        lock onto the state; dropping it estimates
        ``-log P(y_{B+1..n} | y_1..y_B) / (n - B)``, which is still an upper
        bound on the entropy rate but a tighter one.
    collapse_margin : float
        Nats below :func:`collapse_threshold` at which a step counts as
        lost-lock.  See :func:`collapse_threshold`.
    progress : callable, optional
        Called as ``progress(t, n)`` every ~1% of the sweep.
    """
    lower = np.asarray(lower, dtype=float).ravel()
    taps = np.asarray(taps, dtype=float).ravel()
    delta = float(delta)
    n = lower.size
    n_taps = taps.size
    h0 = float(taps[0])
    if not h0 > 0:
        raise ValueError("taps[0] must be positive (use the minimum-phase factorization)")
    if delta <= 0:
        raise ValueError("delta must be positive")
    burn_in = int(np.clip(burn_in, 0, max(0, n - 1)))
    limit = collapse_threshold(delta, h0, collapse_margin)
    if n == 0:
        return FilterResult(0.0, 0.0, 0, 0, 1.0, 1.0, 0, -1, limit)

    width = delta / h0

    if n_taps == 1:  # white: symbols are i.i.d., the likelihood is exact
        lo = lower / h0
        steps = log_cell_prob(lo, lo + width)
        return FilterResult(
            loglik_nats=float(np.sum(steps)),
            loglik_counted=float(np.sum(steps[burn_in:])),
            n_steps=n,
            burn_in=burn_in,
            mean_ess=1.0,
            min_ess=1.0,
            n_lost_lock=int(np.sum(steps < limit)),
            first_lost_step=int(np.argmax(steps < limit)) if np.any(steps < limit) else -1,
            collapse_threshold=limit,
        )

    n_particles = int(n_particles)
    if n_particles < 2:
        raise ValueError("n_particles must be >= 2")

    ring_len = n_taps - 1
    ring = rng.standard_normal((n_particles, ring_len))
    scratch = np.empty_like(ring)
    tap_buf = np.empty(ring_len)
    offsets = np.arange(ring_len)
    particle_index = np.arange(n_particles)
    tail = taps[1:]
    pos = 0

    loglik = 0.0
    loglik_counted = 0.0
    ess_sum = 0.0
    ess_min = float(n_particles)
    n_lost = 0
    first_lost = -1
    log_n = np.log(n_particles)
    report_every = max(1, n // 100)

    for t in range(n):
        # Rolled tap vector so that ring[:, (pos - k) % ring_len] holds W_{t-1-k}.
        tap_buf[(pos - offsets) % ring_len] = tail
        mu = ring @ tap_buf

        lo = (lower[t] - mu) / h0
        hi = lo + width
        # The weight and the optimal proposal share all their transcendentals.
        log_alpha, log_lower, mirror = _cell_stats(lo, hi)

        peak = log_alpha.max()
        if not np.isfinite(peak):
            raise RuntimeError(
                f"particle filter collapsed at step {t}: every particle assigns "
                "zero probability to the observed symbol. Increase --particles."
            )
        weights = np.exp(log_alpha - peak)
        w_sum = float(weights.sum())
        step = peak + np.log(w_sum) - log_n
        loglik += step
        if t >= burn_in:
            loglik_counted += step
        if step < limit:
            n_lost += 1
            if first_lost < 0:
                first_lost = t

        ess = w_sum * w_sum / float(np.dot(weights, weights))
        ess_sum += ess
        ess_min = min(ess_min, ess)

        # Systematic resampling with the exact predictive weights.
        cumulative = np.cumsum(weights)
        cumulative /= cumulative[-1]
        u = (rng.random() + particle_index) / n_particles
        ancestors = np.searchsorted(cumulative, u)
        np.clip(ancestors, 0, n_particles - 1, out=ancestors)
        np.take(ring, ancestors, axis=0, out=scratch)
        ring, scratch = scratch, ring

        # Propagate: the optimal proposal is the truncated innovation.
        w_new = _draw(
            log_alpha[ancestors],
            log_lower[ancestors],
            mirror[ancestors],
            lo[ancestors],
            hi[ancestors],
            rng,
        )
        pos = (pos + 1) % ring_len
        ring[:, pos] = w_new

        if progress is not None and (t % report_every == 0 or t == n - 1):
            progress(t + 1, n)

    return FilterResult(
        loglik_nats=float(loglik),
        loglik_counted=float(loglik_counted),
        n_steps=n,
        burn_in=burn_in,
        mean_ess=ess_sum / (n * n_particles),
        min_ess=ess_min / n_particles,
        n_lost_lock=n_lost,
        first_lost_step=first_lost,
        collapse_threshold=limit,
    )
