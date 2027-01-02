"""Credible bands of a track against known true tracks.

The model is a user's own: a Hilbert-space Gaussian process for the track, its line
density and its width, a velocity tie, and a uniform background, fitted by SVI from an
ordering. The band is compared with the truth in the truth's normal plane, so a
sliding of gamma along the track counts as nothing.

A band covers one dataset well or badly as a whole, so one dataset says little about
coverage. Over 8 datasets each, the 68% / 95% bands covered the truth along these
fractions of the track: helix 0.74 / 0.96, gap 0.72 / 0.95, loop 0.72 / 0.96, and vary
0.85 / 0.99. The tests run one dataset per case. Over those 32 datasets the 95% band
covered at least 0.80 of the track, and the rms offset of the mean track was at most
1.18 posterior standard deviations.
"""

from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest

pytest.importorskip("numpyro")

import numpyro
import numpyro.distributions as dist
from numpyro.infer import SVI, Trace_ELBO, init_to_value
from numpyro.infer.autoguide import AutoMultivariateNormal

import phasecurvefit as pcf
import phasecurvefit.numpyro as pnp
from phasecurvefit._src.tracks.track import _hsgp_channels
from phasecurvefit.tracks import (
    Frame,
    HSGPTrack,
    VelocityTie,
    hsgp_start,
)

S_GRID = np.linspace(0.05, 0.95, 46)

# --- true tracks -------------------------------------------------------------


def _sine(s):
    return np.stack([10 * s, 2 * np.sin(1.5 * np.pi * s)], -1)


def _helix(s):
    return np.concatenate([_sine(s), 1.5 * np.cos(np.pi * s)[..., None]], -1)


def _loop(s):
    """Return a prolate trochoid that crosses itself near s = 0.5."""
    t = (0.15 + 0.7 * s) * 4 * np.pi
    return np.stack([1.0 * t - 2.5 * np.sin(t), 2.5 * np.cos(t)], -1)


def _clump(s):
    """Return a line density with a dense clump near s = 0.35 and sparse tails."""
    return 0.15 + np.exp(-0.5 * ((s - 0.35) / 0.08) ** 2)


# curve, number of stars, scatter across the track
CASES = {
    "helix": (_helix, 400, 0.2),
    "gap": (_sine, 400, 0.2),  # with no stars about s = 0.5
    "loop": (_loop, 600, 0.15),
    "vary": (_sine, 800, lambda s: 0.06 + 0.3 * s**2),  # with a clump
}


def make_case(case, seed):
    """Return positions, velocities and the dense true curve."""
    curve, n, scatter = CASES[case]
    rng = np.random.default_rng(seed)
    dense = np.linspace(0, 1, 8001)
    steps = np.linalg.norm(np.diff(curve(dense), axis=0), axis=1)
    arc = np.concatenate([[0], np.cumsum(steps)])
    s = np.interp(rng.uniform(0, arc[-1], 4 * n), arc, dense)
    if case == "gap":
        s = s[np.abs(s - 0.5) > 0.05]
    elif case == "vary":
        s = np.interp(rng.uniform(0, arc[-1], 40 * n), arc, dense)
        s = s[rng.uniform(0, 1.15, s.size) < _clump(s)]
    s = s[:n]
    t = curve(s + 1e-4) - curve(s - 1e-4)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    width: Any = scatter(s)[:, None] if callable(scatter) else scatter
    e = rng.normal(0, width, t.shape)
    q = curve(s) + e - np.sum(e * t, 1, keepdims=True) * t
    p = t + rng.normal(0, 0.1, t.shape)
    return q, p, curve(np.linspace(0, 1, 4001))


# --- the user's model --------------------------------------------------------


def _track_model(w, frame, n_basis, n_grid):
    d = frame.n_q
    n_ch = 2 * d + 3  # track, log line density, log width; log speed, offsets
    sigma = numpyro.sample("sigma", dist.HalfNormal(0.5))
    sigma_v = numpyro.sample("sigma_v", dist.HalfNormal(0.5))
    f_bg = numpyro.sample("f_bg", dist.Beta(1.0, 9.0))
    alpha = numpyro.sample("alpha", dist.HalfNormal(1.0).expand([n_ch]).to_event(1))
    length = numpyro.sample(
        "length", dist.LogNormal(jnp.log(0.3), 0.7).expand([n_ch]).to_event(1)
    )
    beta = numpyro.sample("beta", dist.Normal().expand([n_ch, n_basis]).to_event(2))
    track = _track(frame, sigma, alpha, length, beta)

    def slow(g, rows):
        return _hsgp_channels(g, beta[rows], alpha[rows], length[rows])

    rms = frame.p_scale[0]
    tie = VelocityTie(
        speed=lambda g: rms * jnp.exp(slow(g, slice(d + 2, d + 3))[0]),
        sigma=rms * sigma_v,
        offset=lambda g: 0.05 * rms * slow(g, slice(d + 3, None)),
    )
    bg = pnp.uniform_background(w)
    pnp.stream("s", track, w, f=1 - f_bg, bg=bg, tie=tie, n_grid=n_grid)


def _track(frame, sigma, alpha, length, beta):
    m = frame.n_q + 2
    return HSGPTrack(
        beta[:m], alpha[:m], length[:m], frame, line_density=True, varying_width=True
    ).with_width_scale(sigma)


def fit_draws(case, seed, *, n_steps=4000, n_draws=200):
    """Return posterior curves ``(draws, G, D)`` and the true curve."""
    q, p, truth = make_case(case, seed)
    keys = "xyz"[: q.shape[1]]
    pos = {k: jnp.asarray(q[:, i], dtype=float) for i, k in enumerate(keys)}
    vel = {k: jnp.asarray(p[:, i], dtype=float) for i, k in enumerate(keys)}
    frame = Frame.from_data(pos, vel)
    w = frame.stack(pos, vel)
    d = frame.n_q
    n_basis, n_grid = (32, 512) if case == "loop" else (16, 256)

    # Start along the ordering, at even steps of gamma, turned to run with the stars.
    idx = np.asarray(pcf.order(pos, vel).ordering)
    step = np.diff(q[idx], axis=0)
    near = np.linalg.norm(step, axis=1) < 3 * np.median(np.linalg.norm(step, axis=1))
    if np.sum(np.sign(np.sum(step * p[idx][1:], axis=1))[near]) < 0:
        idx = idx[::-1]
    gamma = jnp.linspace(-1.0, 1.0, len(idx))
    n_ch = 2 * d + 3
    beta = hsgp_start(w[idx][:, :d], gamma, jnp.ones(len(idx)), n_basis)
    beta = jnp.zeros((n_ch, n_basis)).at[:d].set(beta)
    alpha, length = jnp.ones(n_ch), jnp.full(n_ch, 0.3)
    start = jax.vmap(_track(frame, 1.0, alpha, length, beta).mean)(gamma)
    init = {
        "beta": beta,
        "alpha": alpha,
        "length": length,
        "sigma": jnp.maximum(jnp.std(w[idx][:, :d] - start), 0.02),
        "sigma_v": jnp.array(0.2),
        "f_bg": jnp.array(0.05),
    }
    args = (w, frame, n_basis, n_grid)
    guide = AutoMultivariateNormal(_track_model, init_loc_fn=init_to_value(values=init))
    rate = optax.exponential_decay(2e-2, n_steps, 1e-2)
    opt = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(rate))
    key_fit, key_draw = jr.split(jr.key(seed))
    res = SVI(_track_model, guide, opt, Trace_ELBO()).run(
        key_fit, n_steps, *args, progress_bar=False
    )
    draws = guide.sample_posterior(key_draw, res.params, sample_shape=(n_draws,))

    @jax.vmap
    def curve(s):
        track = _track(frame, s["sigma"], s["alpha"], s["length"], s["beta"])
        x = track(jnp.linspace(-1.0, 1.0, 600))
        return jnp.stack([x[k] for k in keys], -1)

    return np.asarray(curve(draws)), truth


# --- comparison with the truth -----------------------------------------------


def offsets(curve, truth, window=0.03):
    """Return where ``curve`` crosses the truth's normal planes, ``(S, D - 1)``.

    At a self-crossing the other branch is left out: a point counts only if the walk
    along the curve has it within ``window`` of that place on the truth. NaN where
    the curve does not reach.
    """
    if np.linalg.norm(curve[0] - truth[0]) > np.linalg.norm(curve[-1] - truth[0]):
        curve = curve[::-1]
    steps = np.linalg.norm(np.diff(truth, axis=0), axis=1)
    st = np.concatenate([[0], np.cumsum(steps)]) / steps.sum()
    j = int(np.argmin(np.linalg.norm(truth - curve[0], axis=1)))
    along = np.empty(len(curve))
    for i, x in enumerate(curve):
        near = np.nonzero(np.abs(st - st[j]) < 0.05)[0]
        j = near[np.argmin(np.linalg.norm(truth[near] - x, axis=1))]
        along[i] = st[j]
    dim = truth.shape[1]
    out = np.full((len(S_GRID), dim - 1), np.nan)
    a, b = curve[:-1], curve[1:]
    for i, s in enumerate(S_GRID):
        j = np.searchsorted(st, s)
        t = truth[j + 1] - truth[j - 1]
        t /= np.linalg.norm(t)
        basis = np.linalg.svd(np.eye(dim) - np.outer(t, t))[0][:, : dim - 1]
        u0, u1 = (a - truth[j]) @ t, (b - truth[j]) @ t
        here = np.abs(along[:-1] - s) < window
        cross = np.flatnonzero(((u0 <= 0) != (u1 <= 0)) & here)
        if cross.size:
            frac = u0[cross] / (u0[cross] - u1[cross])
            pts = a[cross] + frac[:, None] * (b[cross] - a[cross])
            off = (pts - truth[j]) @ basis
            out[i] = off[np.argmin(np.linalg.norm(off, axis=1))]
    return out


def score(curves, truth):
    """Return the fractions covered at 68% and 95%, and the rms pull of the mean."""
    off = np.stack([offsets(c, truth) for c in curves])
    reach = np.mean(np.isfinite(off), axis=0) > 0.5
    out = []
    for lo, hi in ((16, 84), (2.5, 97.5)):
        a, b = np.nanpercentile(off, [lo, hi], axis=0)
        out.append(float(np.mean((a <= 0) & (b >= 0) & reach)))
    pull = np.nanmean(off, axis=0) / np.nanstd(off, axis=0)
    return (*out, float(np.sqrt(np.nanmean(pull**2))))


def test_offsets_metric():
    """The truth has no offset from itself, and a shifted copy has the shift."""
    truth = _loop(np.linspace(0, 1, 4001))
    np.testing.assert_allclose(offsets(truth[::3], truth), 0.0, atol=1e-2)
    t = np.gradient(truth, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    shifted = truth + 0.1 * np.stack([-t[:, 1], t[:, 0]], -1)
    np.testing.assert_allclose(np.abs(offsets(shifted[::3], truth)), 0.1, atol=5e-3)


@pytest.mark.heavy
@pytest.mark.parametrize("case", sorted(CASES))
def test_band_holds_the_true_track(case):
    """The 95% band of the track holds the truth along most of it."""
    _, c95, pull = score(*fit_draws(case, 0))
    assert c95 > 0.7
    assert pull < 1.7
