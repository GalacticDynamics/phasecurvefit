"""The jit-able track-range helpers agree with the NumPy ones they replaced.

The NumPy implementations are kept below as the oracle.
"""

from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial import cKDTree

from phasecurvefit._src.nn.result import _mask_ends, _track_range, _trim_ends

# --- the NumPy implementation the JAX one replaced ---------------------------


def mask_ends(
    along: np.ndarray, across: np.ndarray, length: float, /
) -> tuple[float, float]:
    """Read each end of a thickened curve from the shape of its cap.

    A mask made by thickening a curve by a half-width ``w`` has a cap past each
    end that reaches exactly ``w`` beyond it. So the end is the tip, the
    farthest any sample reaches along the track, minus the half-width just
    inside it: the widest any sample reaches across the track within two
    widths of that end (first guessed from the outer 15% of the track). This
    uses where samples are, not their weights, so the end shifts linearly with
    the cap rather than through a slow fall in density.
    """
    a = np.asarray(along, dtype=float)
    r = np.asarray(across, dtype=float)

    def half_width(inner: np.ndarray, /) -> float:
        # Widest reach across the track among samples that project onto the
        # stretch `inner` of the track measured from this end.
        def widest(d: float, /) -> float:
            near = (inner >= 0) & (inner <= d)
            return float(r[near].max()) if near.any() else 0.0

        first = widest(0.15 * length)
        return widest(2 * first) if first > 0 else first

    s_lo = a.min() + half_width(a)
    s_hi = a.max() - half_width(length - a)
    if s_hi <= s_lo:  # too short to have caps: keep everything
        return float(a.min()), float(a.max())
    return float(s_lo), float(s_hi)


def trim_ends(
    along: np.ndarray, weights: np.ndarray, /, *, frac: float = 0.5, window: int = 3
) -> tuple[float, float]:
    """Cut each end where the line density falls below ``frac`` of its local value.

    Bins ``along`` (distance along the track), one bin per 10 samples up to 40.
    From each end, the end is the first bin holding at least ``frac`` times the
    median weight of the next ``window`` bins inward. A cap falls off within a
    bin or two, while widening, brightening and fading vary over many bins, so
    only the cap is cut. A faint stretch longer than ``window`` bins counts as
    part of the track: it is too long to be a cap.

    An end bin also needs the ``window`` bins inward of it to be non-empty. A few
    interlopers that the track bends out to reach fill scattered bins with empty
    ones between them, and would otherwise pass as a faint tail. If no bin
    passes that test on both sides, as for sparse samples, the test is dropped.
    """
    a = np.asarray(along, dtype=float)
    w = np.asarray(weights, dtype=float)
    n_bins = int(np.clip(a.size // 10, 1, 40))
    edges = np.linspace(a.min(), a.max(), n_bins + 1)
    count, _ = np.histogram(a, edges, weights=w)

    def first(c: np.ndarray, /, *, contiguous: bool) -> int:
        for j in range(len(c) - 1):
            inward = c[j + 1 : j + 1 + window]
            if contiguous and not (inward > 0).all():
                continue
            if c[j] > 0 and c[j] >= frac * np.median(inward):
                return j
        # No bin passed: with the contiguity test, past the far end, so that
        # lo > hi below and the scan reruns without it.
        return len(c) if contiguous else len(c) - 1

    def scan(*, contiguous: bool) -> tuple[int, int]:
        lo = first(count, contiguous=contiguous)
        return lo, len(count) - 1 - first(count[::-1], contiguous=contiguous)

    # Without the contiguity test the fullest bin passes from both sides (its
    # inward median is at most itself), so the scan from the left stops at or
    # before it, the scan from the right at or after it, and lo <= hi.
    lo, hi = scan(contiguous=True)
    if lo > hi:
        lo, hi = scan(contiguous=False)
    return float(edges[lo]), float(edges[hi + 1])


def track_range(
    model,
    q,
    gamma,
    member,
    weights,
    /,
    *,
    ends: Literal["half_max", "mask"] = "half_max",
):
    """Find the span of gamma between the ends of the curve the samples trace.

    ``ends="half_max"`` (default) cuts where the line density falls to half,
    as below. ``ends="mask"`` instead reads the ends from the shape of a mask's
    caps (`_mask_ends`), for images made by thickening a curve.

    Works in physical length: decode the track over the members' span of
    gamma, project every member onto it
    (extending past each end along the tangent there), and cut each end where
    the weighted number of members per unit length falls below half its local
    value (`_trim_ends`). Physical length, because near an end the encoder
    squeezes many samples into little gamma, so counting per unit gamma makes a
    faint tail look dense. Local, because a non-uniform track's line density
    varies along it: a narrow or faint stretch near an end is not an end.

    For a curve blurred by any symmetric kernel the line density at the true end
    is half its value just inside, so this is the half-maximum end. A mask
    built by thickening a curve has a cap past each end that holds more weight,
    so the cut falls partway into the cap.

    Eager: it runs in NumPy when a trained result is built, which happens
    outside ``jit``. With no members it falls back to the span of all the
    gamma; with members of total weight 0, or a track that can't be decoded,
    to the members' span.
    """
    if ends not in ("half_max", "mask"):
        msg = f"track_ends must be 'half_max' or 'mask', got {ends!r}."
        raise ValueError(msg)
    g = np.asarray(gamma, dtype=float)
    keep = np.asarray(member, dtype=bool)
    if not keep.any():  # nothing to trim against
        return float(g.min()), float(g.max())
    w = np.ones_like(g) if weights is None else np.asarray(weights, dtype=float)
    g, w = g[keep], w[keep]
    lo, hi = float(g.min()), float(g.max())
    if not (w > 0).any() or hi <= lo:  # nothing to trim by
        return lo, hi

    grid = np.linspace(lo, hi, 400)
    keys = list(q)
    track = magnitudes(model.decode(jnp.asarray(grid)), keys)
    finite = np.isfinite(track).all(axis=1)  # a running mean can leave gaps
    grid, track = grid[finite], track[finite]
    if len(grid) < 2:
        return lo, hi
    s = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(track, axis=0), axis=1))]
    )
    tangent = np.gradient(track, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-300)
    pts = magnitudes(q, keys)[keep]
    _, near = cKDTree(track).query(pts)
    offset = pts - track[near]
    step = np.einsum("ij,ij->i", offset, tangent[near])
    along = s[near] + step

    if ends == "mask":
        across = np.linalg.norm(offset - step[:, None] * tangent[near], axis=1)
        s_lo, s_hi = mask_ends(along, across, s[-1])
    else:
        s_lo, s_hi = trim_ends(along, w)
    s_lo, s_hi = np.clip([s_lo, s_hi], 0.0, s[-1])
    # np.interp needs strictly increasing lengths; repeated vertices (a running
    # mean's plateaus) give equal ones, and all their gamma decode to one point.
    s, first = np.unique(s, return_index=True)
    grid = grid[first]
    return float(np.interp(s_lo, s, grid)), float(np.interp(s_hi, s, grid))


def magnitudes(comps, keys, /):
    """Stack position components as float64 magnitudes, shape ``(N, D)``.

    Quantities are taken in the first component's unit, so lengths along the
    track are physical whatever units the components carry. Float64 because the
    tangent's 1e-300 guard underflows to 0 in float32.
    """
    unit = getattr(comps[keys[0]], "unit", None)
    return np.stack(
        [
            np.asarray(
                comps[k] if unit is None else comps[k].ustrip(unit),
                dtype=float,
            )
            for k in keys
        ],
        axis=1,
    )


# --- tests --------------------------------------------------------------------


def _samples(seed: int, n: int):
    rng = np.random.default_rng(seed)
    along = np.sort(rng.uniform(0, 10, n))
    along[: n // 20] = rng.uniform(-1, 0.3, n // 20)  # a ragged lower end
    weights = rng.uniform(0.1, 1.0, n) * np.where(along > 8, 0.2, 1.0)
    return jnp.asarray(along), jnp.asarray(weights)


@pytest.mark.parametrize("n", [5, 14, 60, 400, 1500])
@pytest.mark.parametrize("seed", range(4))
def test_trim_ends_matches_numpy(n, seed):
    along, weights = _samples(seed, n)
    want = trim_ends(np.asarray(along), np.asarray(weights))
    got = _trim_ends(along, weights)
    np.testing.assert_allclose([float(x) for x in got], want, atol=1e-4)


@pytest.mark.parametrize("seed", range(4))
def test_trim_ends_ignores_masked_samples(seed):
    along, weights = _samples(seed, 300)
    keep = np.random.default_rng(seed).uniform(size=300) < 0.6
    want = trim_ends(np.asarray(along)[keep], np.asarray(weights)[keep])
    got = _trim_ends(along, weights, jnp.asarray(keep))
    np.testing.assert_allclose([float(x) for x in got], want, atol=1e-4)


@pytest.mark.parametrize("seed", range(4))
def test_mask_ends_matches_numpy(seed):
    rng = np.random.default_rng(seed)
    along = jnp.asarray(rng.uniform(-0.2, 4.2, 500))
    across = jnp.asarray(rng.uniform(0, 0.2, 500))
    want = mask_ends(np.asarray(along), np.asarray(across), 4.0)
    got = _mask_ends(along, across, 4.0)
    np.testing.assert_allclose([float(x) for x in got], want, atol=1e-5)


def test_helpers_trace():
    along, weights = _samples(0, 200)
    keep = jnp.arange(200) % 3 != 0
    eager = _trim_ends(along, weights, keep)
    traced = jax.jit(_trim_ends)(along, weights, keep)
    np.testing.assert_allclose(
        [float(x) for x in traced], [float(x) for x in eager], atol=1e-6
    )


class _Arc:
    """A decoder that draws a circular arc: gamma in [0, 1.5] to (cos, sin)."""

    def decode(self, gamma, **_):
        return {"x": jnp.cos(gamma), "y": jnp.sin(gamma)}


@pytest.mark.parametrize("ends", ["half_max", "mask"])
@pytest.mark.parametrize("seed", range(3))
def test_track_range_matches_numpy(ends, seed):
    """The whole of ``_track_range``, on an analytic track with noisy tracers."""
    rng = np.random.default_rng(seed)
    n = 300
    gamma = jnp.asarray(np.sort(rng.uniform(0.0, 1.5, n)))
    # Tracers scattered about the arc, a few beyond its end, with uneven weights.
    r = 1.0 + 0.03 * rng.standard_normal(n)
    pos = {
        "x": jnp.asarray(r * np.cos(np.asarray(gamma) * 1.05)),
        "y": jnp.asarray(r * np.sin(np.asarray(gamma) * 1.05)),
    }
    member = jnp.asarray(rng.uniform(size=n) < 0.9)
    weights = jnp.asarray(rng.uniform(0.2, 1.0, n))
    want = track_range(_Arc(), pos, gamma, member, weights, ends=ends)
    got = _track_range(_Arc(), pos, gamma, member, weights, ends=ends)  # type: ignore[arg-type]  # a stand-in with only ``decode``
    np.testing.assert_allclose([float(x) for x in got], want, atol=2e-3)
