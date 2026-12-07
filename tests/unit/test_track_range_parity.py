"""The jit-able track-range helpers agree with the NumPy ones they replaced.

The NumPy implementations are kept below as the oracle.
"""

from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial import cKDTree

import phasecurvefit as pcf
from phasecurvefit._src.nn.result import (
    _compact,
    _decode_track,
    _encode_to_result,
    _fill_zero_rows,
    _mask_ends,
    _track_range,
    _trim_ends,
)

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


@pytest.mark.parametrize("n", [5, 14, 25, 60, 400, 1500])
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

    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def decode(self, gamma, **_):
        return {"x": self.scale * jnp.cos(gamma), "y": self.scale * jnp.sin(gamma)}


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


class _ClippedArc:
    """An arc whose decoder clips gamma, so the ends are runs of repeated points."""

    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def decode(self, gamma, **_):
        g = jnp.clip(gamma, 0.4, 1.1)
        return {"x": self.scale * jnp.cos(g), "y": self.scale * jnp.sin(g)}


def _arc_tracers(seed: int, n: int = 300, scale: float = 1.0):
    rng = np.random.default_rng(seed)
    gamma = jnp.asarray(np.sort(rng.uniform(0.0, 1.5, n)))
    r = scale * (1.0 + 0.03 * rng.standard_normal(n))
    ang = np.asarray(gamma)
    pos = {"x": jnp.asarray(r * np.cos(ang)), "y": jnp.asarray(r * np.sin(ang))}
    return pos, gamma, jnp.ones(n, bool), jnp.asarray(rng.uniform(0.2, 1.0, n))


@pytest.mark.parametrize("ends", ["half_max", "mask"])
@pytest.mark.parametrize("seed", range(6))
def test_repeated_track_points_extend_the_track(ends, seed):
    """Plateaus in the decoded track (a clipped or running-mean decoder).

    This is deliberately not parity with the NumPy version. There, a tracer
    projected onto a repeated point had a zero tangent or a nonzero one
    depending on which of the equal points the KD-tree returned. Here such a
    point takes the tangent of the nearest point that has one, so tracers past
    the end of the track extend it, as they do for any other track. The range
    can therefore reach further than the old one, never less far, and stays in
    the span of the members' gamma.
    """
    pos, gamma, member, weights = _arc_tracers(seed)
    old = track_range(_ClippedArc(), pos, gamma, member, weights, ends=ends)
    lo, hi = (
        float(x)
        for x in _track_range(_ClippedArc(), pos, gamma, member, weights, ends=ends)  # type: ignore[arg-type]  # a stand-in with only ``decode``
    )
    assert lo <= old[0] + 2e-3
    assert hi >= old[1] - 2e-3
    assert float(gamma.min()) - 1e-6 <= lo < hi <= float(gamma.max()) + 1e-6


@pytest.mark.parametrize("ends", ["half_max", "mask"])
@pytest.mark.parametrize("scale", [1e21, 1e-25])
def test_track_range_does_not_depend_on_units(ends, scale):
    """Positions in units where float32 squares would overflow or underflow."""
    ref = _arc_tracers(1)
    pos, gamma, member, weights = _arc_tracers(1, scale=scale)
    want = _track_range(_Arc(), ref[0], gamma, member, weights, ends=ends)  # type: ignore[arg-type]  # a stand-in with only ``decode``
    got = _track_range(_Arc(scale), pos, gamma, member, weights, ends=ends)  # type: ignore[arg-type]  # a stand-in with only ``decode``
    np.testing.assert_allclose(
        [float(x) for x in got], [float(x) for x in want], atol=2e-3
    )


@pytest.mark.parametrize("ends", ["half_max", "mask"])
def test_track_range_gradient_is_finite_at_repeated_points(ends):
    """Repeated points and padding are zero-length steps: no gradient to the norm."""
    pos, gamma, member, weights = _arc_tracers(2)

    def total(scale):
        out = _track_range(_ClippedArc(scale), pos, gamma, member, weights, ends=ends)  # type: ignore[arg-type]  # a stand-in with only ``decode``
        return sum(out)

    assert jnp.isfinite(jax.grad(total)(1.0))


class TestIndices:
    """`_encode_to_result` lists the members by gamma, then pads with -1."""

    @pytest.fixture(scope="class")
    @classmethod
    def encoded(cls):
        """Build an untrained model and tracers to encode with it."""
        pos = {
            "x": jnp.linspace(0.0, 1.0, 30),
            "y": jnp.sin(jnp.linspace(0.0, 3.0, 30)),
        }
        vel = {k: jnp.ones_like(v) for k, v in pos.items()}
        normalizer = pcf.nn.StandardScalerNormalizer(pos, vel)
        model = pcf.nn.PathAutoencoder.make(
            normalizer=normalizer, gamma_range=(-1.0, 1.0), key=jax.random.key(0)
        )
        return model, pos, vel

    @pytest.mark.parametrize("threshold", [0.0, 0.5, 1.5])
    def test_members_by_gamma_then_padding(self, encoded, threshold):
        """Members first in increasing gamma, each once, then only -1."""
        model, pos, vel = encoded
        res = _encode_to_result(
            model, pos, vel, prob_threshold=threshold, gamma_range=(-1.0, 1.0)
        )
        idx = np.asarray(res.indices)
        n_member = int(np.sum(np.asarray(res.membership_prob) >= threshold))
        assert idx.shape == (30,)
        members = set(np.flatnonzero(np.asarray(res.membership_prob) >= threshold))
        assert set(idx[:n_member].tolist()) == members
        assert np.all(idx[:n_member] >= 0)
        assert np.all(idx[n_member:] == -1)
        gam = np.asarray(res.gamma)[idx[:n_member]]
        assert np.all(np.diff(gam) >= 0)
        assert len(set(idx[:n_member].tolist())) == n_member

    def test_threshold_sets_the_count(self, encoded):
        """A threshold of 0 keeps every tracer, above 1 keeps none."""
        model, pos, vel = encoded
        rng = (-1.0, 1.0)
        every = _encode_to_result(model, pos, vel, prob_threshold=0.0, gamma_range=rng)
        none = _encode_to_result(model, pos, vel, prob_threshold=1.5, gamma_range=rng)
        assert np.sum(np.asarray(every.indices) >= 0) == 30
        assert np.sum(np.asarray(none.indices) >= 0) == 0


def test_a_track_too_long_for_the_dtype_falls_back_to_the_members_span():
    """If the track's extent overflows, the range is the members' span, not NaN."""

    class Huge:
        def decode(self, gamma, **_):
            return {"x": (gamma - 1.0) * 3e38, "y": jnp.zeros_like(gamma)}

    gamma = jnp.linspace(0.011, 2.0, 40)
    pos = {"x": (gamma - 1.0) * 3e38, "y": jnp.zeros(40)}
    lo, hi = _track_range(Huge(), pos, gamma, jnp.ones(40, bool), None)  # type: ignore[arg-type]  # a stand-in with only ``decode``
    assert (float(lo), float(hi)) == pytest.approx((0.011, 2.0))


@pytest.mark.parametrize("ends", ["half_max", "mask"])
@pytest.mark.parametrize("decoder", [_Arc, _ClippedArc])
def test_track_range_traces_like_eager(ends, decoder):
    """`_track_range` is one code path: jit and eager agree."""
    pos, gamma, member, weights = _arc_tracers(3)
    model = decoder()

    def run(pos, gamma, member, weights):
        return _track_range(model, pos, gamma, member, weights, ends=ends)

    eager = run(pos, gamma, member, weights)
    traced = jax.jit(run)(pos, gamma, member, weights)
    np.testing.assert_allclose(
        [float(x) for x in traced], [float(x) for x in eager], atol=1e-5
    )


def test_compact_moves_the_selected_to_the_front():
    """The wanted entries come first in order, then the last one repeats."""
    mask = jnp.asarray([False, True, False, True, True, False])
    idx, n = _compact(mask)
    assert int(n) == 3
    assert idx.tolist() == [1, 3, 4, 4, 4, 4]
    assert jax.jit(_compact)(mask)[0].tolist() == idx.tolist()


def test_fill_zero_rows_takes_the_nearest_earlier_row():
    """Zero rows copy the row before them, or the first one after at the start."""
    v = jnp.asarray([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])
    out = _fill_zero_rows(v)
    assert out.tolist() == [[1, 0], [1, 0], [1, 0], [1, 0], [0, 1]]
    assert _fill_zero_rows(jnp.zeros((3, 2))).tolist() == [[0, 0]] * 3


def test_length_along_a_plateau_is_exactly_constant():
    """Repeated points add exactly 0, which ``jnp.cumsum`` does not guarantee."""
    pos, gamma, *_ = _arc_tracers(0)
    track = _decode_track(_ClippedArc(), ["x", "y"], jnp.asarray(0.4), jnp.asarray(1.4))  # type: ignore[arg-type]  # a stand-in with only ``decode``
    on_plateau = np.asarray(track.grid) >= 1.1
    s = np.asarray(track.s)
    assert on_plateau.sum() > 50
    assert np.unique(s[on_plateau]).size <= 2  # the first point of it, then constant
    assert np.all(np.diff(s) >= 0)


@pytest.mark.parametrize("ends", ["half_max", "mask"])
def test_track_range_gradient_is_finite_without_members(ends):
    """With no members the trimmed ends are unused, but must not be NaN."""
    pos, gamma, _, weights = _arc_tracers(4)
    none = jnp.zeros(gamma.shape, bool)

    def total(g):
        return sum(_track_range(_Arc(), pos, g, none, weights, ends=ends))  # type: ignore[arg-type]  # a stand-in with only ``decode``

    assert jnp.isfinite(jax.grad(total)(gamma)).all()


class _AllNaN:
    """A decoder whose track has no finite point."""

    def decode(self, gamma, **_):
        return {"x": jnp.full_like(gamma, jnp.nan), "y": jnp.full_like(gamma, jnp.nan)}


@pytest.mark.parametrize("ends", ["half_max", "mask"])
def test_track_range_gradient_is_finite_without_a_finite_track(ends):
    """A track with no finite point falls back to the members' span, with a finite gradient."""
    pos, gamma, member, weights = _arc_tracers(4)

    def total(g):
        return sum(_track_range(_AllNaN(), pos, g, member, weights, ends=ends))  # type: ignore[arg-type]  # a stand-in with only ``decode``

    assert jnp.isfinite(total(gamma))
    assert jnp.isfinite(jax.grad(total)(gamma)).all()
