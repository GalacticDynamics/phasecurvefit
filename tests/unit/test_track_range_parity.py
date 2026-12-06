"""The jit-able track-range helpers agree with the NumPy ones they replaced.

The NumPy implementations are kept below as the oracle.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phasecurvefit._src.nn.result import _mask_ends, _trim_ends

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
