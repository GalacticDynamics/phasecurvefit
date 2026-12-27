"""Tests for RidgeOrderer, against images and point clouds of a known arc.

The oracle is a half circle of radius 1: a backbone on the curve has radius 1
everywhere, and one that covers it runs from angle ~0 to ~pi.
"""

import jax
import jax.numpy as jnp
import jaxknn
import numpy as np
import pytest

import phasecurvefit as pcf
from phasecurvefit._src.orderers import ridge
from phasecurvefit._src.orderers.ridge import (
    _density,
    _estimate_bandwidth,
    _project_onto,
    _ridge,
    _smooth_path,
    _subsample,
)


def _arc_image(*, uniform: bool = False, gap: bool = False):
    """Pixels of a half circle of radius 1, as samples weighted by density.

    ``uniform`` gives a segmentation map (weight 1 within 0.15 of the curve),
    otherwise the density is a Gaussian of width 0.1 across it. ``gap`` halves
    the density over a stretch around the top of the arc.
    """
    g = jnp.linspace(-1.5, 1.5, 61)
    X, Y = jnp.meshgrid(g, g)
    R = jnp.hypot(X, Y)
    if uniform:
        image = (jnp.abs(R - 1.0) < 0.15) * 1.0
    else:
        image = jnp.exp(-((R - 1.0) ** 2) / (2 * 0.1**2))
    image = image * (Y > 0)
    if gap:
        image = image * (1.0 - 0.5 * (jnp.abs(X) < 0.3))
    keep = image.ravel() > 0.05
    pos = {"x": X.ravel()[keep], "y": Y.ravel()[keep]}
    vel = jax.tree.map(jnp.zeros_like, pos)
    return pos, vel, image.ravel()[keep]


def _radius_err(backbone):
    return np.abs(np.hypot(backbone["x"], backbone["y"]) - 1.0)


def _angle_span(backbone):
    ang = np.arctan2(backbone["y"], backbone["x"])
    return float(np.max(ang) - np.min(ang))


@pytest.fixture
def small_caps(monkeypatch):
    """Patch the subsample caps, with the jit caches cleared around the patch.

    The caps are read while tracing, and jit's cache does not key on module
    globals: without this, a call compiled earlier with the real caps would
    make a cap test pass without testing anything.
    """

    def patch(ridge_cap=None, estimate_cap=None):
        if ridge_cap is not None:
            monkeypatch.setattr(ridge, "_N_RIDGE", ridge_cap)
        if estimate_cap is not None:
            monkeypatch.setattr(ridge, "_N_ESTIMATE", estimate_cap)
        jax.clear_caches()

    yield patch
    monkeypatch.undo()
    jax.clear_caches()


class TestRidgeOrderer:
    """RidgeOrderer finds the centre line of images and point clouds."""

    def test_blurred_image(self):
        """A blurred arc: the backbone follows the curve from end to end."""
        pos, vel, w = _arc_image()
        result = pcf.order(
            pos, vel, pcf.orderers.RidgeOrderer(bandwidth=0.1), weights=w
        )
        assert float(np.median(_radius_err(result.backbone))) < 0.03
        assert _angle_span(result.backbone) > 0.9 * np.pi

    def test_uniform_image(self):
        """A segmentation map: the ridge of the smoothed mask is the centre line."""
        pos, vel, w = _arc_image(uniform=True)
        result = pcf.order(
            pos, vel, pcf.orderers.RidgeOrderer(bandwidth=0.1), weights=w
        )
        assert float(np.median(_radius_err(result.backbone))) < 0.03
        assert _angle_span(result.backbone) > 0.9 * np.pi

    def test_gap_is_bridged(self):
        """A stretch at half density does not split the backbone."""
        pos, vel, w = _arc_image(gap=True)
        result = pcf.order(
            pos, vel, pcf.orderers.RidgeOrderer(bandwidth=0.1), weights=w
        )
        assert _angle_span(result.backbone) > 0.9 * np.pi

    def test_point_cloud(self):
        """Unweighted noisy samples along the arc work too."""
        key_a, key_r = jax.random.split(jax.random.key(0))
        ang = jax.random.uniform(key_a, (400,), minval=0.0, maxval=jnp.pi)
        rad = 1.0 + 0.05 * jax.random.normal(key_r, (400,))
        pos = {"x": rad * jnp.cos(ang), "y": rad * jnp.sin(ang)}
        vel = jax.tree.map(jnp.zeros_like, pos)
        result = pcf.order(pos, vel, pcf.orderers.RidgeOrderer(bandwidth=0.1))
        assert float(np.median(_radius_err(result.backbone))) < 0.03
        assert result.weights is None

    def test_duplicates_count_like_weight(self):
        """In the density, a sample given twice counts like one of double weight."""
        pts = jnp.array([[0.0, 0.0], [0.05, 0.0], [0.1, 0.0], [0.15, 0.0]])
        w = jnp.array([1.0, 2.0, 1.0, 1.0])
        h = jnp.asarray(0.05)
        dup = jnp.vstack([pts, pts[jnp.array([1])]])  # sample 1 twice, weight 1
        np.testing.assert_allclose(
            _density(dup, jnp.ones(5), h)[:4], _density(pts, w, h), rtol=1e-6
        )

    def test_duplicated_samples(self):
        """An image with every third pixel given twice still finds the arc."""
        pos, vel, w = _arc_image()
        dup = np.arange(0, w.shape[0], 3)

        def cat(a):
            return jnp.concat([a, a[dup]])

        result = pcf.order(
            jax.tree.map(cat, pos),
            jax.tree.map(cat, vel),
            pcf.orderers.RidgeOrderer(bandwidth=0.1),
            weights=cat(w),
        )
        assert float(np.median(_radius_err(result.backbone))) < 0.03
        assert _angle_span(result.backbone) > 0.9 * np.pi

    @pytest.mark.parametrize("n", [0, 1])
    def test_too_few_samples(self, n):
        """With fewer than 2 samples the ordering is the identity, as for the MST."""
        pos = {"x": jnp.arange(n, dtype=float), "y": jnp.zeros(n)}
        vel = jax.tree.map(jnp.zeros_like, pos)
        result = pcf.order(pos, vel, pcf.orderers.RidgeOrderer(bandwidth=0.1))
        np.testing.assert_array_equal(result.indices, np.arange(n))
        np.testing.assert_array_equal(result.chord, np.zeros(n))

    def test_single_vertex_path(self):
        """A path of one vertex gives a backbone of that vertex, every chord 0."""
        pts = jnp.array([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0]])
        backbone = _smooth_path(pts[jnp.array([1, 1, 1])], jnp.array(1), jnp.array(0.1))
        chord, _ = _project_onto(backbone, pts)
        np.testing.assert_array_equal(backbone, np.broadcast_to(pts[1], (512, 2)))
        np.testing.assert_array_equal(chord, np.zeros(3))

    def test_backbone_has_512_vertices(self):
        """The backbone is resampled to 512 vertices, evenly spaced in arc length."""
        pos, vel, w = _arc_image()
        result = pcf.order(
            pos, vel, pcf.orderers.RidgeOrderer(bandwidth=0.1), weights=w
        )
        bb = np.stack([result.backbone["x"], result.backbone["y"]], axis=1)
        assert bb.shape == (512, 2)
        step = np.linalg.norm(np.diff(bb, axis=0), axis=1)
        # Equal in arc length, so a chord across a smoothed corner is a bit shorter.
        np.testing.assert_allclose(step, np.median(step), rtol=0.02)

    def test_padding_does_not_change_the_answer(self):
        """More far, weightless padding leaves the real samples' chords alone."""
        key_a, key_r = jax.random.split(jax.random.key(1))
        ang = jax.random.uniform(key_a, (90,), minval=0.0, maxval=jnp.pi)
        rad = 1.0 + 0.05 * jax.random.normal(key_r, (90,))
        pts = jnp.stack([rad * jnp.cos(ang), rad * jnp.sin(ang)], axis=1)
        chords = []
        for m in (96, 128):  # the bucket of 90, and one size up
            pad = jnp.full((m - 90, 2), 10.0) + jnp.arange(m - 90.0)[:, None]
            padded = jnp.concat([pts, pad])
            bb, _ = _ridge(
                padded,
                jnp.concat([jnp.ones(90), jnp.zeros(m - 90)]),
                jnp.arange(m) < 90,
                None,
                jax.random.key(0),
                k=8,
                core=0.2,
                trim=0.5,
            )
            chords.append(_project_onto(bb, padded)[0][:90])
        np.testing.assert_allclose(chords[0], chords[1], rtol=1e-4, atol=1e-5)

    def test_grad_is_zero_when_the_backbone_has_no_length(self):
        """With every sample at one point there is no tangent: grad 0, not NaN."""
        orderer = pcf.orderers.RidgeOrderer(bandwidth=0.1)

        def total(x):
            q = {"x": x, "y": jnp.full(6, -0.2)}
            chord = pcf.order(q, q, orderer).chord
            assert chord is not None
            return jnp.sum(chord)

        grad = jax.grad(total)(jnp.full(6, 0.3))
        np.testing.assert_array_equal(grad, jnp.zeros(6))

    def test_far_zero_weight_samples_change_nothing(self):
        """Zero-weight samples count as dropped, in the extent and scale too."""
        t = jnp.linspace(0.0, 3.0, 300)
        noise = 0.02 * jax.random.normal(jax.random.key(1), (300,))
        q = {"x": t, "y": jnp.sin(t) + noise}
        orderer = pcf.orderers.RidgeOrderer()
        want = pcf.order(q, q, orderer, weights=jnp.ones(300)).chord
        far = {k: jnp.concat([v, jnp.array([-1e6, 1e6])]) for k, v in q.items()}
        w = jnp.concat([jnp.ones(300), jnp.zeros(2)])
        got = pcf.order(far, far, orderer, weights=w).chord
        assert want is not None
        assert got is not None
        np.testing.assert_allclose(got[:300], want, rtol=1e-5, atol=1e-6)

    def test_zero_weights_and_padding_across_the_cap(self, small_caps):
        """Zero weights give the same answer whether the bucket is under the cap.

        The decision to subsample looks at the padded size, so zero-weight
        samples must be dropped on both sides of it, not only past it.
        """
        small_caps(ridge_cap=100, estimate_cap=60)
        key_a, key_r, key_w = jax.random.split(jax.random.key(2), 3)
        ang = jax.random.uniform(key_a, (90,), minval=0.0, maxval=jnp.pi)
        rad = 1.0 + 0.05 * jax.random.normal(key_r, (90,))
        pts = jnp.stack([rad * jnp.cos(ang), rad * jnp.sin(ang)], axis=1)
        w = jnp.where(jax.random.uniform(key_w, (90,)) < 0.3, 0.0, 1.0)
        chords = []
        for m in (96, 128):  # under the patched cap of 100, and over it
            padded = jnp.concat([pts, jaxknn.far_rows(pts, m - 90)])
            bb, _ = _ridge(
                padded,
                jnp.concat([w, jnp.zeros(m - 90)]),
                jnp.arange(m) < 90,
                jnp.asarray(0.3),
                jax.random.key(0),
                k=8,
                core=0.2,
                trim=0.5,
            )
            chords.append(_project_onto(bb, pts)[0])
        np.testing.assert_allclose(chords[0], chords[1], rtol=1e-4, atol=1e-5)

    def test_result_contract(self):
        """Every sample is ordered, by its chord, and the weights are carried."""
        pos, vel, w = _arc_image()
        result = pcf.order(
            pos, vel, pcf.orderers.RidgeOrderer(bandwidth=0.1), weights=w
        )
        n = w.shape[0]
        assert int(result.n_visited) == n
        np.testing.assert_array_equal(np.sort(result.indices), np.arange(n))
        assert bool(jnp.all(jnp.diff(result.chord[result.indices]) >= 0))
        np.testing.assert_allclose(result.weights, w)
        assert result.gamma_range == (-1.0, 1.0)
        assert not result.velocity_aware

    def test_seeds_a_som(self):
        """``RidgeOrderer | SOMOrderer`` refines the weighted centre line."""
        pos, vel, w = _arc_image()
        chain = pcf.orderers.RidgeOrderer(bandwidth=0.1) | pcf.orderers.SOMOrderer(
            n_prototypes=20, metric=pcf.metrics.SpatialDistanceMetric()
        )
        result = pcf.order(pos, vel, chain, weights=w)
        assert float(np.median(_radius_err(result.backbone))) < 0.02
        assert int(result.n_visited) == w.shape[0]


def _soft_arc(seed: int = 0):
    """Make a soft mask on the arc: widening, brighter in one stretch, noisy.

    Like a segmentation probability map: the weight falls from the arc to 0 at
    the edge, the half-width grows from 0.1 to 0.2 along the arc, and every
    pixel carries 30% multiplicative noise.
    """
    g = jnp.linspace(-1.5, 1.5, 61)
    X, Y = jnp.meshgrid(g, g)
    theta = jnp.arctan2(Y, X)
    half_width = 0.1 + 0.1 * theta / jnp.pi
    across = jnp.clip(1.0 - ((jnp.hypot(X, Y) - 1.0) / half_width) ** 2, 0.0)
    along = 1.0 + 0.5 * jnp.exp(-0.5 * ((theta - 1.0) / 0.3) ** 2)
    noise = jax.random.lognormal(jax.random.key(seed), 0.3, X.shape)
    image = (along * across * noise * (Y > 0)).ravel()
    keep = image > 0
    pos = {"x": X.ravel()[keep], "y": Y.ravel()[keep]}
    return pos, jax.tree.map(jnp.zeros_like, pos), image[keep]


def _estimate(pos, w):
    pts = jnp.stack([jnp.asarray(pos[c]) for c in sorted(pos)], axis=1)
    return float(_estimate_bandwidth(pts, jnp.asarray(w), k=8, core=0.2, trim=0.5))


class TestBandwidthEstimate:
    """With ``bandwidth=None`` the width is estimated from the data."""

    def test_blurred_width(self):
        """A Gaussian blur of sigma 0.1 gives a bandwidth of about 0.1."""
        pos, _, w = _arc_image()
        h = _estimate(pos, w)
        assert h > 0.08
        assert h < 0.12

    def test_uniform_width(self):
        """A uniform band of half-width r gives about its RMS, r / sqrt(3)."""
        pos, _, w = _arc_image(uniform=True)
        h = _estimate(pos, w)  # r / sqrt(3) = 0.087
        assert h > 0.07
        assert h < 0.12

    def test_point_cloud_width(self):
        """Samples scattered by 0.05 about the arc give about 0.05."""
        key_a, key_r = jax.random.split(jax.random.key(0))
        ang = jax.random.uniform(key_a, (400,), minval=0.0, maxval=jnp.pi)
        rad = 1.0 + 0.05 * jax.random.normal(key_r, (400,))
        pos = {"x": rad * jnp.cos(ang), "y": rad * jnp.sin(ang)}
        h = _estimate(pos, jnp.ones(400))
        assert h > 0.04
        assert h < 0.065

    def test_subsample_matches(self):
        """An image too large to estimate on in full gives the same width."""
        g = jnp.linspace(-1.5, 1.5, 151)
        X, Y = jnp.meshgrid(g, g)
        R = jnp.hypot(X, Y)
        image = (jnp.exp(-((R - 1.0) ** 2) / (2 * 0.1**2)) * (Y > 0)).ravel()
        keep = image > 0.05
        assert int(keep.sum()) > 2000  # past the subsample limit
        pos = {"x": X.ravel()[keep], "y": Y.ravel()[keep]}
        coarse, _, w = _arc_image()
        assert _estimate(pos, image[keep]) == pytest.approx(
            _estimate(coarse, w), rel=0.1
        )

    def test_collinear_floor(self):
        """Samples exactly on a line still get a positive width."""
        pos = {"x": jnp.linspace(0.0, 1.0, 50), "y": jnp.zeros(50)}
        assert _estimate(pos, jnp.ones(50)) >= 0.99 / 49  # the spacing, to rounding

    @pytest.mark.parametrize(
        "x",
        [np.zeros(6), np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])],
        ids=["all-coincident", "mostly-duplicates"],
    )
    def test_never_zero(self, x):
        """Coincident samples never give a zero bandwidth (it is divided by)."""
        pos = {"x": jnp.asarray(x), "y": jnp.zeros(6)}
        assert _estimate(pos, jnp.ones(6)) > 0
        result = pcf.order(
            pos, jax.tree.map(jnp.zeros_like, pos), pcf.orderers.RidgeOrderer()
        )
        assert result.chord is not None
        assert bool(jnp.all(jnp.isfinite(result.chord)))

    def test_half_the_samples_weightless(self):
        """Only samples with weight are drawn for the subsample."""
        n = 4002  # stride 2 for the 2000-sample subsample
        x = np.linspace(0.0, 10.0, n)
        pts = np.stack([x, 0.05 * np.sin(37.0 * x)], axis=1)
        w = np.tile([0.0, 1.0], n // 2)  # every other sample weightless
        h = _estimate_bandwidth(
            jnp.asarray(pts), jnp.asarray(w), k=8, core=0.2, trim=0.5
        )
        assert np.isfinite(h)
        assert h > 0

    def test_stops_after_max_iter(self):
        """An estimate cut off before converging still returns a positive width."""
        pos, _, w = _arc_image()
        pts = jnp.stack([jnp.asarray(pos[c]) for c in sorted(pos)], axis=1)
        h = _estimate_bandwidth(
            pts, jnp.asarray(w), k=8, core=0.2, trim=0.5, max_iter=1
        )
        assert float(h) > _estimate(pos, w)  # one round from the wide start: still wide

    def test_every_sample_duplicated(self):
        """With every gap between neighbours 0, the floor comes from the extent."""
        x = np.repeat(np.linspace(0.0, 1.0, 10), 2)  # each sample twice
        pos = {"x": jnp.asarray(x), "y": jnp.zeros(20)}
        assert _estimate(pos, jnp.ones(20)) > 0

    def test_subsample_keeps_weighted_samples(self):
        """With fewer weighted samples than the cap, all of them are kept.

        The subsample has a static size, so the rest of it is padding: far from
        the data and marked invalid, so it takes no real sample's kNN slot.
        """
        pts = jnp.arange(20.0).reshape(10, 2)
        w = jnp.array([0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0])
        sub_pts, sub_w, sub_valid = _subsample(pts, w, 5)
        assert sub_pts.shape == (5, 2)
        np.testing.assert_array_equal(jnp.sort(sub_w[sub_valid]), [1.0, 2.0, 3.0])
        assert int(jnp.sum(sub_valid)) == 3
        np.testing.assert_array_equal(sub_pts[sub_valid], pts[jnp.array([1, 3, 6])])
        assert float(jnp.min(sub_pts[~sub_valid, 0])) > float(jnp.max(pts[:, 0]))
        valid = jnp.arange(10) < 7  # the last three are padding
        _, sub_w, sub_valid = _subsample(pts, w, 7, valid)
        np.testing.assert_array_equal(jnp.sort(sub_w), jnp.sort(w[:7]))
        assert int(jnp.sum(sub_valid)) == 3

    def test_sparse_image_estimate_ignores_empty_pixels(self, small_caps):
        """Past the cap, empty pixels do not fill the subsample and widen h.

        A U-shaped stream, 3 px wide, in a mostly empty image. The cap is
        lowered so the image (3600 px) is over it and the stream (285 px) is not.
        """
        small_caps(estimate_cap=400)
        yy, xx = np.mgrid[0:60, 0:60]
        img = np.zeros((60, 60), np.float32)
        img[10:50, 15:18] = img[10:50, 27:30] = img[10:13, 15:30] = 1
        pts = jnp.asarray(np.c_[xx.ravel(), yy.ravel()], jnp.float32)
        w = jnp.asarray(img.ravel())
        on = w > 0
        key = jax.random.key(0)
        h_all = _estimate_bandwidth(pts, w, None, key, k=8, core=0.2, trim=0.5)
        h_on = _estimate_bandwidth(pts[on], w[on], None, key, k=8, core=0.2, trim=0.5)
        np.testing.assert_allclose(h_all, h_on, rtol=0.3)

    @pytest.mark.parametrize("scale", [1e-20, 1e18])
    def test_far_from_unit_scale(self, scale):
        """float32 data at any scale orders as at unit scale (100 pads to 128)."""
        t = jnp.linspace(0.0, jnp.pi, 100, dtype=jnp.float32)
        pos = {"x": jnp.cos(t), "y": jnp.sin(t)}
        vel = jax.tree.map(jnp.zeros_like, pos)
        unit = pcf.order(pos, vel, pcf.orderers.RidgeOrderer())
        scaled = pcf.order(
            jax.tree.map(lambda a: a * scale, pos), vel, pcf.orderers.RidgeOrderer()
        )
        np.testing.assert_array_equal(scaled.indices, unit.indices)
        np.testing.assert_allclose(
            scaled.chord / scale, unit.chord, rtol=1e-4, atol=1e-5
        )

    @pytest.mark.parametrize("scale", [1e-30, 1e37])  # 1e-37 w is subnormal
    def test_weight_scale_changes_nothing(self, scale):
        """Only relative weights matter, even where float32 sums over/underflow."""
        pos, vel, w = _arc_image()
        w = w.astype(jnp.float32)
        unit = pcf.order(pos, vel, pcf.orderers.RidgeOrderer(), weights=w)
        scaled = pcf.order(pos, vel, pcf.orderers.RidgeOrderer(), weights=w * scale)
        np.testing.assert_allclose(scaled.chord, unit.chord, rtol=1e-4, atol=1e-5)

    def test_padding_never_joins_the_core(self):
        """A bandwidth a few times the data's span still leaves the padding out.

        The padding must not join the dense core or the backbone; if it did,
        the chord on this line would run out towards it.
        """
        n = 100
        pts = jnp.stack([jnp.linspace(0.0, 1.0, n), jnp.zeros(n)], axis=1)
        w = jnp.ones(n)
        h = jnp.asarray(5.0)
        key = jax.random.key(0)
        kw = {"k": 8, "core": 0.2, "trim": 0.5}  # the defaults
        bb, _ = _ridge(pts, w, jnp.ones(n, bool), h, key, **kw)
        chord = _project_onto(bb, pts)[0]
        pad = jaxknn.far_rows(pts, 28)
        bb_pad, _ = _ridge(
            jnp.concat([pts, pad]),
            jnp.concat([w, jnp.zeros(28)]),
            jnp.arange(n + 28) < n,
            h,
            key,
            **kw,
        )
        # Not bit-identical: the density is nearly flat here, and summing over
        # 128 rows instead of 100 rounds differently and flips a near-tie
        # between shortest paths (about 1e-3 in the chord). The leak was 1.6.
        chord_pad = _project_onto(bb_pad, pts)[0]
        np.testing.assert_allclose(chord_pad, chord, atol=2e-3)
        assert float(jnp.max(bb_pad[:, 0])) <= 1.0 + 1e-6

    def test_subsample_ignores_padding(self):
        """A sample's draw depends on its index, not on how far it is padded."""
        pts = jnp.arange(40.0).reshape(20, 2)
        w = jnp.ones(20)
        sub, _, _ = _subsample(pts, w, 8)
        padded = jnp.concat([pts, jnp.full((12, 2), 1e3)])
        sub_pad, _, _ = _subsample(
            padded, jnp.concat([w, jnp.zeros(12)]), 8, jnp.arange(32) < 20
        )
        np.testing.assert_array_equal(sub, sub_pad)

    def test_large_image_is_subsampled(self):
        """Past 10 000 pixels the backbone uses a subsample; every pixel is ordered.

        The error depends on which pixels the subsample draws: over 20 draws it
        is 0.017 +- 0.004 and reaches 0.024, the same in float32 and float64.
        So the threshold applies to the median over five seeds, where one
        unlucky draw can't fail it and one lucky draw can't hide a regression.
        The key is an argument of the compiled code, so this compiles once.
        """
        g = jnp.linspace(-1.5, 1.5, 301)
        X, Y = jnp.meshgrid(g, g)
        R = jnp.hypot(X, Y)
        image = (jnp.exp(-((R - 1.0) ** 2) / (2 * 0.1**2)) * (Y > 0)).ravel()
        keep = image > 0.05
        assert int(keep.sum()) > 10_000
        pos = {"x": X.ravel()[keep], "y": Y.ravel()[keep]}
        vel = jax.tree.map(jnp.zeros_like, pos)
        errs = []
        for seed in range(5):
            result = pcf.order(
                pos,
                vel,
                pcf.orderers.RidgeOrderer(),
                key=jax.random.key(seed),
                weights=image[keep],
            )
            assert result.chord is not None
            assert result.chord.shape == (int(keep.sum()),)
            errs.append(float(np.median(_radius_err(result.backbone))))
        # Distinct draws: fails if the subsample stops using the seed.
        assert len(set(errs)) > 1
        assert np.median(errs) < 0.03

    def test_soft_mask(self):
        """A widening, noisy probability map still finds the arc by default."""
        pos, vel, w = _soft_arc()
        result = pcf.order(pos, vel, pcf.orderers.RidgeOrderer(), weights=w)
        assert float(np.median(_radius_err(result.backbone))) < 0.03
        assert _angle_span(result.backbone) > 0.85 * np.pi


class TestRidgeOrdererValidation:
    """Bad configuration and inputs raise."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"bandwidth": 0.0},
            {"bandwidth": jnp.array(-0.1)},
            {"bandwidth": np.inf},
            {"bandwidth": np.nan},
            {"bandwidth": jnp.array([0.1, 0.2])},
            {"bandwidth": 0.1, "k": 0},
            {"bandwidth": 0.1, "core": 0.0},
            {"bandwidth": 0.1, "trim": 1.5},
        ],
    )
    def test_bad_config(self, kwargs):
        """Non-positive bandwidth, k < 1, and fractions outside (0, 1] raise."""
        with pytest.raises(ValueError, match="must be"):
            pcf.orderers.RidgeOrderer(**kwargs)

    def test_output_dtype_follows_positions(self):
        """Under 64-bit JAX, float32 positions still give float32 outputs."""
        pos, vel, w = _arc_image()
        with jax.enable_x64(new_val=True):
            result = pcf.order(
                pos, vel, pcf.orderers.RidgeOrderer(bandwidth=0.1), weights=w
            )
        assert result.chord is not None
        assert result.chord.dtype == jnp.float32
        assert result.backbone is not None
        assert jnp.asarray(result.backbone["x"]).dtype == jnp.float32

    def test_integer_positions(self):
        """Integer pixel indices give a float, fractional chord."""
        pos, vel, w = _arc_image()
        idx = {k: jnp.round((v + 1.5) / 0.05).astype(jnp.int32) for k, v in pos.items()}
        result = pcf.order(
            idx, vel, pcf.orderers.RidgeOrderer(bandwidth=2.0), weights=w
        )
        assert result.chord is not None
        assert jnp.issubdtype(result.chord.dtype, jnp.floating)
        assert bool(jnp.any(result.chord != jnp.round(result.chord)))

    def test_bad_weights(self):
        """Weights of the wrong length raise."""
        pos, vel, w = _arc_image()
        with pytest.raises(ValueError, match="shape"):
            pcf.order(
                pos, vel, pcf.orderers.RidgeOrderer(bandwidth=0.1), weights=w[:-1]
            )


class TestRidgeOrdererTransforms:
    """The ridge orderer traces under jit, vmap and grad."""

    def test_jit_matches_eager(self):
        """A jitted call gives the eager answer."""
        pos, vel, w = _arc_image()
        orderer = pcf.orderers.RidgeOrderer()
        eager = pcf.order(pos, vel, orderer, weights=w)
        traced = jax.jit(lambda q, p, w: pcf.order(q, p, orderer, weights=w))(
            pos, vel, w
        )
        np.testing.assert_allclose(traced.chord, eager.chord, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            traced.backbone["x"], eager.backbone["x"], rtol=1e-5, atol=1e-5
        )

    def test_vmap_matches_one_at_a_time(self):
        """Vmapping over point clouds gives each cloud's own answer."""
        keys = jax.random.split(jax.random.key(2), 3)

        def cloud(key):
            key_a, key_r = jax.random.split(key)
            ang = jax.random.uniform(key_a, (200,), minval=0.0, maxval=jnp.pi)
            rad = 1.0 + 0.05 * jax.random.normal(key_r, (200,))
            return {"x": rad * jnp.cos(ang), "y": rad * jnp.sin(ang)}

        orderer = pcf.orderers.RidgeOrderer()

        def chord(q):
            return pcf.order(q, jax.tree.map(jnp.zeros_like, q), orderer).chord

        clouds = jax.vmap(cloud)(keys)
        batched = jax.vmap(chord)(clouds)
        for i in range(3):
            one = chord(jax.tree.map(lambda a, i=i: a[i], clouds))
            np.testing.assert_allclose(batched[i], one, rtol=1e-4, atol=1e-4)

    def test_grad_is_the_unit_tangent(self):
        """The gradient of the chord is the unit tangent: finite, of length 1.

        Along the arc, away from its ends, it is parallel to the circle's own
        tangent ``(-y, x) / r``, oriented the way the chord grows, so a unit
        vector pointing another way, or backwards, fails.
        """
        pos, vel, w = _arc_image()
        orderer = pcf.orderers.RidgeOrderer(bandwidth=0.1)

        def total_chord(x, y):
            q = {"x": x, "y": y}
            return jnp.sum(pcf.order(q, vel, orderer, weights=w).chord)

        chord = pcf.order(pos, vel, orderer, weights=w).chord
        gx, gy = jax.grad(total_chord, argnums=(0, 1))(pos["x"], pos["y"])
        assert bool(jnp.all(jnp.isfinite(gx)))
        np.testing.assert_allclose(jnp.hypot(gx, gy), 1.0, rtol=1e-4)
        x, y = pos["x"], pos["y"]
        r = jnp.hypot(x, y)
        on_arc = (jnp.abs(r - 1.0) < 0.15) & (y > 0.3)
        # The chord runs one way or the other round the circle; orient the
        # tangent the way it grows, so a reversed gradient gives -1.
        angle = jnp.arctan2(y, x)
        sign = jnp.sign(jnp.corrcoef(angle[on_arc], chord[on_arc])[0, 1])
        alignment = (sign * (gx * -y + gy * x) / r)[on_arc]
        # The backbone is a smoothed polyline, not the exact circle, so allow
        # a few degrees; a normal gives about 0 and a reversed tangent -1.
        assert float(jnp.median(alignment)) > 0.99
        assert float(jnp.min(alignment)) > 0.9


class TestRidgeOrdererUnxt:
    """Quantity inputs give the same ordering as the stripped values."""

    def test_bare_bandwidth_is_in_usys_length(self):
        """With Quantity positions, a bare bandwidth is in the usys length unit."""
        u = pytest.importorskip("unxt")
        pos, vel, w = _arc_image()
        q = {k: u.Q(v, "kpc") for k, v in pos.items()}
        p = {k: u.Q(v, "km/s") for k, v in vel.items()}
        meta = pcf.StateMetadata(usys=u.unitsystems.galactic)  # length: kpc
        bare, unitful = (
            pcf.order(
                q,
                p,
                pcf.orderers.RidgeOrderer(bandwidth=bw),
                metadata=meta,
                weights=w,
            )
            for bw in (0.1, u.Q(100.0, "pc"))
        )
        np.testing.assert_allclose(
            u.ustrip("kpc", bare.chord), u.ustrip("kpc", unitful.chord), atol=1e-5
        )

    def test_quantity_matches_plain(self):
        """Positions in kpc with a bandwidth in pc match the bare-number run."""
        u = pytest.importorskip("unxt")
        pos, vel, w = _arc_image()
        plain = pcf.order(pos, vel, pcf.orderers.RidgeOrderer(bandwidth=0.1), weights=w)
        q = {k: u.Q(v, "kpc") for k, v in pos.items()}
        p = {k: u.Q(v, "km/s") for k, v in vel.items()}
        meta = pcf.StateMetadata(usys=u.unitsystems.galactic)
        unitful = pcf.order(
            q,
            p,
            pcf.orderers.RidgeOrderer(bandwidth=u.Q(100.0, "pc")),
            metadata=meta,
            weights=w,
        )
        # Exact order can differ where two samples' chords tie to round-off.
        np.testing.assert_allclose(
            u.ustrip("kpc", unitful.chord), plain.chord, atol=1e-5
        )
        np.testing.assert_allclose(
            u.ustrip("kpc", unitful.backbone["x"]), plain.backbone["x"], atol=1e-5
        )
