"""Tests for `StreamDist`, `stream` and the backgrounds."""

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

pytest.importorskip("numpyro")

import numpyro
import numpyro.distributions as dist
from numpyro import handlers
from numpyro.infer import MCMC, NUTS, Predictive
from numpyro.infer.util import log_density
from scipy.special import logsumexp

import phasecurvefit.numpyro as pnp
from phasecurvefit.tracks import Frame, FunctionTrack, HSGPTrack, VelocityTie

LO, HI = -4.0, 4.0


def _arc(g):
    return {"x": jnp.cos(g), "y": jnp.sin(g)}


def _circle(g):
    return _arc(g), {"x": -jnp.sin(g), "y": jnp.cos(g)}


G = jnp.linspace(-1.0, 1.0, 50)
FRAME = Frame.from_data(*_circle(G))
ARC = FunctionTrack(_arc, FRAME, sigma=0.1)
CIRCLE = FunctionTrack(_circle, FRAME, sigma=0.1, sigma_v=0.2)


def _box(d=2):
    return dist.Uniform(jnp.full(d, LO), HI).to_event(1)


def _stars(n=30, d=2, seed=0):
    return jr.uniform(jr.key(seed), (n, d), minval=-2.0, maxval=2.0)


def _brute_force(track, w, *, f, n_grid, err=None):
    """Recompute `log_prob` with NumPy and Python loops."""
    grid = np.linspace(-1, 1, n_grid)
    d = w.shape[1]
    logs = np.array([float(track.log_density(jnp.array(g))) for g in grid])
    logs = logs - logsumexp(logs)
    f = np.broadcast_to(np.asarray(f, dtype=float), w.shape[:1])
    err = np.zeros(w.shape) if err is None else np.asarray(err)
    means = [np.asarray(track.mean(jnp.array(g)), dtype=float) for g in grid]
    sigmas = [np.exp(np.asarray(track.log_sigma(jnp.array(g)))) for g in grid]
    out = []
    for i, row in enumerate(np.asarray(w, dtype=float)):
        terms = []
        for lp, m, s in zip(logs, means, sigmas, strict=True):
            var = s**2 + err[i] ** 2
            terms.append(
                lp - 0.5 * np.sum((row - m) ** 2 / var + np.log(2 * np.pi * var))
            )
        fg = f[i] * np.exp(logsumexp(terms))
        out.append(np.log(fg + (1 - f[i]) * (HI - LO) ** -d))
    return np.array(out)


class TestLogProb:
    """The density of `StreamDist`."""

    @pytest.mark.parametrize("kind", ["position", "phase-space", "hsgp"])
    def test_matches_brute_force(self, kind):
        """`log_prob` equals a NumPy double loop, with per-star f and errors."""
        d = 4 if kind == "phase-space" else 2
        track = {"position": ARC, "phase-space": CIRCLE}.get(kind)
        if track is None:
            one = jnp.ones(4)
            track = HSGPTrack(
                jr.normal(jr.key(1), (4, 6)),
                one,
                0.5 * one,
                FRAME,
                sigma=0.2,
                line_density=True,
                varying_width=True,
            )
        w = _stars(d=d)
        f = jr.uniform(jr.key(2), (30,))
        err = 0.3 * jr.uniform(jr.key(3), (30, d))
        kw = {"err": err[:, :2]} | ({"verr": err[:, 2:]} if d == 4 else {})
        got = pnp.StreamDist(track, f=f, bg=_box(d), n_grid=24, **kw).log_prob(w)
        expected = _brute_force(track, w, f=f, n_grid=24, err=err)
        np.testing.assert_allclose(got, expected, rtol=2e-4, atol=2e-4)

    def test_integrates_to_one(self):
        """The density integrates to 1 over the plane, background included."""
        x = jnp.linspace(-5.0, 5.0, 501)
        w = jnp.stack(jnp.meshgrid(x, x), axis=-1).reshape(-1, 2)
        d = pnp.StreamDist(ARC, f=0.7, bg=_box(), n_grid=32)
        total = jnp.sum(jnp.exp(d.log_prob(w))) * (x[1] - x[0]) ** 2
        np.testing.assert_allclose(total, 1.0, atol=5e-3)

    def test_known_members_and_interlopers(self):
        """F = 1 and f = 0 give the pure components, with finite gradients."""
        w = _stars(2)
        f = jnp.array([1.0, 0.0])
        d = pnp.StreamDist(ARC, f=f, bg=_box())
        np.testing.assert_allclose(d.log_prob(w)[1], -2 * np.log(HI - LO), rtol=1e-5)
        np.testing.assert_allclose(d.membership(w), [1.0, 0.0], atol=1e-6)
        assert bool(jnp.all(jnp.isfinite(d.posterior(w)["gamma_mean"])))
        grad = jax.grad(
            lambda f: jnp.sum(pnp.StreamDist(ARC, f=f, bg=_box()).log_prob(w))
        )(f)
        assert bool(jnp.all(jnp.isfinite(grad)))

    def test_membership_of_an_impossible_star(self):
        """A star that no component can make has probability 0, not NaN."""
        d = pnp.StreamDist(ARC, f=0.0, bg=_box())
        assert float(d.membership(jnp.array([4.5, 4.5]))) == 0.0

    def test_no_background_outside_its_support(self):
        """Outside the box the only density is the stream's."""
        d = pnp.StreamDist(ARC, f=0.5, bg=_box())
        inside, outside = d.log_prob(jnp.array([[3.9, 3.9], [4.1, 4.1]]))
        np.testing.assert_allclose(inside, np.log(0.5 / 64), rtol=1e-5)
        assert float(outside) < -100

    def test_errors_as_physical_dicts(self):
        """A dict of physical errors is the same as the model-frame array."""
        err = {"x": jnp.full(30, 0.1), "y": jnp.full(30, 0.2)}
        w = _stars(d=4)
        kw = {"f": 0.9, "bg": _box(4)}
        a = pnp.StreamDist(CIRCLE, err=err, verr=err, **kw).log_prob(w)
        arr = FRAME.sigma_to_model(err, err)
        b = pnp.StreamDist(CIRCLE, err=arr[:, :2], verr=arr[:, 2:], **kw).log_prob(w)
        np.testing.assert_allclose(a, b, rtol=1e-6)


@pytest.mark.parametrize("f", [1.0, 0.5])
def test_sampling_with_a_nan_error(f):
    """Outside `jit`, a NaN error spoils its own star's draw and no other."""
    err = jnp.full((6, 2), 0.05).at[3].set(jnp.nan)
    others = np.arange(6) != 3

    def model():
        pnp.stream("s", ARC, None, f=f, bg=_box(), n=6, mask=others, err=err)

    draws = pnp.StreamDist(ARC, f=f, bg=_box(), err=err).sample(jr.key(0), (200,))
    site = Predictive(model, num_samples=1)(jr.key(0))["s/w"]
    for w in (draws, site):
        assert bool(jnp.isfinite(w[:, others]).all())
    # A background star is drawn without the error.
    bad = jnp.isnan(draws[:, 3]).all(axis=-1)
    np.testing.assert_allclose(bad.mean(), f, atol=0.15)


def test_hsgp_in_a_jitted_model():
    """A model with an `HSGPTrack` has the right density and gradient under `jit`."""
    gp_track = partial(
        HSGPTrack, length=jnp.full(2, 0.3), frame=Frame.from_data(_arc(G))
    )
    w = _stars()

    def model(w):
        sigma = numpyro.sample("sigma", dist.HalfNormal(0.5))
        alpha = numpyro.sample("alpha", dist.HalfNormal(1.0).expand([2]))
        beta = numpyro.sample("beta", dist.Normal().expand([2, 6]))
        track = gp_track(beta=beta, alpha=alpha).with_width_scale(sigma)
        pnp.stream("s", track, w, f=0.8, bg=_box())

    def density(params):
        return log_density(model, (w,), {}, params)[0]

    params = {
        "sigma": jnp.array(0.3),
        "alpha": jnp.ones(2),
        "beta": jr.normal(jr.key(4), (2, 6)),
    }
    value, grad = jax.jit(jax.value_and_grad(density))(params)
    np.testing.assert_allclose(value, density(params), rtol=1e-5)
    h = 1e-2
    for name, g in grad.items():
        step = h * g / jnp.linalg.norm(g)
        up, down = (density(params | {name: params[name] + s * step}) for s in (1, -1))
        np.testing.assert_allclose(
            (up - down) / (2 * h), jnp.linalg.norm(g), rtol=2e-2, err_msg=name
        )


class TestTransforms:
    """`jit`, `vmap`, `grad` and pytrees."""

    def test_jit_and_vmap(self):
        """A distribution crosses `jit`, and `vmap` builds one per parameter."""
        w = _stars()
        d = pnp.StreamDist(ARC, f=0.8, bg=_box())
        np.testing.assert_allclose(
            jax.jit(lambda d, w: d.log_prob(w))(d, w), d.log_prob(w), rtol=1e-5
        )
        f = jnp.array([0.2, 0.8])
        out = jax.vmap(lambda f: pnp.StreamDist(ARC, f=f, bg=_box()).log_prob(w))(f)
        assert out.shape == (2, 30)
        np.testing.assert_allclose(out[1], d.log_prob(w), rtol=1e-5)

    def test_gradient_matches_finite_differences(self):
        """The gradient with respect to the width is right."""
        w = _stars()

        def lp(s):
            track = ARC.with_width_scale(s)
            return jnp.mean(pnp.StreamDist(track, f=0.8, bg=_box()).log_prob(w))

        s, h = 3.0, 0.05
        numeric = (lp(s + h) - lp(s - h)) / (2 * h)
        np.testing.assert_allclose(jax.grad(lp)(s), numeric, rtol=2e-2)

    def test_nan_rows_leave_the_gradient_alone(self):
        """A NaN row is NaN itself and adds nothing to any gradient."""
        w = _stars().at[3].set(jnp.nan)

        def lp(s, w):
            d = pnp.StreamDist(ARC.with_width_scale(s), f=0.8, bg=_box())
            return d.log_prob(w)

        value = lp(1.0, w)
        assert np.flatnonzero(np.isnan(value)).tolist() == [3]
        for x in pnp.StreamDist(ARC, f=0.8, bg=_box()).posterior(w).values():
            assert np.flatnonzero(np.isnan(x)).tolist() == [3]
        keep = jnp.arange(30) != 3
        grad = jax.grad(lambda s: jnp.sum(jnp.where(keep, lp(s, w), 0.0)))(1.0)
        expected = jax.grad(lambda s: jnp.sum(lp(s, w[keep])))(1.0)
        np.testing.assert_allclose(grad, expected, rtol=1e-5)

    @pytest.mark.parametrize(
        ("key", "fill", "how"),
        [
            ("err", 1e20, "mask"),
            ("err", 1e20, "weights"),
            ("verr", 1e20, "mask"),
            ("verr", 1e20, "weights"),
            # its square is finite, and 2 pi times that is not
            ("err", 1e19, "mask"),
        ],
    )
    def test_a_fill_value_as_error_leaves_the_gradient_alone(self, key, fill, how):
        """An absent star may have an error whose variance overflows."""
        w = _stars(6, d=4)
        there = jnp.arange(6) < 5
        err = jnp.full((6, 2), 0.1).at[5].set(fill)

        def lp(s, n, **kw):
            def model():
                track = CIRCLE.with_width_scale(s)
                kw[key] = err[:n]
                pnp.stream("s", track, w[:n], f=0.8, bg=_box(4), **kw)

            return log_density(model, (), {}, {})[0]

        absent = {how: there if how == "mask" else there.astype(float)}
        got = jax.value_and_grad(lp)(1.0, 6, **absent)
        np.testing.assert_allclose(got, jax.value_and_grad(lp)(1.0, 5), rtol=1e-4)
        # A star that is there has no density with such an error.
        d = pnp.StreamDist(CIRCLE, f=0.8, bg=_box(4), **{key: err})
        assert np.flatnonzero(np.isnan(d.log_prob(w))).tolist() == [5]

    @pytest.mark.parametrize("how", ["mask", "weights"])
    @pytest.mark.parametrize("row", [jnp.nan, 0.7])
    @pytest.mark.parametrize("f_absent", [0.0, jnp.nan])
    def test_f_of_an_absent_star_leaves_the_gradient_alone(self, how, row, f_absent):
        """An absent star may have f = 0 and lie outside the background."""
        w = _stars(6).at[5].set(row)
        there = jnp.arange(6) < 5
        # An absent NaN row is evaluated at the origin, which this box leaves out.
        bg = dist.Uniform(jnp.ones(2), 9.0).to_event(1)

        @jax.jit  # NumPyro refuses a NaN f that is not traced
        def lp(s, w, f, **kw):
            def model():
                pnp.stream("s", ARC.with_width_scale(s), w, f=f, bg=bg, **kw)

            return log_density(model, (), {}, {})[0]

        f = jnp.full(6, 0.8).at[5].set(f_absent)
        absent = {how: there if how == "mask" else there.astype(float)}
        got = jax.value_and_grad(lp)(1.0, w, f, **absent)
        expected = jax.value_and_grad(lp)(1.0, w[:5], f[:5])
        assert np.isfinite(expected).all()
        np.testing.assert_allclose(got, expected, rtol=1e-5)

    def test_a_star_that_nothing_can_make(self):
        """With f = 0 and outside the box, the density is 0 and has no NaN gradient."""
        bg = dist.Uniform(jnp.ones(2), 9.0).to_event(1)

        def lp(s):
            track = ARC.with_width_scale(s)
            return pnp.StreamDist(track, f=0.0, bg=bg).log_prob(jnp.zeros(2))

        value, grad = jax.value_and_grad(lp)(1.0)
        assert value == -jnp.inf
        assert grad == 0.0

    def test_background_without_a_support(self):
        """A distribution that declares no support is used everywhere."""

        class Wide(dist.Distribution):  # type: ignore[misc]  # NumPyro is untyped
            def __init__(self):
                super().__init__(event_shape=(2,))

            def log_prob(self, value):
                return dist.Normal(0.0, 2.0).log_prob(value).sum(-1)

        w = _stars()
        normal = dist.Normal(jnp.zeros(2), 2.0).to_event(1)
        got, expected = (
            pnp.StreamDist(ARC, f=0.5, bg=bg).log_prob(w) for bg in (Wide(), normal)
        )
        np.testing.assert_allclose(got, expected, rtol=1e-6)


class TestSample:
    """Sampling and the posterior agree with the density."""

    def test_shapes(self):
        """`sample_shape + batch_shape + event_shape`."""
        d = pnp.StreamDist(ARC, f=jnp.full(7, 0.5), bg=_box())
        assert d.batch_shape == (7,)
        assert d.sample(jr.key(0), (3,)).shape == (3, 7, 2)
        assert d.expand((5, 7)).sample(jr.key(0), (3,)).shape == (3, 5, 7, 2)
        # the stars of a batch that only the errors have are drawn one by one
        one = pnp.StreamDist(ARC, f=0.5, bg=_box(), err=jnp.zeros((7, 2)))
        w = one.sample(jr.key(0))
        assert w.shape == (7, 2)
        assert len(np.unique(w[:, 0])) == 7

    @pytest.mark.parametrize("dtype", [int, bool])
    def test_labels_as_f(self, dtype):
        """Integer and boolean labels sample known members and interlopers."""
        d = pnp.StreamDist(ARC, f=jnp.array([1, 0, 1], dtype=dtype), bg=_box())
        w = d.sample(jr.key(0), (200,))
        assert bool(jnp.all(jnp.isfinite(d.log_prob(w))))
        # members lie within 6 widths of the track, and few interlopers do
        gap = jnp.abs(w[..., None, :] - d.loc) / d.scale
        near = jnp.mean(jnp.any(jnp.all(gap < 6, axis=-1), axis=-1), axis=0)
        assert near[0] == 1.0
        assert near[1] < 0.5
        assert near[2] == 1.0

    @pytest.mark.parametrize("errors", [False, True])
    def test_sample_and_log_prob_agree(self, errors):
        """The fraction of samples in cells matches the integral of the density."""
        n = 40_000
        kw = {"err": jnp.array([0.3, 0.05])} if errors else {}
        d = pnp.StreamDist(ARC, f=0.7, bg=_box(), n_grid=32, **kw)
        s = np.asarray(d.sample(jr.key(4), (n,)))
        counts = np.histogram2d(s[:, 0], s[:, 1], bins=8, range=[(LO, HI)] * 2)[0]
        # midpoints of a 40 x 40 lattice in each of the 8 x 8 cells
        x = LO + (HI - LO) * (np.arange(320) + 0.5) / 320
        w = jnp.stack(jnp.meshgrid(x, x, indexing="ij"), axis=-1)
        p = np.exp(np.asarray(d.log_prob(w))) * (x[1] - x[0]) ** 2
        p = p.reshape(8, 40, 8, 40).sum(axis=(1, 3))
        sd = np.sqrt(n * p * (1 - p))
        assert float(np.max(np.abs(counts - n * p) / sd)) < 4.5

    def test_membership_is_calibrated(self):
        """Among stars given probability p, a fraction p are members."""
        wide, n = ARC.with_width_scale(5.0), 20_000
        d = pnp.StreamDist(wide, f=0.5, bg=_box())
        # as many members as interlopers, which is f = 0.5
        draws = [
            pnp.StreamDist(wide, f=f, bg=_box()).sample(jr.key(i), (n,))
            for i, f in enumerate([1.0, 0.0])
        ]
        z = jnp.arange(2 * n) < n
        post = d.posterior(jnp.concat(draws))
        assert set(post) == {"p_member", "gamma_mean", "gamma_std"}
        for lo in (0.1, 0.5, 0.8):
            sel = (post["p_member"] > lo) & (post["p_member"] < lo + 0.1)
            assert int(sel.sum()) > 200
            gap = float(jnp.mean(z[sel]) - jnp.mean(post["p_member"][sel]))
            assert abs(gap) < 4 * 0.5 / float(jnp.sqrt(sel.sum()))

    def test_gamma_is_calibrated(self):
        r"""Members' $\gamma$ scatters about its posterior mean by its posterior std."""
        d = pnp.StreamDist(ARC.with_width_scale(5.0), f=1.0, bg=_box())

        def members(i, g):
            """Draw members at one point of the grid: a track of no length."""
            ends = (float(g), float(g) + 1e-6)
            point = FunctionTrack(_arc, FRAME, sigma=0.1, gamma_range=ends)
            point = point.with_width_scale(5.0)
            return pnp.StreamDist(point, f=1.0, bg=_box()).sample(jr.key(i), (300,))

        # the line density is even, so every point has as many stars
        post = d.posterior(jnp.stack([members(i, g) for i, g in enumerate(d.grid)]))
        pull = (d.grid[:, None] - post["gamma_mean"]) / post["gamma_std"]
        np.testing.assert_allclose(jnp.mean(pull), 0.0, atol=0.03)
        np.testing.assert_allclose(jnp.std(pull), 1.0, atol=0.03)


class TestTie:
    """The optional velocity tie."""

    TIE = VelocityTie(speed=1.0, sigma=0.2)

    def test_tie_equals_the_velocity_curve(self):
        """On a circle at unit speed the tie is the circle's own velocity curve."""
        circle = CIRCLE.with_velocity_width(0.2)
        kw = {"f": 0.9, "bg": _box(4)}
        w = _stars(d=4)
        tied = pnp.StreamDist(ARC, tie=self.TIE, **kw)
        np.testing.assert_allclose(
            tied.log_prob(w), pnp.StreamDist(circle, **kw).log_prob(w), rtol=1e-4
        )

    def test_refusals(self):
        """A velocity curve refuses a tie, and a frame of positions has none."""
        with pytest.raises(ValueError, match="has a velocity curve"):
            pnp.StreamDist(CIRCLE, f=0.9, bg=_box(4), tie=self.TIE)
        still = FunctionTrack(_arc, Frame.from_data(_arc(G)), sigma=0.1)
        with pytest.raises(ValueError, match="frame with velocities"):
            pnp.StreamDist(still, f=0.9, bg=_box(4), tie=self.TIE)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"bg": _box(4)}, r"bg has event shape.*frame.stack\(q\)"),
        ({"n_grid": 1}, "at least 2 points"),
        ({"err": jnp.ones((30, 3))}, "err needs 2 columns"),
        ({"verr": jnp.ones((30, 2))}, "verr= needs velocities"),
    ],
)
def test_stream_dist_errors(kw, match):
    """Wrong shapes raise with the reason."""
    with pytest.raises(ValueError, match=match):
        pnp.StreamDist(ARC, **({"f": 0.9, "bg": _box()} | kw))


class TestBackground:
    """`uniform_background`."""

    def test_uniform_background_covers_the_stars(self):
        """The box holds every star that counts, and NaN rows do not."""
        w = _stars().at[0].set(100.0).at[1].set(jnp.nan)
        mask = jnp.arange(30) > 0
        bg = pnp.uniform_background(w, mask)
        assert bool(jnp.all(bg.support(w[2:])))
        volume = jnp.prod(jnp.max(w[2:], 0) - jnp.min(w[2:], 0))
        np.testing.assert_allclose(bg.log_prob(w[2]), -jnp.log(volume), rtol=1e-5)

    def test_one_box_over_every_leading_axis(self):
        """Stars of several streams share the box of all of them."""
        w = _stars()
        keep = jnp.arange(30) != 4
        got = pnp.uniform_background(w.reshape(3, 10, 2), keep.reshape(3, 10))
        expected = pnp.uniform_background(w, keep)
        np.testing.assert_allclose(got.base_dist.low, expected.base_dist.low)
        np.testing.assert_allclose(got.base_dist.high, expected.base_dist.high)

    def test_inflate_and_flat_axes(self):
        """`inflate` scales each extent, and an axis with no extent gets 1."""
        w = jnp.array([[0.0, 5.0], [2.0, 5.0]])
        bg = pnp.uniform_background(w, inflate=2.0)
        np.testing.assert_allclose(bg.log_prob(w[0]), -np.log(4.0), rtol=1e-5)
        with pytest.raises(ValueError, match="inflate must be positive"):
            pnp.uniform_background(w, inflate=0.0)


def _model(w=None, **kw):
    f = numpyro.sample("f", dist.Beta(8.0, 2.0))
    pnp.stream("gd1", ARC, w, f=f, bg=_box(), **kw)


def _lp(w, f=0.8, **kw):
    return log_density(_model, (w,), kw, {"f": jnp.array(f)})[0]


class TestStream:
    """The `stream` sub-model."""

    def test_sites(self):
        """It observes `w` and records membership under its own name."""
        w = _stars()
        tr = handlers.trace(handlers.seed(_model, 0)).get_trace(w)
        assert set(tr) == {
            "f",
            "gd1/stars",
            "gd1/w",
            "gd1/p_member",
            "gd1/gamma_mean",
        }
        assert tr["gd1/w"]["is_observed"]
        d = pnp.StreamDist(ARC, f=tr["f"]["value"], bg=_box())
        np.testing.assert_allclose(tr["gd1/p_member"]["value"], d.membership(w))
        gamma = d.posterior(w)["gamma_mean"]
        np.testing.assert_allclose(tr["gd1/gamma_mean"]["value"], gamma)

    def test_weights_are_counts(self):
        """Weight 2 is a repeated star, and weight 0 an absent one, NaN or not."""
        w = _stars(6)
        weights = jnp.array([2.0, 1.0, 1.0, 1.0, 1.0, 0.0])
        rows = jnp.concat([w[:1], w[:5]])
        np.testing.assert_allclose(_lp(w, weights=weights), _lp(rows), rtol=1e-5)
        gone = w.at[5].set(jnp.nan)
        np.testing.assert_allclose(_lp(gone, weights=weights), _lp(rows), rtol=1e-5)

    def test_mask_and_padding(self):
        """Padding rows add nothing to the density or its gradient."""
        w = _stars(6)
        padded = jnp.concat([w, jnp.full((4, 2), jnp.nan)])
        mask = jnp.arange(10) < 6
        np.testing.assert_allclose(_lp(padded, mask=mask), _lp(w), rtol=1e-5)
        both = _lp(padded, mask=mask, weights=jnp.ones(10))
        np.testing.assert_allclose(both, _lp(w), rtol=1e-5)
        grad = jax.grad(lambda f: _lp(padded, f, mask=mask))(0.7)
        np.testing.assert_allclose(grad, jax.grad(lambda f: _lp(w, f))(0.7), rtol=1e-4)

    def test_jit_with_traced_weights(self):
        """Weights and mask may be traced."""
        w = _stars(6)
        weights = jnp.array([2.0, 1.0, 0.0, 1.0, 1.0, 0.5])
        out = eqx.filter_jit(lambda x: _lp(w, weights=x))(weights)
        np.testing.assert_allclose(out, _lp(w, weights=weights), rtol=1e-5)

    def test_predictive(self):
        """The prior predictive makes streams and the posterior one memberships."""
        prior = Predictive(lambda: _model(n=20), num_samples=3)(jr.key(0))
        assert prior["gd1/w"].shape == (3, 20, 2)
        post = Predictive(_model, posterior_samples={"f": jnp.array([0.5, 0.9])})(
            jr.key(1), _stars()
        )
        assert post["gd1/p_member"].shape == (2, 30)

    def test_inside_a_plate(self):
        """In a user's plate, stars get the next free dim, and `w` the plate's axis."""

        def model(w=None, n=None):
            with numpyro.plate("streams", 3):
                f = numpyro.sample("f", dist.Beta(8.0, 2.0))
                pnp.stream("s", ARC, w, f=f, bg=_box(), n=n)

        tr = handlers.trace(handlers.seed(model, 0)).get_trace(n=5)
        w = tr["s/w"]["value"]
        assert w.shape == (5, 3, 2)
        f = jnp.array([0.2, 0.5, 0.9])
        got = log_density(model, (w,), {}, {"f": f})[0]
        expected = sum(
            pnp.StreamDist(ARC, f=f[i], bg=_box()).log_prob(w[:, i]).sum()
            for i in range(3)
        ) + jnp.sum(dist.Beta(8.0, 2.0).log_prob(f))
        np.testing.assert_allclose(got, expected, rtol=1e-5)
        # As many streams as stars must not be mistaken for the star axis.
        with pytest.raises(ValueError, match="batch shape"):
            log_density(model, (w[:3, 0],), {}, {"f": f})

    @pytest.mark.parametrize("plate_dim", [None, -1])
    def test_inside_an_outer_plate_on_the_left(self, plate_dim):
        """With the user's plate at -2 the stars are at -1, sampled or observed."""

        def model(w=None, n=None):
            with numpyro.plate("streams", 3, dim=-2):
                f = numpyro.sample("f", dist.Beta(8.0, 2.0))
                pnp.stream("s", ARC, w, f=f, bg=_box(), n=n, plate_dim=plate_dim)

        tr = handlers.trace(handlers.seed(model, 0)).get_trace(n=50)
        w, f = tr["s/w"]["value"], tr["f"]["value"]
        assert w.shape == (3, 50, 2)
        got = log_density(model, (w,), {"n": 50}, {"f": f})[0]
        lp = pnp.StreamDist(ARC, f=f, bg=_box()).log_prob(w)
        expected = jnp.sum(lp) + jnp.sum(dist.Beta(8.0, 2.0).log_prob(f))
        np.testing.assert_allclose(got, expected, rtol=1e-5)

    def test_inside_a_subsampled_plate(self):
        """`w` has a row per drawn stream, and NumPyro scales up their density."""
        w = _stars(12).reshape(3, 4, 2)

        def model():
            with numpyro.plate("streams", 6, subsample_size=3, dim=-2):
                pnp.stream("s", ARC, w, f=0.8, bg=_box())

        got = log_density(handlers.seed(model, 0), (), {}, {})[0]
        lp = pnp.StreamDist(ARC, f=0.8, bg=_box()).log_prob(w)
        np.testing.assert_allclose(got, 2 * jnp.sum(lp), rtol=1e-5)

    @pytest.mark.parametrize(
        ("w", "kw", "match"),
        [
            (_stars(), {"plate_dim": -2}, "w has batch shape"),
            (_stars()[0], {}, "one row per star"),
            (None, {}, "pass w, or n"),
            (_stars(d=4), {}, r"frame.stack\(q\)"),
            (_stars(), {"n": 7}, "n=7"),
            (_stars(), {"mask": jnp.ones(3, dtype=bool)}, "mask has batch shape"),
            (_stars(), {"weights": jnp.ones((30, 1))}, "weights has batch shape"),
            (_stars(), {"weights": -jnp.ones(30)}, "non-negative"),
            (_stars(), {"weights": jnp.zeros(30)}, "at least one positive"),
            (_stars(), {"err": jnp.ones((30, 1, 2))}, "err and verr have batch"),
        ],
    )
    def test_errors(self, w, kw, match):
        """Mismatched inputs raise."""
        with pytest.raises(ValueError, match=match):
            handlers.seed(_model, 0)(w, **kw)

    def test_positions_alone_for_a_velocity_curve(self):
        """The message gives the columns the track needs."""
        with pytest.raises(ValueError, match=r"needs shape \(N, 4\), got \(30, 2\)\.$"):
            handlers.seed(pnp.stream, 0)("s", CIRCLE, _stars(), f=0.9, bg=_box(4))


@pytest.mark.heavy
def test_function_track_recovers_its_parameter():
    """NUTS finds the frequency of a circle used as the track.

    Over 8 data keys the posterior mean was off by at most 0.017, and the
    posterior width was 0.010 to 0.013. The limits are about 3 times those.
    """

    def circle(g, omega):
        s = jnp.sin(omega * g)
        return (
            {"x": jnp.cos(omega * g), "y": s},
            {"x": -omega * s, "y": omega * jnp.cos(omega * g)},
        )

    truth = FunctionTrack(lambda g: circle(g, 1.3), FRAME, sigma=0.1, sigma_v=0.2)
    bg = _box(4)
    w = pnp.StreamDist(truth, f=0.9, bg=bg).sample(jr.key(0), (200,))

    def model(w):
        omega = numpyro.sample("omega", dist.LogNormal(0.0, 0.5))
        track = FunctionTrack(lambda g: circle(g, omega), FRAME, sigma=0.1, sigma_v=0.2)
        pnp.stream("s", track, w, f=0.9, bg=bg)

    mcmc = MCMC(NUTS(model), num_warmup=200, num_samples=200, progress_bar=False)
    mcmc.run(jr.key(1), w)
    omega = mcmc.get_samples()["omega"]
    assert abs(float(jnp.mean(omega)) - 1.3) < 0.05
    assert float(jnp.std(omega)) < 0.04
