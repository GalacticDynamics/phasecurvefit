"""Tests for `phasecurvefit.tracks`: frames and tracks, with no NumPyro."""

import subprocess
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import phasecurvefit as pcf
from phasecurvefit._src.tracks.track import _hsgp_channels
from phasecurvefit.tracks import (
    Frame,
    FunctionTrack,
    HSGPTrack,
    NNTrack,
    VelocityTie,
    hsgp_start,
)

GRID = jnp.linspace(-1.0, 1.0, 9)


def _data(n=40, shift=0.0):
    rng = np.random.default_rng(0)
    q = {
        "x": jnp.asarray(shift + 3.0 * rng.normal(size=n), dtype=float),
        "y": jnp.asarray(rng.normal(size=n), dtype=float),
    }
    p = {
        "x": jnp.asarray(5.0 + rng.normal(size=n), dtype=float),
        "y": jnp.asarray(2.0 * rng.normal(size=n), dtype=float),
    }
    return q, p


def _model(*, phase_space=False, width=False, coupling=None):
    """Return an untrained fit's params, with the data."""
    q, p = _data()
    k = jr.split(jr.key(0), 4)
    net = pcf.nn.TrackNet(out_size=2, key=k[0])
    if phase_space:
        net = pcf.nn.PhaseSpaceTrackNet(
            net, pcf.nn.TrackNet(out_size=2, key=k[1]), coupling
        )
    model = pcf.nn.PathAutoencoder.make(
        pcf.nn.StandardScalerNormalizer(q, p),
        gamma_range=(-1.0, 1.0),
        decoder=net,
        key=k[2],
    )
    if width:
        model = eqx.tree_at(
            lambda m: m.width,
            model,
            pcf.nn.WidthNet(sigma_init=0.2, key=k[3]),
            is_leaf=lambda x: x is None,
        )
    params = pcf.nn.TrainParams(
        model=model, log_bg_density=jnp.zeros(()), log_bg_velocity=None
    )
    return params, q, p


class TestFrame:
    """`Frame`."""

    def test_from_normalizer_matches_the_normalizer(self):
        """The frame is the same map as the normalizer it came from."""
        q, p = _data()
        norm = pcf.nn.StandardScalerNormalizer(q, p)
        w = Frame.from_normalizer(norm).stack(q, p)
        expected = jnp.concat(norm.transform(q, p), axis=1)
        np.testing.assert_allclose(w, expected, atol=2e-6)

    def test_a_large_shift_does_not_spoil_the_scale(self):
        """The scale is good to rounding when the mean is 1e4 times the spread."""
        q, p = _data(shift=3e4)
        norm = pcf.nn.StandardScalerNormalizer(q, p)
        frame = Frame.from_normalizer(norm)
        np.testing.assert_allclose(frame.q_scale, norm.q_std, rtol=1e-5)

    @pytest.mark.parametrize("with_p", [True, False])
    def test_round_trip(self, with_p):
        """`unstack` undoes `stack`, with and without velocities."""
        q, p = _data()
        frame = Frame.from_data(q, p)
        q2, p2 = frame.unstack(frame.stack(q, p) if with_p else frame.stack(q))
        np.testing.assert_allclose(q2["x"], q["x"], rtol=1e-5, atol=1e-5)
        assert set(p2) == ({"x", "y"} if with_p else set())
        np.testing.assert_allclose(
            frame.stack(q2, p2), frame.stack(q, p if with_p else None), atol=1e-5
        )

    def test_from_data_scales(self):
        """The length is the rms spread per axis, and the speed that of the vector.

        The axes share them, and velocities are not shifted.
        """
        q = {"x": jnp.array([-3.0, 3.0]), "y": jnp.array([1.0, 1.0])}
        p = {"x": jnp.array([3.0, 3.0]), "y": jnp.array([4.0, -4.0])}
        frame = Frame.from_data(q, p)
        np.testing.assert_allclose(frame.q_scale, np.sqrt(9 / 2), rtol=1e-6)
        np.testing.assert_allclose(frame.p_scale, 5.0, rtol=1e-6)
        np.testing.assert_array_equal(frame.p_shift, 0.0)

    @pytest.mark.parametrize("n", [1, 3, 7])
    def test_from_data_without_a_spread(self, n):
        """One star, stars in one place and stars at rest get a scale of 1."""
        q = {"x": jnp.full(n, 0.1), "y": jnp.full(n, 8.3)}
        p = {"x": jnp.zeros(n), "y": jnp.zeros(n)}
        frame = Frame.from_data(q, p)
        np.testing.assert_array_equal(frame.q_scale, 1.0)
        np.testing.assert_array_equal(frame.p_scale, 1.0)
        np.testing.assert_allclose(frame.stack(q, p), 0.0, atol=1e-5)

    @pytest.mark.parametrize("bad", [jnp.nan, jnp.inf])
    def test_from_data_leaves_out_padding(self, bad):
        """Rows that are not finite do not change the frame, even in part."""
        q, p = _data()
        padded = jax.tree.map(lambda x: jnp.append(x, bad), (q, p))
        padded[0]["y"] = padded[0]["y"].at[-1].set(1e3)
        frame, expected = Frame.from_data(*padded), Frame.from_data(q, p)
        np.testing.assert_allclose(
            frame.stack(q, p), expected.stack(q, p), rtol=1e-4, atol=1e-5
        )

    def test_from_data_with_a_tiny_spread(self):
        """A spread whose square underflows counts as none."""
        q = {"x": jnp.array([0.0, 1e-25]), "y": jnp.zeros(2)}
        np.testing.assert_array_equal(Frame.from_data(q).q_scale, 1.0)

    def test_from_data_takes_any_shape(self):
        """Several streams give the frame of all their stars, and a scalar is one."""
        q, p = _data(n=12)

        def reshaped(shape):
            return jax.tree.map(lambda x: x.reshape(shape), (q, p))

        one = jax.tree.map(lambda x: x[:1], (q, p))
        scalar = jax.tree.map(lambda x: x[0], (q, p))
        for a, b in ((reshaped((3, 4)), (q, p)), (scalar, one)):
            frame, expected = Frame.from_data(*a), Frame.from_data(*b)
            assert frame.q_shift.shape == (2,)
            jax.tree.map(np.testing.assert_array_equal, frame, expected)

    def test_sigma_to_model(self):
        """Widths scale and do not shift; dicts may hold one value per star."""
        frame = Frame.from_normalizer(pcf.nn.StandardScalerNormalizer(*_data()))
        np.testing.assert_allclose(frame.sigma_to_model(0.3), 0.3 / frame.q_scale)
        per_star = {"x": jnp.arange(4.0), "y": jnp.ones(4)}
        out = frame.sigma_to_model(per_star, 0.5)
        assert out.shape == (4, 4)
        np.testing.assert_allclose(out[:, 0], jnp.arange(4.0) / frame.q_scale[0])
        np.testing.assert_allclose(out[:, 3], 0.5 / frame.p_scale[1])

    def test_errors(self):
        """Wrong components, columns, key order and shapes raise."""
        q, p = _data()
        frame = Frame.from_data(q, p)
        with pytest.raises(ValueError, match="q has components"):
            frame.stack({"x": q["x"]}, p)
        with pytest.raises(ValueError, match="3 columns"):
            frame.unstack(jnp.zeros((5, 3)))
        with pytest.raises(ValueError, match="not in the order"):
            Frame.from_data(q, {"y": p["y"], "x": p["x"]})
        with pytest.raises(ValueError, match="scalar or a dict"):
            frame.sigma_to_model(jnp.ones(2))


class TestNNTrack:
    """`NNTrack` and `TrackPipeline.track`."""

    def test_pipeline_track_is_the_result_track(self):
        """`pipe.track` gives the positions `pipe.result` does, from state or params."""
        t = jnp.linspace(0.0, 2.0, 40)
        q = {"x": 5 * jnp.cos(t), "y": 5 * jnp.sin(t)}
        p = {"x": -jnp.sin(t), "y": jnp.cos(t)}
        pipe = pcf.TrackPipeline(orderer=pcf.orderers.MSTOrderer())
        state = pipe.init(jr.key(0), q, p)
        track = pipe.track(state)
        result = pipe.result(state, q, p)
        np.testing.assert_allclose(track(GRID)["x"], result(GRID)["x"], rtol=1e-4)
        again = pipe.track(pipe.params(state, parts=("nn",)))
        np.testing.assert_array_equal(again(GRID)["y"], track(GRID)["y"])
        assert track.lambda_v == pipe.trainer.lambda_v

    def test_phase_space_mean(self):
        """A phase-space decoder gives `[q, v]`, and the tangent is its derivative."""
        params, _, _ = _model(phase_space=True)
        track = NNTrack.from_params(params, lambda_v=50.0)
        g = jnp.array(0.3)
        pos, vel = params.model.decoder.phase_space(g)
        np.testing.assert_allclose(track.mean(g), jnp.concat([pos, vel]))
        np.testing.assert_allclose(track.velocity(g), vel)
        np.testing.assert_allclose(
            track.tangent(g), jax.jacfwd(track.mean)(g), rtol=1e-5
        )

    def test_velocity_width_follows_training(self):
        """sigma_v^2 = 1 / (2 lambda_v), in the model frame."""
        params, _, _ = _model(phase_space=True)
        track = NNTrack.from_params(params, lambda_v=50.0).with_width_scale(0.2)
        np.testing.assert_allclose(
            jnp.exp(track.log_sigma(jnp.array(0.0))), [0.2, 0.2, 0.1, 0.1], rtol=1e-5
        )

    def test_fitted_velocity_width(self):
        """A decoder's `v_width` is used instead of lambda_v, until one is set."""
        params, _, _ = _model(phase_space=True)
        net = pcf.nn.VelocityWidthNet(2, sigma_init=0.3, key=jr.key(1))
        # Zero weights in the last layer would make the width constant.
        net = eqx.tree_at(
            lambda n: n.mlp.layers[-1].weight, net, replace_fn=lambda x: x + 0.1
        )
        params = eqx.tree_at(
            lambda p: p.model.decoder.v_width,
            params,
            net,
            is_leaf=lambda x: x is None,
        )
        track = NNTrack.from_params(params, lambda_v=50.0).with_width_scale(0.2)
        g = jnp.array(0.4)
        sigma = jnp.exp(track.log_sigma(g))[2:]
        np.testing.assert_allclose(sigma, net(g), rtol=1e-5)
        physical = params.model.velocity_width(g)
        np.testing.assert_allclose(
            sigma * track.frame.p_scale, [physical["x"], physical["y"]], rtol=1e-4
        )
        fixed = track.with_velocity_width(0.5)
        np.testing.assert_allclose(
            jnp.exp(fixed.log_sigma(g))[2:], 0.5 / track.frame.p_scale, rtol=1e-5
        )

    def test_widths(self):
        """The width net is used, scaled, and replaced by a physical width."""
        params, _, _ = _model(width=True)
        track = NNTrack.from_params(params)
        g = jnp.array(0.1)
        net = float(params.model.width(g))
        np.testing.assert_allclose(jnp.exp(track.log_sigma(g)), net, rtol=1e-5)
        twice = track.with_width_scale(2.0).with_width_scale(1.5)
        np.testing.assert_allclose(jnp.exp(twice.log_sigma(g)), 3 * net, rtol=1e-5)
        fixed = twice.with_width(0.4)
        np.testing.assert_allclose(
            jnp.exp(fixed.log_sigma(g)), 0.4 / track.frame.q_scale, rtol=1e-5
        )

    def test_missing_widths_raise(self):
        """A track with no width says so, and does not assume one."""
        params, _, _ = _model(phase_space=True)
        track = NNTrack.from_params(params)
        with pytest.raises(ValueError, match="has no width"):
            track.log_sigma(jnp.array(0.0))
        with pytest.raises(ValueError, match="no velocity width"):
            track.with_width(0.1).log_sigma(jnp.array(0.0))
        still = FunctionTrack(lambda _: _data(1), track.frame, sigma=jnp.array(0.1))
        with pytest.raises(ValueError, match=r"FunctionTrack .* no velocity width"):
            still.log_sigma(jnp.array(0.0))
        sigma = jnp.exp(
            track.with_width(0.1).with_velocity_width(0.5).log_sigma(jnp.array(0.0))
        )
        np.testing.assert_allclose(sigma[2:], 0.5 / track.frame.p_scale, rtol=1e-5)

    def test_velocity_needs_a_velocity_curve(self):
        """`velocity` raises for a position-only decoder."""
        track = NNTrack.from_params(_model()[0])
        assert not track.has_velocity
        with pytest.raises(ValueError, match="no velocity curve"):
            track.velocity(jnp.array(0.0))
        with pytest.raises(ValueError, match="no velocity curve"):
            track.with_velocity_width(0.1)

    def test_coupling_log_prior(self):
        """It is minus the summed coupling loss of `misalignment`, and 0 without one."""
        coupling = pcf.nn.SoftTangentCoupling(5.0)
        params, _, _ = _model(phase_space=True, coupling=coupling)
        track = NNTrack.from_params(params)
        angle = params.model.misalignment(GRID)
        expected = -jnp.sum(coupling.kappa(GRID[0]) * (1 - jnp.cos(angle)))
        # The normalizer of the von Mises-Fisher density is the same at every point.
        log_z = coupling.neg_log_prior(
            jnp.array([1.0, 0.0]), jnp.array([1.0, 0.0]), GRID[0]
        )
        np.testing.assert_allclose(
            track.coupling_log_prior(GRID), expected - 9 * log_z, rtol=1e-3
        )
        plain = NNTrack.from_params(_model(phase_space=True)[0])
        assert float(plain.coupling_log_prior(GRID)) == 0.0


class TestHSGPTrack:
    """`HSGPTrack`, `_hsgp_channels` and `hsgp_start`."""

    def test_prior_covariance_is_the_kernel(self):
        """The implied covariance is the squared-exponential kernel."""
        alpha, length = 1.4, 0.1
        phi = jax.vmap(
            lambda g: _hsgp_channels(
                g, jnp.eye(40), jnp.full(40, alpha), jnp.full(40, length)
            )
        )(GRID)
        kernel = alpha**2 * jnp.exp(-0.5 * ((GRID[:, None] - GRID) / length) ** 2)
        np.testing.assert_allclose(phi @ phi.T, kernel, atol=0.02)

    def test_gradient_is_finite_at_short_lengths(self):
        """The spectral density does not underflow into a NaN gradient."""
        grad = jax.grad(
            lambda s: jnp.sum(
                _hsgp_channels(jnp.array(0.2), jnp.ones((1, 32)), jnp.ones(1), s[None])
            )
        )(jnp.array(5.0))
        assert bool(jnp.isfinite(grad))

    @pytest.mark.parametrize("gamma_range", [(-1.0, 1.0), (0.0, 1.0)])
    def test_start_recovers_a_curve(self, gamma_range):
        """The ridge start passes through the data, under jit, ignoring NaN rows."""
        gamma = jnp.linspace(gamma_range[0], gamma_range[1], 100)
        q = {"x": gamma, "y": jnp.sin(3 * gamma)}
        frame = Frame.from_data(q)
        w = frame.stack(q).at[-1].set(jnp.nan)
        mask = jnp.arange(100) < 99
        beta = jax.jit(
            lambda w, m: hsgp_start(w, gamma, m, 16, gamma_range=gamma_range)
        )(w, mask)
        assert beta.shape == (2, 16)
        track = HSGPTrack(
            beta, jnp.ones(2), jnp.full(2, 0.3), frame, gamma_range=gamma_range
        )
        np.testing.assert_allclose(track(gamma)["y"], q["y"], atol=0.1)

    def test_start_at_a_shorter_length(self):
        """A curve too sharp for the default length scale needs a shorter one."""
        gamma = jnp.linspace(-1.0, 1.0, 300)
        w = jnp.sin(20 * gamma)[:, None]

        def error(**kw):
            beta = hsgp_start(w, gamma, jnp.ones(300), 40, **kw)
            length = jnp.full(1, kw.get("length", 0.3))
            fit = jax.vmap(lambda g: _hsgp_channels(g, beta, jnp.ones(1), length))
            return float(jnp.abs(fit(gamma) - w).max())

        assert error(length=0.1) < 0.1
        assert error() > 0.5

    def test_gamma_range_from_a_result(self):
        """JAX scalars, as in ``result.track_range``, become floats, with no warning."""
        frame = Frame.from_data(_data()[0])
        ends = (jnp.array(-0.5), jnp.array(0.75))
        one = jnp.ones(2)
        track = HSGPTrack(jnp.ones((2, 8)), one, one, frame, gamma_range=ends)
        assert track.gamma_range == (-0.5, 0.75)
        assert all(type(g) is float for g in track.gamma_range)
        # the start takes the same range
        beta = hsgp_start(jnp.ones((5, 2)), GRID[:5], jnp.ones(5), 8, gamma_range=ends)
        assert beta.shape == (2, 8)

    def test_traced_gamma_range_raises(self):
        """A traced range cannot be static, and the error says what to do."""
        frame = Frame.from_data(_data()[0])
        one = jnp.ones(2)

        def build(end):
            return HSGPTrack(jnp.ones((2, 8)), one, one, frame, gamma_range=(-1.0, end))

        with pytest.raises(TypeError, match="outside the traced function"):
            jax.jit(lambda end: build(end).mean(end))(1.0)

    @pytest.mark.parametrize("ends", [(1.0, -1.0), (0.5, 0.5), (jnp.nan, 1.0)])
    def test_gamma_range_must_increase(self, ends):
        """A decreasing, empty or NaN range raises."""
        frame = Frame.from_data(_data()[0])
        with pytest.raises(ValueError, match="gamma_range must satisfy max > min"):
            FunctionTrack(lambda g: {"x": g, "y": g}, frame, gamma_range=ends)

    def test_extra_rows(self):
        """The line density and the varying width read the rows after the mean."""
        frame = Frame.from_data(_data()[0])
        beta = jr.normal(jr.key(0), (4, 8))
        one = jnp.ones(4)
        track = HSGPTrack(
            beta, one, 0.3 * one, frame, line_density=True, varying_width=True
        ).with_width_scale(0.1)
        g = jnp.array(0.4)
        rows = _hsgp_channels(g, beta, one, 0.3 * one)
        np.testing.assert_allclose(track.mean(g), rows[:2], rtol=1e-5)
        np.testing.assert_allclose(track.log_density(g), rows[2], rtol=1e-5)
        np.testing.assert_allclose(
            track.log_sigma(g), jnp.log(0.1) + rows[3], rtol=1e-4
        )
        plain = HSGPTrack(beta[:2], one[:2], one[:2], frame)
        assert float(plain.log_density(g)) == 0.0

    def test_wrong_rows_raise(self):
        """`beta` must fit the frame."""
        frame = Frame.from_data(*_data())
        with pytest.raises(ValueError, match="beta has 3 rows"):
            HSGPTrack(jnp.ones((3, 8)), jnp.ones(3), jnp.ones(3), frame)

    @pytest.mark.parametrize("short", ["alpha", "length"])
    def test_one_amplitude_and_length_per_row(self, short):
        """A short `alpha` or `length` raises, under `jit` too."""
        frame = Frame.from_data(_data()[0])
        kw = {"alpha": jnp.ones(3), "length": jnp.ones(3)} | {short: jnp.ones(2)}

        def make(alpha, length):
            beta = jnp.ones((3, 8))
            return HSGPTrack(beta, alpha, length, frame, varying_width=True).beta

        with pytest.raises(ValueError, match=f"{short} has shape"):
            make(**kw)
        with pytest.raises(ValueError, match=f"{short} has shape"):
            jax.jit(make)(**kw)


class TestFunctionTrack:
    """`FunctionTrack` and `VelocityTie`."""

    def test_physical_function(self):
        """`fn` is physical: calling the track gives it back."""
        q, p = _data()
        frame = Frame.from_normalizer(pcf.nn.StandardScalerNormalizer(q, p))

        def orbit(g):
            return (
                {"x": 3 * jnp.cos(g), "y": 3 * jnp.sin(g)},
                {"x": -jnp.sin(g), "y": jnp.cos(g)},
            )

        track = FunctionTrack(orbit, frame)
        assert track.has_velocity
        np.testing.assert_allclose(track(GRID)["x"], 3 * jnp.cos(GRID), atol=1e-5)
        _, v = frame.unstack(track.mean(jnp.array(0.5)))
        np.testing.assert_allclose(v["y"], np.cos(0.5), rtol=1e-5)

    def test_call_keeps_the_shape_of_gamma(self):
        """A track takes a gamma of any shape."""
        track = FunctionTrack(lambda g: {"x": g, "y": g}, Frame.from_data(_data()[0]))
        assert track(jnp.array(0.1))["x"].shape == ()
        assert track(jnp.zeros((2, 3)))["x"].shape == (2, 3)

    def test_tie_is_speed_along_the_physical_tangent(self):
        """The tie's mean is right in a frame with unequal scales and a shift."""
        frame = Frame.from_normalizer(pcf.nn.StandardScalerNormalizer(*_data()))
        track = FunctionTrack(lambda g: {"x": 4 * g, "y": 3 * g}, frame)
        offset = jnp.array([0.1, -0.2])
        tie = VelocityTie(speed=lambda g: 10.0 + g, sigma=0.5, offset=lambda _: offset)
        v, sigma = tie.mean_and_sigma(track, jnp.array(1.0))
        physical = v * frame.p_scale + frame.p_shift
        np.testing.assert_allclose(
            physical, 11 * np.array([0.8, 0.6]) + offset, rtol=1e-4
        )
        np.testing.assert_allclose(sigma, 0.5 / frame.p_scale, rtol=1e-5)


def test_import_does_not_load_numpyro():
    """`import phasecurvefit` leaves NumPyro alone, tracks included."""
    code = "import sys, phasecurvefit.tracks; sys.exit('numpyro' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], check=False)  # noqa: S603
    assert out.returncode == 0
