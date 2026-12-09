"""Tests for per-tracer position errors in the track fit.

The oracles are the ones the model implies. In the mixture each axis has
variance ``sigma**2 + position_errors**2``, so the fitted ``sigma`` is the intrinsic
width and falls when errors are given. Without the mixture a tracer's residual
is weighted by its inverse variance, so two parallel lines with errors 0.1 and
0.4 give a centre line at ``0.4**-2 / (0.1**-2 + 0.4**-2)`` of the way across.
"""

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import phasecurvefit as pcf
from phasecurvefit._src.checks import _check_error_array, check_position_errors
from phasecurvefit._src.nn import autoencoder as ae_mod
from phasecurvefit._src.nn.membership import (
    membership_responsibility,
    mixture_membership_loss,
)
from phasecurvefit._src.nn.track_net import decoder_loss

pytest.importorskip("scipy")


def _two_lines(n: int = 100):
    """Two parallel lines, y=0 and y=1, with x spacing 0.1."""
    x = jnp.tile(jnp.linspace(0.0, 10.0, n), 2)
    y = jnp.concat([jnp.zeros(n), jnp.ones(n)])
    pos = {"x": x, "y": y}
    vel = {"x": jnp.ones(2 * n), "y": jnp.zeros(2 * n)}
    return pos, vel


def _model(pos, vel, result):
    return pcf.nn.PathAutoencoder.make(
        normalizer=pcf.nn.StandardScalerNormalizer(pos, vel),
        gamma_range=result.gamma_range,
        key=jr.key(0),
    )


@pytest.fixture
def curve(arc):
    """Build a noiseless half-circle of 40 tracers with unit-speed velocities."""
    return arc(n=40, unit_velocity=True, shuffle=False)


@pytest.fixture
def err():
    """Build a 0.1 error on each of the 40 tracers, on both axes."""
    return {"x": jnp.full(40, 0.1), "y": jnp.full(40, 0.1)}


@pytest.fixture
def cfg(fast_config):
    """Build a short training schedule."""
    return fast_config(n_epochs_encoder=5, n_epochs_decoder=5, n_epochs_both=5)


_ORDERERS = {
    "mst": pcf.orderers.MSTOrderer,
    "localflow": lambda: pcf.orderers.LocalFlowOrderer(metric_scale=1.0),
    "som": lambda: pcf.orderers.SOMOrderer(n_prototypes=6),
    "ridge": pcf.orderers.RidgeOrderer,
    "mst|som": lambda: (
        pcf.orderers.MSTOrderer() | pcf.orderers.SOMOrderer(n_prototypes=6)
    ),
}


@pytest.fixture(params=list(_ORDERERS))
def orderer(request):
    """Build each built-in orderer, and a chain, in turn."""
    return _ORDERERS[request.param]()


# ---------------------------------------------------------------------------
# Validation


class TestCheckErrors:
    """Tests for the array form of the error check."""

    def test_returns_float(self):
        """Integer errors come back as floats."""
        e = _check_error_array(jnp.ones((3, 2), dtype=int), (3, 2))
        assert jnp.issubdtype(e.dtype, jnp.floating)

    @pytest.mark.parametrize(
        ("errors", "match"),
        [
            (jnp.ones(3), "shape"),
            (jnp.ones((3, 3)), "shape"),
            (jnp.array([[1.0, 0.0]] * 3), "positive"),
            (jnp.array([[1.0, -1.0]] * 3), "positive"),
            (jnp.array([[1.0, jnp.nan]] * 3), "positive"),
            (jnp.array([[1.0, jnp.inf]] * 3), "positive"),
        ],
    )
    def test_rejects(self, errors, match):
        """Wrong shape, zero, negative and non-finite errors raise."""
        with pytest.raises(ValueError, match=match):
            _check_error_array(errors, (3, 2))


# ---------------------------------------------------------------------------
# Losses


class TestMixtureLoss:
    """mixture_membership_loss with position_errors."""

    def _inputs(self):
        qs_meas = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 3.0]])
        qs_pred = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
        prob = jnp.full(3, 0.9)
        sigma = jnp.full(3, 0.1)
        mask = jnp.ones(3, dtype=bool)
        return qs_meas, qs_pred, prob, sigma, mask

    def test_zero_errors_match_none(self):
        """No error is the same likelihood as ``position_errors=None``."""
        qs_meas, qs_pred, prob, sigma, mask = self._inputs()
        kw: dict[str, Any] = {"log_bg_density": float(jnp.log(0.01))}
        loss0, resp0 = mixture_membership_loss(
            qs_meas, qs_pred, prob, sigma, mask, **kw
        )
        loss1, resp1 = mixture_membership_loss(
            qs_meas, qs_pred, prob, sigma, mask, position_errors=jnp.zeros((3, 2)), **kw
        )
        np.testing.assert_allclose(loss1, loss0, rtol=1e-6)
        np.testing.assert_allclose(resp1, resp0, rtol=1e-5, atol=1e-7)

    def test_error_explains_the_residual(self):
        """A star off the track is a member if its error is that large."""
        qs_meas, qs_pred, prob, sigma, mask = self._inputs()
        kw: dict[str, Any] = {"log_bg_density": float(jnp.log(0.01))}
        small = jnp.full((3, 2), 0.1)
        large = small.at[2].set(3.0)
        _, resp_small = mixture_membership_loss(
            qs_meas, qs_pred, prob, sigma, mask, position_errors=small, **kw
        )
        _, resp_large = mixture_membership_loss(
            qs_meas, qs_pred, prob, sigma, mask, position_errors=large, **kw
        )
        assert resp_small[2] < 0.01
        assert resp_large[2] > 0.5

    def test_error_is_per_axis(self):
        """An error along y does not explain a residual along x."""
        qs_meas, qs_pred, prob, sigma, mask = self._inputs()
        qs_meas = qs_meas.at[2].set(jnp.array([3.0, 0.0]))
        kw: dict[str, Any] = {"log_bg_density": float(jnp.log(0.01))}
        along_y = jnp.full((3, 2), 0.1).at[2, 1].set(3.0)
        _, resp = mixture_membership_loss(
            qs_meas, qs_pred, prob, sigma, mask, position_errors=along_y, **kw
        )
        assert resp[2] < 0.01


class TestDecoderLoss:
    """decoder_loss with position_errors."""

    def _inputs(self):
        qs_meas = jnp.array([[1.0, 0.0], [0.0, 2.0]])
        qs_pred = jnp.zeros((2, 2))
        t = jnp.zeros((2, 2))
        return {
            "qs_meas": qs_meas,
            "weights": jnp.ones(2),
            "qs_pred": qs_pred,
            "t_hat": t,
            "p_hat": t,
            "mask": jnp.ones(2, dtype=bool),
            "lambda_q": 1.0,
            "lambda_p": 0.0,
        }

    def test_unit_errors_match_none(self):
        """Errors of 1 leave the residual alone."""
        kw = self._inputs()
        np.testing.assert_allclose(
            decoder_loss(**kw, position_errors=jnp.ones((2, 2))), decoder_loss(**kw)
        )

    def test_residual_is_divided_by_its_error(self):
        """Each tracer's squared residual is divided by its error squared."""
        kw = self._inputs()
        err = jnp.array([[1.0, 1.0], [2.0, 2.0]])
        # (1**2 / 1 + 2**2 / 4) / 2 tracers
        np.testing.assert_allclose(decoder_loss(**kw, position_errors=err), 1.0)


# ---------------------------------------------------------------------------
# Normalizer


class TestTransformErrors:
    """StandardScalerNormalizer.transform_position_errors."""

    def test_scales_without_centering(self):
        """Errors are divided by the per-component std and not shifted."""
        pos = {"x": jnp.array([0.0, 2.0, 4.0]), "y": jnp.array([10.0, 10.5, 11.0])}
        vel = {"x": jnp.ones(3), "y": jnp.ones(3)}
        norm = pcf.nn.StandardScalerNormalizer(pos, vel)
        err = {"x": jnp.full(3, 0.5), "y": jnp.full(3, 0.5)}
        got = norm.transform_position_errors(err)
        np.testing.assert_allclose(got[:, 0], 0.5 / norm.q_std[0])
        np.testing.assert_allclose(got[:, 1], 0.5 / norm.q_std[1])

    def test_quantity_errors_use_their_unit(self):
        """Errors in a different unit from the positions are converted."""
        u = pytest.importorskip("unxt")
        x = jnp.array([0.0, 2.0, 4.0])
        pos = {"x": u.Q(x, "kpc"), "y": u.Q(x, "kpc")}
        vel = {"x": u.Q(jnp.ones(3), "km/s"), "y": u.Q(jnp.ones(3), "km/s")}
        norm = pcf.nn.StandardScalerNormalizer(pos, vel)
        plain = pcf.nn.StandardScalerNormalizer(
            {"x": x, "y": x}, {"x": jnp.ones(3), "y": jnp.ones(3)}
        )
        err_pc = {
            "x": u.Q(jnp.full(3, 500.0), "pc"),
            "y": u.Q(jnp.full(3, 500.0), "pc"),
        }
        err_kpc = {"x": jnp.full(3, 0.5), "y": jnp.full(3, 0.5)}
        np.testing.assert_allclose(
            norm.transform_position_errors(err_pc),
            plain.transform_position_errors(err_kpc),
            rtol=1e-5,
        )


# ---------------------------------------------------------------------------
# End to end


def _joint_config(**kw):
    return pcf.nn.TrainingConfig(
        n_epochs_encoder=400,
        n_epochs_decoder=300,
        n_epochs_both=300,
        batch_size=200,
        show_pbar=False,
        freeze_encoder_final_training=True,
        **kw,
    )


class TestTrainAutoencoderErrors:
    """train_autoencoder takes position_errors."""

    def test_weighted_centre_line(self):
        """Without the mixture the track follows the inverse-variance centre."""
        pos, vel = _two_lines()
        result = pcf.orderers.SOMOrderer(n_prototypes=10).order(pos, vel)
        err = {
            "x": jnp.full(200, 0.1),
            "y": jnp.concat([jnp.full(100, 0.1), jnp.full(100, 0.4)]),
        }
        ae, _, losses = pcf.nn.train_autoencoder(
            _model(pos, vel, result),
            result,
            config=_joint_config(),
            position_errors=err,
            key=jr.key(1),
        )
        assert bool(jnp.all(jnp.isfinite(losses)))
        y = ae(jnp.linspace(-0.8, 0.8, 9))["y"]
        np.testing.assert_allclose(y, 0.4**-2 / (0.1**-2 + 0.4**-2), atol=0.02)

    def test_equal_normalized_errors_reweight_nothing(self):
        """Errors that are equal in the normalized frame equal no errors."""
        pos, vel = _two_lines()
        result = pcf.orderers.SOMOrderer(n_prototypes=10).order(pos, vel)
        std = pcf.nn.StandardScalerNormalizer(pos, vel).q_std
        err = {"x": jnp.full(200, 0.3 * std[0]), "y": jnp.full(200, 0.3 * std[1])}
        kw = {"config": _joint_config(), "key": jr.key(1)}
        a, _, la = pcf.nn.train_autoencoder(_model(pos, vel, result), result, **kw)
        b, _, lb = pcf.nn.train_autoencoder(
            _model(pos, vel, result), result, position_errors=err, **kw
        )
        np.testing.assert_allclose(lb, la, rtol=1e-4)
        g = jnp.linspace(-0.8, 0.8, 9)
        np.testing.assert_allclose(b(g)["y"], a(g)["y"], atol=1e-4)

    def test_mixture_width_is_intrinsic(self):
        """With the mixture, errors lower the fitted width by their share of it."""
        n = 400
        k1, k2 = jr.split(jr.key(7))
        x = jnp.linspace(0.0, 10.0, n)
        # intrinsic width 0.1, measurement error 0.28: total about 0.3
        y = 0.1 * jr.normal(k1, (n,)) + 0.28 * jr.normal(k2, (n,))
        pos = {"x": x, "y": y}
        vel = {"x": jnp.ones(n), "y": jnp.zeros(n)}
        err = {"x": jnp.full(n, 1e-3), "y": jnp.full(n, 0.28)}
        result = pcf.orderers.SOMOrderer(n_prototypes=10).order(pos, vel)
        cfg = _joint_config(
            membership=pcf.nn.MixtureMembershipConfig(
                sigma_ceiling=(4.0, 2.0), sigma_init=1.0, background_density=1e-6
            )
        )
        widths = []
        for errors in (None, err):
            ae, _, losses = pcf.nn.train_autoencoder(
                _model(pos, vel, result),
                result,
                config=cfg,
                position_errors=errors,
                key=jr.key(1),
            )
            assert bool(jnp.all(jnp.isfinite(losses)))
            g = jnp.linspace(-0.5, 0.5, 11)
            widths.append(float(jnp.mean(jax.vmap(ae.model.width)(g))))
        without, with_errors = widths
        # The shared isotropic width is a fit to every axis, so with a tiny
        # along-track error it is not the intrinsic 0.1; it only falls.
        assert with_errors < 0.7 * without

    @pytest.mark.parametrize(
        ("errors", "match"),
        [
            ({"x": jnp.ones(200)}, "same keys"),
            ({"x": jnp.ones(200), "y": jnp.ones(200), "z": jnp.ones(200)}, "same keys"),
            ({"x": jnp.ones(200), "y": jnp.zeros(200)}, "positive"),
            ({"x": jnp.ones(200), "y": jnp.ones(5)}, "(shape|broadcast|stack)"),
        ],
    )
    def test_rejects_bad_errors(self, errors, match):
        """Wrong keys, non-positive values and wrong lengths raise."""
        pos, vel = _two_lines()
        result = pcf.orderers.SOMOrderer(n_prototypes=10).order(pos, vel)
        with pytest.raises((ValueError, TypeError), match=match):
            pcf.nn.train_autoencoder(
                _model(pos, vel, result),
                result,
                config=_joint_config(),
                position_errors=errors,
                key=jr.key(1),
            )


class TestResolvePositionErrors:
    """The joint loss's view of the errors."""

    def test_defaults(self):
        """No errors: zero in the mixture, unit precision otherwise."""
        ws = jnp.zeros((5, 4))
        mask = jnp.ones(5, bool)
        r = ae_mod._resolve_position_errors(None, ws, mask, mixture=True)
        assert r.shape == (5, 2)
        assert bool(jnp.all(r == 0))
        r = ae_mod._resolve_position_errors(None, ws, mask, mixture=False)
        assert bool(jnp.all(r == 1))

    def test_weighted_rescaled_to_mean_precision_one(self):
        """Masked rows do not enter the mean precision."""
        ws = jnp.zeros((4, 4))
        mask = jnp.array([True, True, True, False])
        e = jnp.array([[0.5, 0.5], [1.0, 1.0], [2.0, 2.0], [1e-6, 1e-6]])
        r = ae_mod._resolve_position_errors(e, ws, mask, mixture=False)
        prec = jnp.mean(1.0 / jnp.square(r), axis=1)
        np.testing.assert_allclose(jnp.mean(prec[:3]), 1.0, rtol=1e-5)

    def test_mixture_keeps_errors(self):
        """The mixture uses the errors as given."""
        e = jnp.full((3, 2), 0.3)
        r = ae_mod._resolve_position_errors(
            e, jnp.zeros((3, 4)), jnp.ones(3, bool), mixture=True
        )
        np.testing.assert_allclose(r, e)


class TestPosteriorMembership:
    """posterior_membership with position_errors."""

    def test_error_joins_the_width(self):
        """With errors the posterior uses the width sqrt(sigma^2 + e^2)."""
        pos, vel = _two_lines()
        result = pcf.orderers.SOMOrderer(n_prototypes=10).order(pos, vel)
        cfg = _joint_config(
            membership=pcf.nn.MixtureMembershipConfig(
                sigma_ceiling=(4.0, 1.0), sigma_init=0.3
            )
        )
        ae, _, _ = pcf.nn.train_autoencoder(
            _model(pos, vel, result), result, config=cfg, key=jr.key(1)
        )
        qs, ps = ae.model.normalizer.transform(pos, vel)
        ws = jnp.concat([qs, ps], axis=1)
        none = ae_mod.posterior_membership(ae.model, ws, background_density=0.5)
        zero = ae_mod.posterior_membership(
            ae.model, ws, background_density=0.5, position_errors=jnp.zeros((200, 2))
        )
        np.testing.assert_allclose(zero, none, atol=1e-5)

        # The same error on both axes is an isotropic width sqrt(sigma^2 + e^2).
        e = 0.4
        gamma, prob = jax.vmap(ae.model.encoder, (0, None))(ws, None)
        resid = ws[:, :2] - jax.vmap(ae.model.decoder, (0, None))(gamma, None)
        sigma = jax.vmap(ae.model.width)(gamma)
        want = membership_responsibility(
            prob,
            jnp.sum(jnp.square(resid), axis=1),
            jnp.sqrt(sigma**2 + e**2),
            log_bg_density=jnp.log(0.5),
            n_dims=2,
        )
        got = ae_mod.posterior_membership(
            ae.model, ws, background_density=0.5, position_errors=jnp.full((200, 2), e)
        )
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-6)


class TestFitTrack:
    """fit_track and bootstrap_track take position_errors."""

    def test_fit_track(self, curve, err, cfg):
        """fit_track runs with errors and returns finite losses."""
        _, fitted, losses = pcf.fit_track(
            curve.positions,
            curve.velocities,
            key=jr.key(0),
            n_prototypes=12,
            position_errors=err,
            training_config=cfg,
        )
        assert bool(jnp.all(jnp.isfinite(losses)))
        assert fitted.model.normalizer.n_spatial_dims == 2

    def test_bootstrap_track(self, curve, err, cfg):
        """bootstrap_track resamples the errors with their tracers."""
        ens = pcf.bootstrap_track(
            curve.positions,
            curve.velocities,
            key=jr.key(0),
            n_samples=2,
            n_prototypes=12,
            position_errors=err,
            training_config=cfg,
        )
        assert ens.reference.track_range is not None
        gamma = jnp.linspace(*ens.reference.track_range, 5)
        assert ens.offsets(gamma).shape == (2, 5, 2)

    @pytest.mark.trains_everywhere
    def test_bootstrap_resamples_each_error_with_its_tracer(
        self, curve, cfg, monkeypatch
    ):
        """A resampled tracer keeps its own error, not the error at its index."""
        from phasecurvefit._src import pipeline  # noqa: PLC0415

        pos = curve.positions
        # An error that is a function of the tracer's own position.
        err = {"x": 0.1 + pos["x"] ** 2, "y": 0.1 + pos["y"]}
        seen = []
        real = pipeline.fit_track

        def spy(p, v, **kw):
            seen.append((p, kw["position_errors"]))
            return real(p, v, **kw)

        monkeypatch.setattr(pipeline, "fit_track", spy)
        pcf.bootstrap_track(
            pos,
            curve.velocities,
            key=jr.key(0),
            n_samples=2,
            n_prototypes=12,
            position_errors=err,
            training_config=cfg,
        )
        assert len(seen) == 3  # the reference fit and two resamples
        for p, e in seen:
            np.testing.assert_allclose(e["x"], 0.1 + p["x"] ** 2)
            np.testing.assert_allclose(e["y"], 0.1 + p["y"])


class TestOrderCarriesErrors:
    """``order()`` accepts position_errors, validates and carries them."""

    def test_result_carries_errors(self, curve, err, orderer):
        """Every built-in orderer puts the errors on the result unchanged."""
        res = pcf.order(curve.positions, curve.velocities, orderer, position_errors=err)
        assert set(res.position_errors) == {"x", "y"}
        assert bool(jnp.all(res.position_errors["x"] == err["x"]))

    def test_default_pipeline_carries_errors(self, curve, err):
        """The default pipeline (MST then SOM) carries them."""
        res = pcf.order(curve.positions, curve.velocities, position_errors=err)
        assert bool(jnp.all(res.position_errors["y"] == err["y"]))

    def test_unset_by_default(self, curve):
        """Without errors the result has none."""
        res = pcf.order(curve.positions, curve.velocities)
        assert res.position_errors is None

    def test_key_mismatch_raises(self, curve, err):
        """Errors need the positions' keys."""
        with pytest.raises(ValueError, match="same keys"):
            pcf.order(
                curve.positions, curve.velocities, position_errors={"x": err["x"]}
            )

    def test_wrong_length_raises(self, curve):
        """One error per tracer."""
        bad = {"x": jnp.full(5, 0.1), "y": jnp.full(5, 0.1)}
        with pytest.raises(ValueError, match="one error per"):
            pcf.order(curve.positions, curve.velocities, position_errors=bad)

    @pytest.mark.parametrize("value", [0.0, -1.0, float("nan")])
    def test_nonpositive_raw_errors_raise(self, curve, err, value):
        """A zero, negative or NaN raw error is rejected before any transform."""
        bad = {"x": err["x"].at[3].set(value), "y": err["y"]}
        with pytest.raises(ValueError, match="finite and positive"):
            pcf.order(curve.positions, curve.velocities, position_errors=bad)

    def test_custom_orderer_without_the_keyword_still_works(self, curve):
        """An orderer predating position_errors is not handed the keyword."""

        class Old(pcf.orderers.AbstractOrderer):
            def order(  # type: ignore[override]  # predates position_errors, on purpose
                self,
                positions,
                velocities,
                *,
                metadata=None,  # noqa: ARG002
                init=None,  # noqa: ARG002
            ):
                return pcf.orderers.MSTOrderer().order(positions, velocities)

        res = pcf.order(curve.positions, curve.velocities, Old())
        assert res.position_errors is None

    def test_train_autoencoder_reads_errors_from_the_result(
        self, curve, err, fast_config
    ):
        """Errors on the result reach training, as weights do."""
        res = pcf.order(curve.positions, curve.velocities, position_errors=err)
        norm = pcf.nn.StandardScalerNormalizer(curve.positions, curve.velocities)
        model = pcf.nn.PathAutoencoder.make(
            normalizer=norm, gamma_range=res.gamma_range, key=jr.key(0)
        )
        _, _, with_errors = pcf.nn.train_autoencoder(
            model, res, config=fast_config(), key=jr.key(1)
        )
        assert isinstance(res, pcf.orderers.OrderingResult)
        _, _, without = pcf.nn.train_autoencoder(
            model,
            dataclasses.replace(res, position_errors=None),
            config=fast_config(),
            key=jr.key(1),
        )
        assert not bool(jnp.allclose(with_errors, without))

    def test_normalizer_without_error_support_raises_when_used(self):
        """A normalizer predating errors still builds; using errors raises."""

        class Old(pcf.nn.AbstractNormalizer):
            def __init__(self, qs, ps):
                super().__init__(qs, ps)  # type: ignore[safe-super]

            def transform(self, qs, ps):
                raise NotImplementedError

            def inverse_transform(self, qs, ps):
                raise NotImplementedError

            @property
            def n_spatial_dims(self):
                return 1

        with pytest.raises(NotImplementedError, match="does not support"):
            Old({}, {}).transform_position_errors({"x": jnp.ones(3)})


class TestQuantityErrors:
    """Quantity positions carry Quantity errors through order()."""

    def test_quantity_errors_are_carried(self, orderer):
        """Every orderer's Quantity dispatch accepts and carries the errors."""
        u = pytest.importorskip("unxt")
        n = 30
        t = jnp.linspace(0.0, 1.0, n)
        pos = {"x": u.Q(t, "kpc"), "y": u.Q(0.1 * jnp.sin(6 * t), "kpc")}
        vel = {"x": u.Q(jnp.ones(n), "km/s"), "y": u.Q(jnp.zeros(n), "km/s")}
        err = {"x": u.Q(jnp.full(n, 0.01), "kpc"), "y": u.Q(jnp.full(n, 0.01), "kpc")}
        meta = pcf.StateMetadata(usys=u.unitsystems.galactic)
        res = pcf.order(pos, vel, orderer, metadata=meta, position_errors=err)
        assert set(res.position_errors) == {"x", "y"}


class TestCheckPositionErrors:
    """The validation helper behind every orderer."""

    def test_checked_under_jit(self):
        """A bad error raises at run time under jit, and a good one passes."""
        pos = {"x": jnp.arange(3.0)}

        @jax.jit
        def run(e):
            checked = check_position_errors({"x": e}, pos)
            assert checked is not None
            return checked["x"]

        assert bool(jnp.all(run(jnp.array([0.1, 0.2, 0.3])) > 0))
        with pytest.raises(Exception, match="finite and positive"):
            run(jnp.array([0.1, -1.0, 0.3])).block_until_ready()

    def test_plain_errors_with_quantity_positions_raise(self):
        """Quantity positions need Quantity errors, caught at the boundary."""
        u = pytest.importorskip("unxt")
        pos = {"x": u.Q(jnp.arange(3.0), "kpc")}
        with pytest.raises(ValueError, match="must be a Quantity"):
            check_position_errors({"x": jnp.full(3, 0.1)}, pos)

    def test_quantity_errors_with_plain_positions_raise(self):
        """Quantity errors need Quantity positions."""
        u = pytest.importorskip("unxt")
        pos = {"x": jnp.arange(3.0)}
        with pytest.raises(ValueError, match="exactly when the positions are"):
            check_position_errors({"x": u.Q(jnp.full(3, 0.1), "kpc")}, pos)

    def test_list_errors_raise(self):
        """An error per key must be one array, not a list."""
        pos = {"x": jnp.arange(3.0)}
        with pytest.raises(ValueError, match="one array"):
            check_position_errors({"x": [jnp.ones(3), jnp.ones(3)]}, pos)

    def test_shuffled_input_keeps_errors_in_input_order(self, arc):
        """Errors stay aligned with the input tracers, not the ordering."""
        curve = arc(n=40, unit_velocity=True, shuffle=True)
        e = {"x": jnp.linspace(0.1, 1.0, 40), "y": jnp.linspace(1.0, 2.0, 40)}
        res = pcf.order(curve.positions, curve.velocities, position_errors=e)
        assert bool(jnp.all(res.position_errors["x"] == e["x"]))
        assert bool(jnp.all(res.position_errors["y"] == e["y"]))
