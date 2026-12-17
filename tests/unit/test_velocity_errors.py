"""Tests for per-tracer velocity errors in a phase-space track fit.

Velocity errors only mean something to a decoder that predicts a velocity. The
velocity weight ``lambda_v`` stands for an intrinsic velocity width
``sigma_v**2 = 1 / (2 * lambda_v)``, and an error adds to it in quadrature, so a
squared residual is divided by ``1 + 2 * lambda_v * error**2``. Zero error is the
loss without errors.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import phasecurvefit as pcf
from phasecurvefit._src.checks import _check_error_array, check_velocity_errors
from phasecurvefit._src.nn import autoencoder as ae_mod, train_state as ts_mod
from phasecurvefit._src.nn.autoencoder import compute_decoder_loss
from phasecurvefit._src.nn.phase_space_loss import _phase_space_sample_terms
from phasecurvefit._src.nn.physical import physical_scales
from phasecurvefit.nn import (
    MixtureMembershipConfig,
    PathAutoencoder,
    PhaseSpaceTrackNet,
    StandardScalerNormalizer,
    TrackNet,
)

pytest.importorskip("scipy")

N = 24


def _data(n=N, /):
    t = jnp.linspace(0.0, 2.0, n)
    pos = {"x": jnp.cos(t), "y": jnp.sin(t)}
    vel = {"x": -jnp.sin(t), "y": jnp.cos(t)}
    return pos, vel


def _model(*, phase_space=True, width=False):
    """Autoencoder with a small decoder, plus its normalized data and scales."""
    pos, vel = _data()
    norm = StandardScalerNormalizer(pos, vel)
    kq, kv, kae = jr.split(jr.key(0), 3)
    decoder = TrackNet(out_size=2, width_size=8, depth=1, key=kq)
    if phase_space:
        decoder = PhaseSpaceTrackNet(
            decoder, TrackNet(out_size=2, width_size=8, depth=1, key=kv), None
        )
    model = PathAutoencoder.make(
        norm,
        gamma_range=(0.0, 1.0),
        ordering_width_size=8,
        ordering_depth=1,
        decoder=decoder,
        key=kae,
    )
    if width:
        model = eqx.tree_at(
            lambda m: m.width,
            model,
            MixtureMembershipConfig(width_size=8, depth=1).make_width_net(
                key=jr.key(9)
            ),
            is_leaf=lambda x: x is None,
        )
    qs, ps = norm.transform(pos, vel)
    return model, jnp.concat([qs, ps], axis=1), physical_scales(norm, 2)


def _errors(n=N, /):
    """Return velocity errors that differ by sample and by axis."""
    return 0.5 + jr.uniform(jr.key(3), (n, 2))


def _error_dict(errors, /):
    """``errors`` (normalized, shape ``(N, 2)``) as a dict in data units."""
    norm = StandardScalerNormalizer(*_data())
    return {k: errors[:, i] * norm.p_std[i] for i, k in enumerate(("x", "y"))}


def _fit(trainer, plan, /, *, ordering=None, **prepare_kw):
    """Train `_model`'s phase-space decoder on `_data` with `TrackTrainer`.

    ``ordering`` defaults to the data in input order; ``prepare_kw`` (errors)
    go to `TrackTrainer.prepare`. Returns the per-epoch losses.
    """
    pos, vel = _data()
    if ordering is None:
        ordering = pcf.orderers.OrderingResult(
            pos, vel, jnp.arange(N), gamma_range=(0.0, 1.0)
        )
    decoder = _model()[0].decoder
    state = trainer.init(jr.key(0), pos, vel, ordering, plan=plan, decoder=decoder)
    data = trainer.prepare(pos, vel, ordering, **prepare_kw)
    return trainer.run(state, data)[1].loss


# ---------------------------------------------------------------------------
# Validation


class TestCheckVelocityErrors:
    """The dict check names the velocities, not the positions."""

    def _vel(self):
        return {"x": jnp.ones(3), "y": jnp.ones(3)}

    def test_none_passes_through(self):
        """No errors is ``None``."""
        assert check_velocity_errors(None, self._vel()) is None

    def test_returns_the_errors(self):
        """Valid errors come back unchanged."""
        err = {"x": jnp.full(3, 0.1), "y": jnp.full(3, 0.2)}
        out = check_velocity_errors(err, self._vel())
        assert out is not None
        np.testing.assert_allclose(out["y"], 0.2)

    @pytest.mark.parametrize(
        ("errors", "match"),
        [
            ({"x": jnp.ones(3)}, "velocity_errors needs the same keys as the velo"),
            (
                {"x": jnp.ones(3), "y": jnp.zeros(3)},
                "velocity_errors must be finite and positive",
            ),
            ({"x": jnp.ones(3), "y": jnp.ones(2)}, r"velocity_errors\['y'\] must have"),
        ],
    )
    def test_rejects(self, errors, match):
        """Wrong keys, non-positive values and wrong lengths raise."""
        with pytest.raises(ValueError, match=match):
            check_velocity_errors(errors, self._vel())

    def test_quantity_must_match(self):
        """Plain errors for Quantity velocities raise, as for positions."""
        u = pytest.importorskip("unxt")
        vel = {"x": u.Q(jnp.ones(3), "km/s"), "y": u.Q(jnp.ones(3), "km/s")}
        with pytest.raises(ValueError, match="must be a Quantity exactly when"):
            check_velocity_errors({"x": jnp.ones(3), "y": jnp.ones(3)}, vel)

    def test_array_check_names_the_errors(self):
        """The array form puts its name in the message."""
        with pytest.raises(ValueError, match="velocity_errors must have shape"):
            _check_error_array(jnp.ones(3), (3, 2), "velocity_errors")


# ---------------------------------------------------------------------------
# Normalizer


class TestTransformVelocityErrors:
    """StandardScalerNormalizer.transform_velocity_errors."""

    def test_scales_by_the_velocity_std(self):
        """Errors divide by the per-component velocity std, with no shift."""
        pos, vel = _data()
        norm = StandardScalerNormalizer(pos, vel)
        err = {"x": jnp.full(N, 0.5), "y": jnp.full(N, 0.25)}
        got = norm.transform_velocity_errors(err)
        np.testing.assert_allclose(got[:, 0], 0.5 / norm.p_std[0], rtol=1e-6)
        np.testing.assert_allclose(got[:, 1], 0.25 / norm.p_std[1], rtol=1e-6)

    def test_quantity_errors_use_their_unit(self):
        """Errors in another velocity unit are converted."""
        u = pytest.importorskip("unxt")
        x = jnp.array([0.0, 2.0, 4.0])
        pos = {"x": u.Q(x, "kpc"), "y": u.Q(x, "kpc")}
        vel = {"x": u.Q(x, "km/s"), "y": u.Q(2 * x, "km/s")}
        norm = StandardScalerNormalizer(pos, vel)
        err_ms = {
            "x": u.Q(jnp.full(3, 500.0), "m/s"),
            "y": u.Q(jnp.full(3, 500.0), "m/s"),
        }
        got = norm.transform_velocity_errors(err_ms)
        p_std = u.ustrip("km/s", norm.p_std)
        np.testing.assert_allclose(got[:, 0], 0.5 / p_std[0], rtol=1e-5)
        np.testing.assert_allclose(got[:, 1], 0.5 / p_std[1], rtol=1e-5)

    def test_a_normalizer_without_support_says_so(self):
        """The base method refuses, naming the class and the method to write."""

        class _Bare(pcf.nn.AbstractNormalizer):
            def __init__(self, qs, ps):
                super().__init__(qs, ps)  # type: ignore[safe-super]

            def transform(self, qs, ps):
                raise NotImplementedError

            def inverse_transform(self, qs, ps):
                raise NotImplementedError

            @property
            def n_spatial_dims(self):
                return 2

        bare = _Bare({}, {})
        with pytest.raises(NotImplementedError, match="transform_velocity_errors"):
            bare.transform_velocity_errors({})


# ---------------------------------------------------------------------------
# Losses


def test_sample_term_adds_the_error_to_the_intrinsic_width():
    """Each squared residual is divided by ``1 + 2 * lambda_v * error**2``."""
    model, ws, _ = _model()
    gamma = jnp.linspace(0.0, 1.0, N)
    err = _errors()
    lam = 3.0
    got, _ = _phase_space_sample_terms(
        model.decoder, ws, gamma, None, jr.key(0), velocity_errors=err, lambda_v=lam
    )
    v_pred = jax.vmap(model.decoder.velocity)(gamma)
    want = jnp.sum(jnp.square(ws[:, 2:] - v_pred) / (1 + 2 * lam * err**2), axis=1)
    np.testing.assert_allclose(got, want, rtol=1e-5)


def test_tiny_errors_change_nothing():
    """An error far below the intrinsic width leaves the residual alone."""
    model, ws, _ = _model()
    gamma = jnp.linspace(0.0, 1.0, N)
    bare, _ = _phase_space_sample_terms(model.decoder, ws, gamma, None, jr.key(0))
    tiny, _ = _phase_space_sample_terms(
        model.decoder,
        ws,
        gamma,
        None,
        jr.key(0),
        velocity_errors=jnp.full((N, 2), 1e-6),
    )
    np.testing.assert_allclose(tiny, bare, rtol=1e-6)


def _loss(model, ws, scales, /, *, velocity_errors=None, **kw):
    """Joint loss with every sample a member."""
    kw = {
        "lambda_q": 1.0,
        "lambda_p": 1.0,
        "member_threshold": -1.0,
        "scales": scales,
        "key": jr.key(7),
    } | kw
    n = ws.shape[0]
    fill = jnp.zeros if kw.get("membership") is not None else jnp.ones
    return compute_decoder_loss(
        model,
        ws,
        jnp.ones(n),
        fill((n, ws.shape[1] // 2)),
        jnp.ones(n, dtype=bool),
        velocity_errors=velocity_errors,
        **kw,
    )


def _velocity_term(model, ws, scales, errors, /, **kw):
    """Return the loss's velocity term alone: the loss less its lambda_v=0 value."""
    on = _loss(model, ws, scales, velocity_errors=errors, lambda_v=1.0, **kw)
    off = _loss(model, ws, scales, velocity_errors=errors, lambda_v=0.0, **kw)
    return on - off


def test_legacy_velocity_term_is_the_error_weighted_mean():
    """In the default loss the velocity term is the mean of the weighted residual."""
    model, ws, scales = _model()
    err = _errors()
    got = _velocity_term(model, ws, scales, err)
    _, skey1, skey2 = jr.split(jr.key(7), 3)
    gamma, _ = jax.vmap(model.encoder, (0, None))(ws, skey1)
    v_pred = jax.vmap(model.decoder.velocity, (0, None))(gamma, skey2)
    want = jnp.mean(jnp.sum(jnp.square(ws[:, 2:] - v_pred) / (1 + 2 * err**2), axis=1))
    np.testing.assert_allclose(got, want, rtol=1e-4)


def test_mixture_velocity_term_uses_the_errors():
    """In the mixture the velocity term changes with the errors too."""
    model, ws, scales = _model(width=True)
    kw = {
        "membership": MixtureMembershipConfig(),
        "log_bg_density": -1e4,  # every sample is a member
    }
    bare = _velocity_term(model, ws, scales, None, **kw)
    weighted = _velocity_term(model, ws, scales, _errors(), **kw)
    assert not jnp.allclose(weighted, bare, rtol=1e-3)


def test_mixture_velocity_term_is_the_error_weighted_mean():
    """With every sample a member the mixture's term is the weighted mean."""
    model, ws, scales = _model(width=True)
    err = _errors()
    kw = {"membership": MixtureMembershipConfig(), "log_bg_density": -1e4}
    got = _velocity_term(model, ws, scales, err, **kw)
    _, skey1, skey2 = jr.split(jr.key(7), 3)
    gamma, _ = jax.vmap(model.encoder, (0, None))(ws, skey1)
    v_pred = jax.vmap(model.decoder.velocity, (0, None))(gamma, skey2)
    want = jnp.mean(jnp.sum(jnp.square(ws[:, 2:] - v_pred) / (1 + 2 * err**2), axis=1))
    np.testing.assert_allclose(got, want, rtol=1e-3)


def test_errors_reach_the_velocity_network_gradient():
    """A sample with a huge error barely moves the velocity network."""
    model, ws, scales = _model()
    ws_bad = ws.at[0, 2:].add(100.0)
    flat = jnp.ones((N, 2))
    big = flat.at[0].set(1e3)

    def grad_norm(errors):
        g = eqx.filter_grad(
            lambda m: _loss(m, ws_bad, scales, velocity_errors=errors, lambda_q=0.0)
        )(model)
        leaves = jax.tree.leaves(eqx.filter(g.decoder.v, eqx.is_array))
        return jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in leaves))

    assert grad_norm(big) < 0.1 * grad_norm(flat)


# ---------------------------------------------------------------------------
# The joint trainer


def test_q_only_decoder_rejects_velocity_errors():
    """A decoder with no velocity cannot use velocity errors, and says so."""
    model, ws, _ = _model(phase_space=False)
    cfg = ae_mod.EncoderDecoderTrainingConfig(
        n_epochs=2, batch_size=10, show_pbar=False
    )
    with pytest.raises(ValueError, match="phase-space decoder"):
        ae_mod.train_ordering_and_track_net(
            model,
            ws,
            jnp.ones(N, bool),
            cfg,
            velocity_errors=_errors(),
            key=jr.key(0),
        )


def test_prepare_rejects_bad_errors(fast_training):
    """``TrackTrainer.prepare`` checks the shape of the velocity errors."""
    pos, vel = _data()
    ordering = pcf.orderers.OrderingResult(
        pos, vel, jnp.arange(N), gamma_range=(0.0, 1.0)
    )
    trainer, _ = fast_training()
    bad = {"x": jnp.ones(N - 1), "y": jnp.ones(N - 1)}
    with pytest.raises(ValueError, match=r"velocity_errors\['x'\] must have shape"):
        trainer.prepare(pos, vel, ordering, velocity_errors=bad)


@pytest.mark.parametrize("membership", [False, True])
def test_trains_with_velocity_errors(fast_training, membership):
    """A phase-space fit with velocity errors runs and is finite, with and without."""
    trainer, plan = fast_training(
        membership=MixtureMembershipConfig() if membership else None,
        batch_size=7,  # not a divisor of N, so the errors are padded too
    )
    losses = _fit(trainer, plan, velocity_errors=_error_dict(_errors()))
    assert bool(jnp.all(jnp.isfinite(losses)))


def test_training_converts_the_results_errors(fast_training, monkeypatch):
    """Training normalizes the velocity errors it reads from the result."""
    pos, vel = _data()
    ve = {"x": jnp.full(N, 0.2), "y": jnp.full(N, 0.4)}
    result = pcf.order(pos, vel, velocity_errors=ve)
    model, _, _ = _model()
    seen = {}
    real = ae_mod._joint_problem

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(ts_mod, "_joint_problem", spy)
    _fit(*fast_training(), ordering=result)
    want = model.normalizer.transform_velocity_errors(ve)
    # The trainer sees the errors rescaled; the direction of the rescale is
    # one factor for every sample and axis pair, so ratios survive. Rows past
    # N are the padding of `prepare`.
    got = seen["velocity_errors"][:N]
    np.testing.assert_allclose(
        got[:, 1] / got[:, 0], want[:, 1] / want[:, 0], rtol=1e-5
    )


# ---------------------------------------------------------------------------
# The orderers carry them


@pytest.fixture
def curve(arc):
    """Build a noiseless half-circle of 40 tracers with unit-speed velocities."""
    return arc(n=40, unit_velocity=True, shuffle=False)


@pytest.fixture
def verr():
    """Build a 0.1 velocity error on each of the 40 tracers, on both axes."""
    return {"x": jnp.full(40, 0.1), "y": jnp.full(40, 0.2)}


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


class TestOrderCarriesErrors:
    """``order()`` accepts velocity_errors, validates and carries them."""

    def test_result_carries_errors(self, curve, verr, orderer):
        """Every built-in orderer puts the errors on the result unchanged."""
        res = pcf.order(
            curve.positions, curve.velocities, orderer, velocity_errors=verr
        )
        assert set(res.velocity_errors) == {"x", "y"}
        assert bool(jnp.all(res.velocity_errors["y"] == verr["y"]))
        assert res.position_errors is None

    def test_default_pipeline_carries_errors(self, curve, verr):
        """The default pipeline (MST then SOM) carries them."""
        res = pcf.order(curve.positions, curve.velocities, velocity_errors=verr)
        assert bool(jnp.all(res.velocity_errors["x"] == verr["x"]))

    def test_unset_by_default(self, curve):
        """Without errors the result has none."""
        res = pcf.order(curve.positions, curve.velocities)
        assert res.velocity_errors is None

    def test_key_mismatch_raises(self, curve, verr):
        """Errors need the velocities' keys."""
        with pytest.raises(ValueError, match="velocity_errors needs the same keys"):
            pcf.order(
                curve.positions, curve.velocities, velocity_errors={"x": verr["x"]}
            )

    @pytest.mark.parametrize("value", [0.0, -1.0, float("nan")])
    def test_nonpositive_errors_raise(self, curve, verr, value):
        """A zero, negative or NaN error is rejected."""
        bad = {"x": verr["x"].at[3].set(value), "y": verr["y"]}
        with pytest.raises(ValueError, match="velocity_errors must be finite"):
            pcf.order(curve.positions, curve.velocities, velocity_errors=bad)

    def test_custom_orderer_without_the_keyword_still_works(self, curve):
        """An orderer predating velocity_errors is not handed the keyword."""

        class Old(pcf.orderers.AbstractOrderer):
            def order(  # type: ignore[override]  # predates velocity_errors, on purpose
                self,
                positions,
                velocities,
                *,
                metadata=None,  # noqa: ARG002
                init=None,  # noqa: ARG002
            ):
                return pcf.orderers.MSTOrderer().order(positions, velocities)

        res = pcf.order(curve.positions, curve.velocities, Old())
        assert res.velocity_errors is None

    def test_shuffled_input_keeps_errors_in_input_order(self, arc):
        """Errors stay aligned with the input tracers, not the ordering."""
        shuffled = arc(n=40, unit_velocity=True, shuffle=True)
        e = {"x": jnp.linspace(0.1, 1.0, 40), "y": jnp.linspace(1.0, 2.0, 40)}
        res = pcf.order(shuffled.positions, shuffled.velocities, velocity_errors=e)
        assert bool(jnp.all(res.velocity_errors["x"] == e["x"]))

    def test_quantity_errors_are_carried(self, orderer):
        """Every orderer's Quantity dispatch accepts and carries the errors."""
        u = pytest.importorskip("unxt")
        n = 30
        t = jnp.linspace(0.0, 1.0, n)
        pos = {"x": u.Q(t, "kpc"), "y": u.Q(0.1 * jnp.sin(6 * t), "kpc")}
        vel = {"x": u.Q(jnp.ones(n), "km/s"), "y": u.Q(jnp.zeros(n), "km/s")}
        err = {"x": u.Q(jnp.full(n, 0.01), "km/s"), "y": u.Q(jnp.full(n, 0.01), "km/s")}
        meta = pcf.StateMetadata(usys=u.unitsystems.galactic)
        res = pcf.order(pos, vel, orderer, metadata=meta, velocity_errors=err)
        assert set(res.velocity_errors) == {"x", "y"}

    def test_plain_errors_with_quantity_velocities_raise(self):
        """Quantity velocities need Quantity errors, caught at the boundary."""
        u = pytest.importorskip("unxt")
        pos = {"x": u.Q(jnp.arange(30.0), "kpc")}
        vel = {"x": u.Q(jnp.ones(30), "km/s")}
        meta = pcf.StateMetadata(usys=u.unitsystems.galactic)
        with pytest.raises(ValueError, match="must be a Quantity exactly when"):
            pcf.order(
                pos,
                vel,
                pcf.orderers.MSTOrderer(),
                metadata=meta,
                velocity_errors={"x": jnp.full(30, 0.1)},
            )


@pytest.mark.parametrize("membership", [False, True])
def test_position_and_velocity_errors_together(fast_training, membership):
    """Position and velocity errors can be given at once, in either loss."""
    trainer, plan = fast_training(
        membership=MixtureMembershipConfig() if membership else None,
        batch_size=7,
    )
    norm = StandardScalerNormalizer(*_data())
    e = _errors()
    pe = {k: e[:, i] * norm.q_std[i] for i, k in enumerate(("x", "y"))}
    both = _fit(trainer, plan, position_errors=pe, velocity_errors=_error_dict(e))
    pos_only = _fit(trainer, plan, position_errors=pe)
    assert bool(jnp.all(jnp.isfinite(both)))
    assert not bool(jnp.allclose(both, pos_only))


def test_result_carries_both_kinds_of_errors():
    """``order()`` puts both on the result, and training reads both from it."""
    pos, vel = _data()
    pe = {"x": jnp.full(N, 0.05), "y": jnp.full(N, 0.05)}
    ve = {"x": jnp.full(N, 0.2), "y": jnp.full(N, 0.3)}
    res = pcf.order(pos, vel, position_errors=pe, velocity_errors=ve)
    assert bool(jnp.all(res.position_errors["x"] == pe["x"]))
    assert bool(jnp.all(res.velocity_errors["y"] == ve["y"]))


def test_explicit_errors_override_the_results(fast_training, monkeypatch):
    """Errors passed to ``TrackTrainer.prepare`` replace the ones on the result."""
    pos, vel = _data()
    on_result = {"x": jnp.full(N, 0.2), "y": jnp.full(N, 0.2)}
    explicit = {"x": jnp.full(N, 0.1), "y": jnp.full(N, 0.4)}
    result = pcf.order(pos, vel, velocity_errors=on_result)
    model, _, _ = _model()
    seen = {}
    real = ae_mod._joint_problem

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(ts_mod, "_joint_problem", spy)
    _fit(*fast_training(), ordering=result, velocity_errors=explicit)
    got = seen["velocity_errors"][:N]
    want = model.normalizer.transform_velocity_errors(explicit)
    # The trainer rescales by one factor, so the ratio of the axes survives.
    np.testing.assert_allclose(
        got[:, 1] / got[:, 0], want[:, 1] / want[:, 0], rtol=1e-5
    )
