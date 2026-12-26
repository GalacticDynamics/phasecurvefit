"""Tests for physical-direction helpers and the phase-space autoencoder API."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jaxtyping import Array, Float

import phasecurvefit as pcf
from phasecurvefit._src.nn.physical import physical_scales, physical_unit_vectors
from phasecurvefit.nn import (
    AbstractTrackNet,
    PathAutoencoder,
    PhaseSpaceTrackNet,
    StandardScalerNormalizer,
    TrackNet,
)


class _Line(AbstractTrackNet):
    """A hand-built decoder ``w * gamma + b``."""

    w: Float[Array, " D"]
    b: Float[Array, " D"]
    out_size: int = eqx.field(static=True)

    def __init__(self, w, b):
        self.w = jnp.asarray(w)
        self.b = jnp.asarray(b)
        self.out_size = self.w.shape[0]

    def __call__(self, gamma, /, key=None):  # noqa: ARG002
        return self.w * gamma + self.b


A = jnp.array([1.0, 2.0])
N = 50
GAMMA = jnp.linspace(0.0, 1.0, N)


def _line_data(offset):
    """Build a straight track whose velocity is along the track, with a bulk offset."""
    c = offset + (2 * GAMMA - 1)
    qs = {"x": A[0] * GAMMA, "y": A[1] * GAMMA}
    ps = {"vx": A[0] * c, "vy": A[1] * c}
    return qs, ps


def _aligned_autoencoder(offset):
    qs, ps = _line_data(offset)
    norm = StandardScalerNormalizer(qs, ps)
    # Standardized q and v are each linear in gamma.
    q = _Line(A / norm.q_std, -norm.q_mean / norm.q_std)
    v = _Line(2 * A / norm.p_std, ((offset - 1) * A - norm.p_mean) / norm.p_std)
    decoder = PhaseSpaceTrackNet(q, v)
    ae = PathAutoencoder.make(
        norm, gamma_range=(0.0, 1.0), decoder=decoder, key=jr.key(0)
    )
    return ae, qs, ps


def test_scales_match_standard_scaler():
    qs, ps = _line_data(3.0)
    norm = StandardScalerNormalizer(qs, ps)
    scales = physical_scales(norm, 2)
    np.testing.assert_allclose(scales.q_scale, norm.q_std, rtol=1e-5)
    np.testing.assert_allclose(scales.p_scale, norm.p_std, rtol=1e-5)
    np.testing.assert_allclose(scales.p_shift, norm.p_mean, rtol=1e-5)


def test_aligned_orbit_has_zero_misalignment():
    ae, _, _ = _aligned_autoencoder(3.0)
    theta = ae.misalignment(GAMMA)
    assert theta.shape == (N,)
    assert jnp.all(theta < 1e-3)


def test_bulk_velocity_offset_is_handled():
    # The mean velocity is ~100x its spread, in float32.
    ae, _, ps = _aligned_autoencoder(100.0)
    assert ps["vx"].dtype == jnp.float32
    assert jnp.mean(ps["vx"]) > 50 * jnp.std(ps["vx"])
    theta = ae.misalignment(GAMMA)
    assert jnp.all(theta < 1e-2)


def test_misalignment_scalar_gamma():
    ae, _, _ = _aligned_autoencoder(3.0)
    theta = ae.misalignment(jnp.array(0.4))
    assert theta.shape == ()
    assert theta < 1e-3


def test_misalignment_uses_physical_not_standardized_directions():
    # Velocity along (1, 1) physically, but the track runs along (1, 2).
    ae, _, _ = _aligned_autoencoder(3.0)
    norm = ae.normalizer
    v = _Line(jnp.zeros(2), (jnp.array([1.0, 1.0]) - norm.p_mean) / norm.p_std)
    decoder = eqx.tree_at(lambda d: d.v, ae.decoder, v)
    ae = eqx.tree_at(lambda m: m.decoder, ae, decoder)
    expected = jnp.arccos(
        jnp.dot(A, jnp.array([1.0, 1.0])) / (jnp.linalg.norm(A) * jnp.sqrt(2.0))
    )
    np.testing.assert_allclose(ae.misalignment(GAMMA), expected, rtol=1e-3)


def test_zero_tangent_is_finite():
    ae, _, _ = _aligned_autoencoder(3.0)
    flat = _Line(jnp.zeros(2), ae.decoder.q.b)
    decoder = eqx.tree_at(lambda d: d.q, ae.decoder, flat)
    ae = eqx.tree_at(lambda m: m.decoder, ae, decoder)
    scales = physical_scales(ae.normalizer, 2)

    v_hat, t_hat = physical_unit_vectors(ae.decoder, jnp.array(0.5), scales)
    assert jnp.all(jnp.isfinite(v_hat))
    np.testing.assert_array_equal(t_hat, jnp.zeros(2))
    assert jnp.all(jnp.isfinite(ae.misalignment(GAMMA)))

    def loss(m):
        return jnp.sum(m.misalignment(GAMMA))

    grads = eqx.filter_grad(loss)(ae)
    assert all(
        jnp.all(jnp.isfinite(g))
        for g in jax.tree.leaves(eqx.filter(grads, eqx.is_array))
    )


def test_gamma_is_stop_gradient_but_decoder_is_not():
    ae, _, _ = _aligned_autoencoder(3.0)
    decoder = PhaseSpaceTrackNet(
        TrackNet(out_size=2, width_size=8, depth=2, key=jr.key(1)),
        TrackNet(out_size=2, width_size=8, depth=2, key=jr.key(2)),
    )
    scales = physical_scales(ae.normalizer, 2)

    def angle(dec, g):
        v_hat, t_hat = physical_unit_vectors(dec, g, scales)
        return jnp.dot(v_hat, t_hat)

    g_decoder = eqx.filter_grad(angle)(decoder, jnp.array(0.3))
    leaves = jax.tree.leaves(eqx.filter(g_decoder, eqx.is_array))
    assert any(jnp.any(leaf != 0) for leaf in leaves)
    assert jax.grad(angle, argnums=1)(decoder, jnp.array(0.3)) == 0


def test_decode_phase_space_round_trip():
    ae, qs, ps = _aligned_autoencoder(3.0)
    q_dec, p_dec = ae.decode_phase_space(GAMMA)
    for k in qs:
        np.testing.assert_allclose(q_dec[k], qs[k], atol=1e-5)
    for k in ps:
        np.testing.assert_allclose(p_dec[k], ps[k], atol=1e-4)


def test_decode_phase_space_matches_raw_outputs_and_decode():
    ae, _, _ = _aligned_autoencoder(3.0)
    q_norm, v_norm = jax.vmap(ae.decoder.phase_space, (0, None))(GAMMA, None)
    q_ref, p_ref = ae.normalizer.inverse_transform(q_norm, v_norm)
    q_dec, p_dec = ae.decode_phase_space(GAMMA)
    for k in q_ref:
        np.testing.assert_array_equal(q_dec[k], q_ref[k])
    for k in p_ref:
        np.testing.assert_array_equal(p_dec[k], p_ref[k])
    q_only = ae.decode(GAMMA)
    for k in q_only:
        np.testing.assert_allclose(q_dec[k], q_only[k], rtol=1e-6)


def test_decode_phase_space_scalar_gamma():
    ae, _, _ = _aligned_autoencoder(3.0)
    q_dec, p_dec = ae.decode_phase_space(jnp.array(0.5))
    assert all(v.shape == () for v in q_dec.values())
    assert all(v.shape == () for v in p_dec.values())


def _qonly_autoencoder():
    qs, ps = _line_data(3.0)
    norm = StandardScalerNormalizer(qs, ps)
    return PathAutoencoder.make(norm, gamma_range=(0.0, 1.0), key=jr.key(0))


def test_decode_phase_space_rejects_qonly_decoder():
    with pytest.raises(TypeError, match="phase_space"):
        _qonly_autoencoder().decode_phase_space(GAMMA)


def test_misalignment_rejects_qonly_decoder():
    with pytest.raises(TypeError, match="tangent"):
        _qonly_autoencoder().misalignment(GAMMA)


def test_exports_unchanged():
    assert not hasattr(pcf.nn, "physical_scales")


_T = jnp.linspace(0.0, 1.0, 10)


@pytest.mark.parametrize(
    "vel_keys",
    [("y", "x"), ("vy", "vx")],
    ids=["same-names", "v-prefixed"],
)
def test_scales_reject_velocity_keys_in_another_order(vel_keys):
    qs = {"x": _T, "y": 2 * _T}
    ps = dict.fromkeys(vel_keys, 1 + _T)
    norm = StandardScalerNormalizer(qs, ps)
    with pytest.raises(ValueError, match="order"):
        physical_scales(norm, 2)


@pytest.mark.parametrize(
    "vel_keys",
    [("x", "y"), ("vx", "vy"), ("a", "b")],
    ids=["same-names", "v-prefixed", "unrelated"],
)
def test_scales_accept_matching_or_unrelated_velocity_keys(vel_keys):
    qs = {"x": _T, "y": 2 * _T}
    ps = dict.fromkeys(vel_keys, 1 + _T)
    norm = StandardScalerNormalizer(qs, ps)
    assert physical_scales(norm, 2).p_scale.shape == (2,)


def test_physical_unit_vectors_in_three_dimensions():
    """In 3D the unit velocity and tangent of an aligned line agree, and are unit."""
    from phasecurvefit._src.nn.physical import PhysicalScales  # noqa: PLC0415

    w = jnp.array([1.0, 2.0, -2.0])
    decoder = PhaseSpaceTrackNet(_Line(w, jnp.zeros(3)), _Line(3.0 * w, jnp.zeros(3)))
    scales = PhysicalScales(
        q_scale=jnp.ones(3), p_scale=jnp.ones(3), p_shift=jnp.zeros(3)
    )
    v_hat, t_hat = physical_unit_vectors(decoder, jnp.asarray(0.5), scales)
    np.testing.assert_allclose(jnp.linalg.norm(t_hat), 1.0, rtol=1e-6)
    np.testing.assert_allclose(v_hat, t_hat, atol=1e-6)
    np.testing.assert_allclose(t_hat, w / 3.0, atol=1e-6)


def test_quantity_normalizer_gives_the_same_scales_and_trains():
    """A normalizer built from Quantities works for phase-space training."""
    u = pytest.importorskip("unxt")
    t = jnp.linspace(0.0, 1.0, 30)
    qx, qy = jnp.cos(t), jnp.sin(t)
    vx, vy = -jnp.sin(t), jnp.cos(t)
    pos = {"x": u.Quantity(qx, "kpc"), "y": u.Quantity(qy, "kpc")}
    vel = {"x": u.Quantity(vx, "km/s"), "y": u.Quantity(vy, "km/s")}
    norm_q = StandardScalerNormalizer(pos, vel)
    norm_a = StandardScalerNormalizer({"x": qx, "y": qy}, {"x": vx, "y": vy})
    sq, sa = physical_scales(norm_q, 2), physical_scales(norm_a, 2)
    np.testing.assert_allclose(sq.q_scale, sa.q_scale, rtol=1e-5)
    np.testing.assert_allclose(sq.p_scale, sa.p_scale, rtol=1e-5)
    np.testing.assert_allclose(sq.p_shift, sa.p_shift, atol=1e-5)

    decoder = PhaseSpaceTrackNet(
        TrackNet(out_size=2, width_size=8, depth=1, key=jr.key(0)),
        TrackNet(out_size=2, width_size=8, depth=1, key=jr.key(1)),
    )
    model = PathAutoencoder.make(
        norm_q, gamma_range=(0.0, 1.0), decoder=decoder, key=jr.key(2)
    )
    assert bool(jnp.all(jnp.isfinite(model.misalignment(jnp.linspace(0.0, 1.0, 4)))))
    ordering = pcf.orderers.OrderingResult(
        pos, vel, jnp.arange(30), gamma_range=(0.0, 1.0)
    )
    trainer = pcf.nn.TrackTrainer()
    state = trainer.init(
        jr.key(3),
        pos,
        vel,
        ordering,
        plan=pcf.nn.Plan(encoder=2, decoder=2, joint=2),
        decoder=decoder,
        normalizer=norm_q,
    )
    _, info = trainer.run(state, trainer.prepare(pos, vel, ordering))
    assert bool(jnp.all(jnp.isfinite(info.loss)))
