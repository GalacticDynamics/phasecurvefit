"""Tests for the autoencoder normalizers."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

import phasecurvefit as pcf
from phasecurvefit._src.nn.normalize import AbstractNormalizer


def _plain():
    qs = {"x": jnp.array([0.0, 1.0, 2.0]), "y": jnp.array([0.5, 1.5, 2.5])}
    ps = {"vx": jnp.array([1.0, 1.0, 2.0]), "vy": jnp.array([0.0, 1.0, 1.0])}
    return qs, ps


def _quantity():
    u = pytest.importorskip("unxt")
    qs, ps = _plain()
    return (
        {k: u.Q(v, "kpc") for k, v in qs.items()},
        {k: u.Q(v, "km/s") for k, v in ps.items()},
    )


@pytest.mark.parametrize("make_data", [_plain, _quantity], ids=["array", "quantity"])
def test_standard_scaler_calls_base_init_once(monkeypatch, make_data):
    """Each ``__init__`` overload reaches the abstract base ``__init__`` once.

    The base is a plain (non-plum) no-op, so ``super().__init__`` must stop
    there rather than re-entering the subclass's plum dispatch.
    """
    calls = []
    monkeypatch.setattr(
        AbstractNormalizer, "__init__", lambda self, *_, **__: calls.append(self)
    )
    qs, ps = make_data()
    normalizer = pcf.nn.StandardScalerNormalizer(qs, ps)
    assert calls == [normalizer]


def test_standard_scaler_is_a_pytree():
    """The statistics are the leaves, so a normalizer can cross a ``jit`` boundary."""
    qs, ps = _plain()
    norm = pcf.nn.StandardScalerNormalizer(qs, ps)
    leaves, treedef = jax.tree.flatten(norm)
    assert len(leaves) == 4
    back = jax.tree.unflatten(treedef, leaves)
    assert type(back) is type(norm)
    assert back.q_comps == norm.q_comps
    assert back.p_comps == norm.p_comps
    assert back.n_spatial_dims == norm.n_spatial_dims
    for got, want in zip(
        (back.q_mean, back.q_std, back.p_mean, back.p_std),
        (norm.q_mean, norm.q_std, norm.p_mean, norm.p_std),
        strict=True,
    ):
        assert jnp.array_equal(got, want)
    # Mapping over it keeps the structure.
    scaled = jax.tree.map(lambda x: 2 * x, norm)
    assert jnp.array_equal(scaled.q_mean, 2 * norm.q_mean)
    assert scaled.q_comps == norm.q_comps


def test_standard_scaler_can_be_returned_from_jit():
    """A normalizer built under ``jit`` comes out with arrays, not tracers."""
    qs, ps = _plain()
    out = eqx.filter_jit(lambda q, p: pcf.nn.StandardScalerNormalizer(q, p))(qs, ps)
    expected = pcf.nn.StandardScalerNormalizer(qs, ps)
    assert jnp.allclose(out.q_mean, expected.q_mean)
    assert jnp.allclose(out.p_std, expected.p_std)
    t_q, _ = out.transform(qs, ps)
    assert jnp.isfinite(t_q).all()
