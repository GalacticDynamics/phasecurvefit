"""Tests for the von Mises-Fisher prior and the velocity-tangent couplings."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from phasecurvefit._src.nn.coupling import vmf_neg_log_prior
from phasecurvefit.nn import (
    AbstractCoupling,
    LearnedTangentCoupling,
    SoftTangentCoupling,
)


def _circle_integral(kappa: float) -> float:
    theta = np.linspace(0.0, 2 * np.pi, 20001)
    nlp = vmf_neg_log_prior(jnp.cos(theta), kappa, n_dims=2)
    return float(np.trapezoid(np.exp(-np.asarray(nlp, dtype=float)), theta))


def _sphere_integral(kappa: float) -> float:
    theta = np.linspace(0.0, np.pi, 20001)
    nlp = vmf_neg_log_prior(jnp.cos(theta), kappa, n_dims=3)
    dens = np.exp(-np.asarray(nlp, dtype=float))
    return float(np.trapezoid(dens * 2 * np.pi * np.sin(theta), theta))


@pytest.mark.parametrize("kappa", [0.5, 5.0, 50.0])
def test_vmf_density_integrates_to_one_circle(kappa):
    assert _circle_integral(kappa) == pytest.approx(1.0, rel=1e-3)


@pytest.mark.parametrize("kappa", [0.5, 5.0, 50.0])
def test_vmf_density_integrates_to_one_sphere(kappa):
    assert _sphere_integral(kappa) == pytest.approx(1.0, rel=1e-3)


@pytest.mark.parametrize(("n_dims", "norm"), [(2, 2 * np.pi), (3, 4 * np.pi)])
@pytest.mark.parametrize("kappa", [0.0, 1e-8, 1e-5])
def test_vmf_kappa_to_zero_is_uniform(n_dims, norm, kappa):
    cos_theta = jnp.linspace(-1.0, 1.0, 7)
    dens = jnp.exp(-vmf_neg_log_prior(cos_theta, kappa, n_dims=n_dims))
    np.testing.assert_allclose(dens, 1 / norm, rtol=1e-4)


@pytest.mark.parametrize("n_dims", [2, 3])
def test_vmf_finite_at_extreme_kappa(n_dims):
    cos_theta = jnp.array([-1.0, 0.0, 1.0])
    out = vmf_neg_log_prior(cos_theta, 3300.0, n_dims=n_dims)
    assert bool(jnp.all(jnp.isfinite(out)))


@pytest.mark.parametrize("n_dims", [2, 3])
def test_vmf_gradient_in_kappa_is_finite_near_zero(n_dims):
    g = jax.grad(lambda k: vmf_neg_log_prior(jnp.array([0.3]), k, n_dims=n_dims)[0])
    assert bool(jnp.isfinite(g(0.0)))
    assert bool(jnp.isfinite(g(1e-6)))


def test_vmf_rejects_other_dims():
    with pytest.raises(ValueError, match="n_dims"):
        vmf_neg_log_prior(jnp.array([0.0]), 1.0, n_dims=4)


def test_learned_kappa_never_exceeds_kappa_max():
    coupling = LearnedTangentCoupling(key=jr.key(0))
    # Saturate the output so the bounds are actually exercised.
    big = eqx.tree_at(
        lambda c: c.mlp.layers[-1].bias,
        coupling,
        jnp.array(1e4),
    )
    low = eqx.tree_at(lambda c: c.mlp.layers[-1].bias, coupling, jnp.array(-1e4))
    gammas = jr.uniform(jr.key(1), (64,), minval=-10.0, maxval=10.0)
    for c in (coupling, big, low):
        kappa = jax.vmap(c.kappa)(gammas)
        assert bool(jnp.all(kappa <= jnp.float32(c.kappa_max)))
        assert bool(jnp.all(kappa >= c.kappa_min))


def test_learned_kappa_init_is_kappa_init():
    coupling = LearnedTangentCoupling(kappa_init=10.0, key=jr.key(0))
    kappa = jax.vmap(coupling.kappa)(jnp.linspace(-1.0, 1.0, 5))
    np.testing.assert_allclose(kappa, 10.0, rtol=1e-3)


def test_learned_kappa_max_is_inverse_variance_floor():
    coupling = LearnedTangentCoupling(sigma_theta_min=0.0175, key=jr.key(0))
    assert coupling.kappa_max == pytest.approx(1 / 0.0175**2)


def test_soft_coupling_kappa_is_constant():
    coupling = SoftTangentCoupling(kappa=7.0)
    assert isinstance(coupling, AbstractCoupling)
    assert float(coupling.kappa(jnp.array(0.3))) == pytest.approx(7.0)
    assert coupling.warmup_frac == 0.25


@pytest.mark.parametrize(
    "make",
    [
        lambda: SoftTangentCoupling(kappa=5.0),
        lambda: LearnedTangentCoupling(key=jr.key(0)),
    ],
)
def test_neg_log_prior_is_smallest_when_aligned(make):
    coupling = make()
    t_hat = jnp.array([1.0, 0.0, 0.0])
    gamma = jnp.array(0.0)
    aligned = coupling.neg_log_prior(t_hat, t_hat, gamma)
    tilted = coupling.neg_log_prior(jnp.array([0.0, 1.0, 0.0]), t_hat, gamma)
    flipped = coupling.neg_log_prior(-t_hat, t_hat, gamma)
    assert aligned < tilted
    assert tilted < flipped


@pytest.mark.parametrize("n_dims", [2, 3])
@pytest.mark.parametrize(
    "make",
    [
        lambda: SoftTangentCoupling(kappa=5.0),
        lambda: LearnedTangentCoupling(key=jr.key(0)),
    ],
)
def test_coupling_gradient_is_finite_at_zero_angle(make, n_dims):
    coupling = make()
    t_hat = jnp.zeros(n_dims).at[0].set(1.0)
    gamma = jnp.array(0.2)

    def loss(v_hat, t_hat, gamma):
        return coupling.neg_log_prior(v_hat, t_hat, gamma)

    for sign in (1.0, -1.0):  # theta = 0 and theta = pi
        v_hat = sign * t_hat
        grads = jax.grad(loss, argnums=(0, 1, 2))(v_hat, t_hat, gamma)
        for g in grads:
            assert bool(jnp.all(jnp.isfinite(g)))
        pgrads = eqx.filter_grad(lambda c, v=v_hat: c.neg_log_prior(v, t_hat, gamma))(
            coupling
        )
        for leaf in jax.tree.leaves(eqx.filter(pgrads, eqx.is_inexact_array)):
            assert bool(jnp.all(jnp.isfinite(leaf)))


def test_coupling_is_vmappable_and_jittable():
    coupling = LearnedTangentCoupling(key=jr.key(0))
    v = jnp.tile(jnp.array([[1.0, 0.0]]), (4, 1))
    t = jnp.tile(jnp.array([[0.0, 1.0]]), (4, 1))
    g = jnp.linspace(0.0, 1.0, 4)
    out = jax.jit(jax.vmap(coupling.neg_log_prior))(v, t, g)
    assert out.shape == (4,)


_COUPLINGS = [
    lambda w: SoftTangentCoupling(kappa=5.0, warmup_frac=w),
    lambda w: LearnedTangentCoupling(warmup_frac=w, key=jr.key(0)),
]


@pytest.mark.parametrize("make", _COUPLINGS)
@pytest.mark.parametrize("warmup_frac", [1.0, -0.1])
def test_warmup_frac_outside_half_open_unit_interval_raises(make, warmup_frac):
    """``warmup_frac`` must be in [0, 1), as the trainer's ramp requires."""
    with pytest.raises(ValueError, match=r"coupling warmup_frac must be in \[0, 1\)"):
        make(warmup_frac)


@pytest.mark.parametrize("make", _COUPLINGS)
@pytest.mark.parametrize("warmup_frac", [0.0, 0.999])
def test_warmup_frac_in_half_open_unit_interval_constructs(make, warmup_frac):
    assert make(warmup_frac).warmup_frac == warmup_frac


class TestConstructorValidation:
    """Bad constructor arguments raise with a clear message."""

    def test_soft_coupling_rejects_negative_kappa(self):
        """A negative concentration is not a vMF prior."""
        with pytest.raises(ValueError, match="non-negative"):
            SoftTangentCoupling(-1.0)

    @pytest.mark.parametrize("warmup_frac", [-0.1, 1.0, 2.0])
    def test_warmup_frac_must_be_in_zero_one(self, warmup_frac):
        """The warm-up fraction must leave the coupling fully on for the last epochs."""
        with pytest.raises(ValueError, match="warmup_frac"):
            SoftTangentCoupling(5.0, warmup_frac=warmup_frac)
        with pytest.raises(ValueError, match="warmup_frac"):
            LearnedTangentCoupling(key=jr.key(0), warmup_frac=warmup_frac)

    def test_learned_coupling_rejects_bad_sigma_theta_min(self):
        """The angle floor must be positive."""
        with pytest.raises(ValueError, match="sigma_theta_min"):
            LearnedTangentCoupling(key=jr.key(0), sigma_theta_min=0.0)

    @pytest.mark.parametrize("kappa_init", [0.0, 1e6])
    def test_learned_coupling_rejects_kappa_init_outside_bounds(self, kappa_init):
        """The starting strength must lie strictly inside the allowed range."""
        with pytest.raises(ValueError, match="kappa_init"):
            LearnedTangentCoupling(key=jr.key(0), kappa_init=kappa_init)
