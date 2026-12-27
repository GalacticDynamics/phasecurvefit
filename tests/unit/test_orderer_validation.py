"""Construction-time validation and dtype handling shared by the orderers."""

import jax
import jax.numpy as jnp
import pytest

import phasecurvefit as pcf

_FULL = pcf.metrics.FullPhaseSpaceDistanceMetric()


def test_localflow_direction_rejected_at_construction():
    """A misspelt ``direction`` raises a ``ValueError`` naming the allowed values."""
    with pytest.raises(ValueError, match="'forward', 'backward' or 'both'"):
        pcf.orderers.LocalFlowOrderer(direction="sideways")  # type: ignore[arg-type]


@pytest.mark.parametrize("direction", ["forward", "backward", "both"])
def test_localflow_direction_accepted(direction):
    """Each documented direction still builds."""
    assert pcf.orderers.LocalFlowOrderer(direction=direction).direction == direction


@pytest.mark.parametrize(
    "make",
    [
        lambda s: pcf.orderers.SOMOrderer(metric=_FULL, metric_scale=s),
        lambda s: pcf.orderers.LocalFlowOrderer(metric_scale=s),
    ],
    ids=["som", "localflow"],
)
def test_negative_metric_scale_rejected(make):
    """A negative scale flips the velocity term's sign, so it is refused."""
    with pytest.raises(ValueError, match="metric_scale must be non-negative"):
        make(-1.0)
    with pytest.raises(ValueError, match="metric_scale must be non-negative"):
        make(jnp.asarray(-1.0))


@pytest.mark.parametrize(
    "make",
    [
        lambda s: pcf.orderers.SOMOrderer(metric=_FULL, metric_scale=s),
        lambda s: pcf.orderers.LocalFlowOrderer(metric_scale=s),
    ],
    ids=["som", "localflow"],
)
def test_zero_and_positive_metric_scale_accepted(make):
    """Zero is the documented position-only limit, positive is the usual case."""
    assert make(0.0).metric_scale == 0.0
    assert make(2.5).metric_scale == 2.5


def test_metric_scale_quantity_checked_by_value():
    """A ``Quantity`` scale works, and a negative one is still refused."""
    u = pytest.importorskip("unxt")
    pcf.orderers.SOMOrderer(metric=_FULL, metric_scale=u.Q(1.0, "Myr"))
    with pytest.raises(ValueError, match="metric_scale must be non-negative"):
        pcf.orderers.SOMOrderer(metric=_FULL, metric_scale=u.Q(-1.0, "kpc"))


def test_metric_scale_traced_under_jit_not_concretised():
    """Building the orderer with a jit-traced scale neither raises nor concretises."""

    @jax.jit
    def build(scale):
        return pcf.orderers.LocalFlowOrderer(metric_scale=scale).metric_scale * 2.0

    assert float(build(1.5)) == 3.0


def test_som_integer_tracers():
    """Integer positions and velocities are cast to float for the SOM fit."""
    n = 30
    q = {"x": jnp.arange(n), "y": jnp.arange(n) % 3}
    p = {"x": jnp.ones(n, int), "y": jnp.ones(n, int)}
    som = pcf.order(q, p, pcf.orderers.SOMOrderer(n_prototypes=5))
    assert jnp.issubdtype(som.chord.dtype, jnp.floating)
    assert jnp.array_equal(jnp.sort(som.indices), jnp.arange(n))
    default = pcf.order(q, p)
    assert jnp.array_equal(jnp.sort(default.indices), jnp.arange(n))
    # The result keeps the caller's arrays as given.
    assert jnp.issubdtype(jnp.asarray(som.positions["x"]).dtype, jnp.integer)


@pytest.mark.parametrize("scale", [1.0, jnp.asarray(1.0)], ids=["float", "array"])
def test_metric_scale_constant_built_inside_jit(scale):
    """A constant scale inside ``jit`` is checked on its value, not staged.

    The docs build orderers in a jitted function with a Python-float scale.
    """

    @jax.jit
    def run(x):
        pcf.orderers.LocalFlowOrderer(metric_scale=scale)
        return x

    assert float(run(1.0)) == 1.0

    @jax.jit
    def bad(x):
        pcf.orderers.LocalFlowOrderer(metric_scale=-1.0)
        return x

    with pytest.raises(ValueError, match="metric_scale must be non-negative"):
        bad(1.0)


@pytest.mark.parametrize(
    "make",
    [
        lambda s: pcf.orderers.SOMOrderer(metric=_FULL, metric_scale=s),
        lambda s: pcf.orderers.LocalFlowOrderer(metric_scale=s),
    ],
    ids=["som", "localflow"],
)
def test_nan_and_non_scalar_metric_scale_rejected(make):
    """NaN would make every distance NaN; an array is not a single scale."""
    with pytest.raises(ValueError, match="metric_scale must be non-negative"):
        make(float("nan"))
    with pytest.raises(ValueError, match="metric_scale must be a scalar"):
        make(jnp.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="metric_scale must be a scalar"):
        make(jnp.array([-1.0, 2.0]))


def test_som_fit_integer_data():
    """The public ``som.fit`` takes integer data too, not only the orderer."""
    n = 30
    q = {"x": jnp.arange(n), "y": jnp.arange(n) % 3}
    p = {"x": jnp.ones(n, int), "y": jnp.ones(n, int)}
    pq, pp = pcf.som.init_prototypes(q, p, n_prototypes=5)
    result = pcf.som.fit(
        pq, pp, q, p, metric=pcf.metrics.SpatialDistanceMetric(), n_epochs=3
    )
    assert jnp.issubdtype(result.prototype_positions["x"].dtype, jnp.floating)
    assert bool(jnp.all(jnp.isfinite(result.prototype_positions["x"])))


def test_negative_n_max_rejected_at_construction():
    """A negative walk length is an error, not a silent start-only walk."""
    with pytest.raises(ValueError, match="n_max must be non-negative"):
        pcf.orderers.LocalFlowOrderer(n_max=-3)


@pytest.mark.parametrize("n_max", [None, 0, 5])
def test_n_max_accepted(n_max):
    """``None`` and any non-negative walk length build."""
    assert pcf.orderers.LocalFlowOrderer(n_max=n_max).n_max == n_max
