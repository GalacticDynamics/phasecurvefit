"""``direction="both"`` with a metric that ignores velocity splits by side."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phasecurvefit as pcf

_SPATIAL = pcf.WalkConfig(metric=pcf.metrics.SpatialDistanceMetric())


def _order(x, v, start_idx, direction="both", **kw):
    q = {"x": jnp.asarray(x)}
    p = {"x": jnp.asarray(v)}
    orderer = pcf.orderers.LocalFlowOrderer(
        start_idx=start_idx, direction=direction, config=_SPATIAL, **kw
    )
    return np.asarray(pcf.order(q, p, orderer).indices)


def _visited(indices):
    return sorted(int(i) for i in indices if i >= 0)


def test_noisy_neighbour_on_the_far_side_keeps_every_tracer():
    """The nearest neighbour is behind the start, yet nothing is dropped."""
    x = np.arange(8.0)
    x[2] = 2.6
    indices = _order(x, np.ones(8), 3)
    assert _visited(indices) == list(range(8))


def test_exact_tie_on_a_regular_grid_keeps_every_tracer():
    """Neighbours 2 and 4 are equally near; both sides are still walked."""
    indices = _order(np.arange(8.0), np.ones(8), 3)
    assert _visited(indices) == list(range(8))


def test_halves_do_not_overlap_and_run_outward():
    """Each tracer appears once, behind the start first and ahead of it last."""
    x = np.arange(11.0)
    indices = _order(x, np.ones(11), 5)
    assert _visited(indices) == list(range(11))
    assert list(indices[indices >= 0]) == list(range(11))


def test_reversed_start_velocity_reverses_the_sides():
    """Flipping the start velocity swaps which side is forward."""
    x = np.arange(8.0)
    x[2] = 2.6
    flipped = _order(x, -np.ones(8), 3)
    assert _visited(flipped) == list(range(8))
    assert list(flipped[flipped >= 0]) == list(range(7, -1, -1))


def test_zero_start_velocity_puts_every_tracer_on_the_forward_side():
    """With no heading there is no backward half, so "both" equals "forward"."""
    x = np.arange(8.0)
    v = np.ones(8)
    v[3] = 0.0
    both = _order(x, v, 3)
    forward = _order(x, v, 3, direction="forward")
    assert list(both) == list(forward)


def test_nan_start_velocity_does_not_drop_tracers():
    """A NaN start velocity has no side; the walk still covers everything."""
    x = np.arange(8.0)
    v = np.ones(8)
    v[3] = np.nan
    both = _order(x, v, 3, nan_policy="omit")
    forward = _order(x, v, 3, direction="forward", nan_policy="omit")
    assert _visited(both) == list(range(8))
    assert list(both) == list(forward)


def test_tracer_on_the_start_plane_is_visited_once():
    """A tracer beside the start (zero heading) goes to the forward half only."""
    q = {"x": jnp.array([0.0, 1.0, 1.0, 2.0]), "y": jnp.array([0.0, 0.0, 1.0, 0.0])}
    p = {"x": jnp.ones(4), "y": jnp.zeros(4)}
    orderer = pcf.orderers.LocalFlowOrderer(
        start_idx=1, direction="both", config=_SPATIAL
    )
    indices = np.asarray(pcf.order(q, p, orderer).indices)
    assert _visited(indices) == [0, 1, 2, 3]
    assert np.sum(indices == 2) == 1


def test_single_directions_are_unchanged():
    """The single directions ignore the split."""
    x = np.arange(8.0)
    x[2] = 2.6
    assert list(_order(x, np.ones(8), 3, direction="forward")) == [
        3,
        2,
        4,
        5,
        6,
        7,
        1,
        0,
    ]
    assert list(_order(x, np.ones(8), 3, direction="backward")) == [
        3,
        2,
        4,
        5,
        6,
        7,
        1,
        0,
    ]


def test_velocity_aware_metric_keeps_the_turn_back_rule():
    """A velocity-aware metric is not split by side.

    The same distance function with ``uses_velocity`` switched off visits the
    tied tracers 5 and 6 in another order, so this fails if the side split is
    applied to velocity-aware metrics too.
    """

    class Blind(pcf.metrics.AbstractDistanceMetric):
        uses_velocity = False

        def __call__(self, *args, **kwargs):
            return pcf.metrics.AlignedMomentumDistanceMetric()(*args, **kwargs)

    x = np.array([1.0, 2.0, 2.0, 2.0, 6.4, 9.0, 9.0, 10.0])
    q = {"x": jnp.asarray(x)}
    p = {"x": -jnp.ones(8)}

    def run(metric):
        orderer = pcf.orderers.LocalFlowOrderer(
            start_idx=5,
            direction="both",
            metric_scale=1.0,
            config=pcf.WalkConfig(metric=metric),
        )
        return list(np.asarray(pcf.order(q, p, orderer).indices))

    assert run(pcf.metrics.AlignedMomentumDistanceMetric()) == [7, 6, 5, 4, 1, 0, 2, 3]
    assert run(Blind()) == [7, 5, 6, 4, 1, 0, 2, 3]


def test_both_under_jit():
    """The split is a mask, so it traces."""
    x = np.arange(8.0)
    x[2] = 2.6
    orderer = pcf.orderers.LocalFlowOrderer(
        start_idx=3, direction="both", config=_SPATIAL
    )

    @jax.jit
    def run(q, p):
        return pcf.order(q, p, orderer).indices

    indices = np.asarray(run({"x": jnp.asarray(x)}, {"x": jnp.ones(8)}))
    assert _visited(indices) == list(range(8))


def test_two_dimensional_stream():
    """A stream along x with scatter in y is covered from a mid-stream start."""
    rng = np.random.default_rng(0)
    n = 40
    q = {
        "x": jnp.asarray(np.linspace(0.0, 10.0, n)),
        "y": jnp.asarray(0.05 * rng.standard_normal(n)),
    }
    p = {"x": jnp.ones(n), "y": jnp.zeros(n)}
    orderer = pcf.orderers.LocalFlowOrderer(
        start_idx=20, direction="both", config=_SPATIAL
    )
    indices = np.asarray(pcf.order(q, p, orderer).indices)
    assert _visited(indices) == list(range(n))
    assert list(indices) == list(range(n))


def test_quantity_inputs():
    """The side test runs on Quantities too."""
    u = pytest.importorskip("unxt")
    x = np.arange(8.0)
    x[2] = 2.6
    q = {"x": u.Q(jnp.asarray(x), "kpc")}
    p = {"x": u.Q(jnp.ones(8), "km/s")}
    orderer = pcf.orderers.LocalFlowOrderer(
        start_idx=3, direction="both", config=_SPATIAL, metric_scale=u.Q(1.0, "kpc")
    )
    meta = pcf.StateMetadata(usys=u.unitsystems.galactic)
    indices = np.asarray(pcf.order(q, p, orderer, metadata=meta).indices)
    assert _visited(indices) == list(range(8))


def test_forward_half_stays_on_its_own_side_under_max_dist():
    """With a distance limit each half still covers only its own side."""
    x = [0.0, 0.7, 1.4, 2.5, 3.0, 3.9, 4.8, 5.7]
    indices = _order(x, np.ones(8), 4, max_dist=1.0)
    assert list(indices) == [3, 4, 5, 6, 7, -1, -1, -1]


def test_start_velocity_along_the_second_coordinate():
    """The side is the sign along the whole start velocity, not along ``x``."""
    q = {"x": jnp.zeros(11), "y": jnp.arange(11.0)}
    p = {"x": jnp.zeros(11), "y": jnp.ones(11)}
    orderer = pcf.orderers.LocalFlowOrderer(
        start_idx=5, direction="both", config=_SPATIAL
    )
    indices = np.asarray(pcf.order(q, p, orderer).indices)
    assert _visited(indices) == list(range(11))
    assert list(indices) == list(range(11))


def test_terminate_indices_stop_each_half():
    """A terminate index ends the half that reaches it."""
    indices = _order(np.arange(11.0), np.ones(11), 5, terminate_indices=(7, 2))
    assert list(indices) == [2, 3, 4, 5, 6, 7, -1, -1, -1, -1, -1]


@pytest.mark.parametrize("seed", range(6))
def test_scattered_cloud_is_visited_once_in_each_half(seed):
    """In 2-D the backward half walks a cloud, where a turn-back rule would fire."""
    rng = np.random.default_rng(seed)
    m = 25
    q = {"x": jnp.asarray(rng.uniform(0, 1, m)), "y": jnp.asarray(rng.uniform(0, 1, m))}
    p = {"x": jnp.ones(m), "y": jnp.zeros(m)}
    orderer = pcf.orderers.LocalFlowOrderer(
        start_idx=int(rng.integers(m)), direction="both", config=_SPATIAL
    )
    indices = np.asarray(pcf.order(q, p, orderer).indices)
    assert _visited(indices) == list(range(m))
    assert -1 not in indices


def test_oblique_start_velocity_with_mixed_signs():
    """The side uses the start velocity itself, not only its signs.

    The tracer at (1, 5) has a heading of +0.5 along (1, -0.1), so it belongs to
    the forward half; using only the signs of the velocity would put it behind.
    """
    q = {
        "x": jnp.asarray([0.0, 1.0, 2.0, 3.0, 1.0]),
        "y": jnp.asarray([0.0, 0, 0, 0, 5.0]),
    }
    p = {"x": jnp.ones(5), "y": -0.1 * jnp.ones(5)}
    orderer = pcf.orderers.LocalFlowOrderer(
        start_idx=0, direction="both", config=_SPATIAL
    )
    indices = np.asarray(pcf.order(q, p, orderer).indices)
    assert list(indices) == [0, 1, 2, 3, 4]
