"""``direction="both"`` sends the two halves of the walk to opposite sides."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import spearmanr

import phasecurvefit as pcf

_SPATIAL = pcf.WalkConfig(metric=pcf.metrics.SpatialDistanceMetric())
_ALIGNED = pcf.WalkConfig(metric=pcf.metrics.AlignedMomentumDistanceMetric())


def _order(x, v, start_idx, direction="both", config=_SPATIAL, **kw):
    q = {"x": jnp.asarray(x)}
    p = {"x": jnp.asarray(v)}
    orderer = pcf.orderers.LocalFlowOrderer(
        start_idx=start_idx, direction=direction, config=config, **kw
    )
    return np.asarray(pcf.order(q, p, orderer).indices)


def _visited(indices):
    return sorted(int(i) for i in indices if i >= 0)


def test_noisy_neighbour_on_the_far_side_keeps_every_tracer():
    """The nearest neighbour is behind the start, yet nothing is dropped."""
    x = np.arange(8.0)
    x[2] = 2.6
    indices = _order(x, np.ones(8), 3)
    assert list(indices) == list(range(8))


def test_exact_tie_on_a_regular_grid_keeps_every_tracer():
    """Neighbours 2 and 4 are equally near; both sides are still walked."""
    indices = _order(np.arange(8.0), np.ones(8), 3)
    assert list(indices) == list(range(8))


def test_halves_do_not_overlap_and_run_outward():
    """Each tracer appears once, behind the start first and ahead of it last."""
    indices = _order(np.arange(11.0), np.ones(11), 5)
    assert list(indices) == list(range(11))


def test_reversed_start_velocity_reverses_the_sides():
    """Flipping the start velocity swaps which side is forward."""
    x = np.arange(8.0)
    x[2] = 2.6
    flipped = _order(x, -np.ones(8), 3)
    assert list(flipped) == list(range(7, -1, -1))


def test_start_at_either_end_walks_the_whole_line():
    """With nothing on one side that half has no first step, and stops."""
    assert list(_order(np.arange(6.0), np.ones(6), 0)) == list(range(6))
    assert list(_order(np.arange(6.0), np.ones(6), 5)) == list(range(6))


@pytest.mark.parametrize("heading", [0.0, np.nan])
def test_start_without_a_heading_has_no_backward_half(heading):
    """A zero or NaN start velocity puts every tracer ahead of the start.

    The backward half then has no first step, so the start comes first in the
    ordering.
    """
    v = np.ones(8)
    v[3] = heading
    indices = _order(np.arange(8.0), v, 3, nan_policy="omit")
    kept = indices[indices >= 0]
    assert indices[0] == 3
    assert len(set(kept.tolist())) == len(kept)


def test_tracer_on_the_start_plane_is_visited_once():
    """A tracer beside the start (zero heading) goes to the forward half only."""
    q = {
        "x": jnp.array([0.0, 1.0, 1.0, 1.5, 2.5]),
        "y": jnp.array([0.0, 0.0, 0.5, 0.6, 0.7]),
    }
    p = {"x": jnp.ones(5), "y": jnp.zeros(5)}
    orderer = pcf.orderers.LocalFlowOrderer(
        start_idx=1, direction="both", config=_SPATIAL
    )
    indices = np.asarray(pcf.order(q, p, orderer).indices)
    assert list(indices) == [0, 1, 2, 3, 4]


def test_single_directions_are_unchanged():
    """The first-step rule and the filter belong to ``direction="both"`` alone."""
    x = np.arange(8.0)
    x[2] = 2.6
    forward = _order(x, np.ones(8), 3, direction="forward")
    backward = _order(x, np.ones(8), 3, direction="backward")
    assert list(forward) == [3, 2, 4, 5, 6, 7, 1, 0]
    assert list(backward) == [3, 2, 4, 5, 6, 7, 1, 0]


def test_velocity_aware_metric_takes_the_same_first_step_rule():
    """The aligned metric covers the noisy line as well."""
    x = np.arange(8.0)
    x[2] = 2.6
    indices = _order(x, np.ones(8), 3, config=_ALIGNED, metric_scale=1.0)
    assert list(indices) == list(range(8))


def test_velocity_aware_metric_stops_at_a_tracer_nearer_the_start():
    """A velocity-aware half stops there, where a velocity-blind one skips it.

    With ``metric_scale=0`` the aligned metric ranks neighbours like the spatial
    one, so the two differ only in what they do after the first step. After x =
    2.6 the nearest tracer is x = 4, which is nearer the start than 2.6 is.
    """
    x = np.arange(8.0)
    x[2] = 2.6
    aligned = _order(x, np.ones(8), 3, config=_ALIGNED, metric_scale=0.0)
    spatial = _order(x, np.ones(8), 3)
    assert list(aligned) == [2, 3, 4, 5, 6, 7, -1, -1]
    assert list(spatial) == list(range(8))


def test_both_under_jit():
    """The walk traces: the side test and the filter hold under ``jit``."""
    x = np.arange(8.0)
    x[2] = 2.6

    @jax.jit
    def run(q, p):
        orderer = pcf.orderers.LocalFlowOrderer(
            start_idx=3, direction="both", config=_SPATIAL
        )
        return pcf.order(q, p, orderer).indices

    indices = np.asarray(run({"x": jnp.asarray(x)}, {"x": jnp.ones(8)}))
    assert list(indices) == list(range(8))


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
    assert list(indices) == list(range(8))


def test_each_half_stays_on_its_own_side_under_max_dist():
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
    assert list(indices) == list(range(11))


def test_terminate_indices_stop_each_half():
    """A terminate index ends the half that reaches it."""
    indices = _order(np.arange(11.0), np.ones(11), 5, terminate_indices=(7, 2))
    assert list(indices) == [2, 3, 4, 5, 6, 7, -1, -1, -1, -1, -1]


@pytest.mark.parametrize("seed", range(6))
def test_scattered_cloud_is_visited_at_most_once(seed):
    """In 2-D a tracer is never handed to both halves."""
    rng = np.random.default_rng(seed)
    m = 25
    q = {"x": jnp.asarray(rng.uniform(0, 1, m)), "y": jnp.asarray(rng.uniform(0, 1, m))}
    p = {"x": jnp.ones(m), "y": jnp.zeros(m)}
    orderer = pcf.orderers.LocalFlowOrderer(
        start_idx=int(rng.integers(m)), direction="both", config=_SPATIAL
    )
    indices = np.asarray(pcf.order(q, p, orderer).indices)
    kept = indices[indices >= 0]
    assert len(set(kept.tolist())) == len(kept)


def test_oblique_start_velocity_with_mixed_signs():
    """The side uses the start velocity itself, not only its signs.

    The tracer at (0.05, 0.4) has a heading of +0.01 along (1, -0.1), so it is
    ahead of the start; using only the signs of the velocity would put it behind.
    """
    q = {
        "x": jnp.asarray([0.0, 0.05, -1.0, -2.0]),
        "y": jnp.asarray([0.0, 0.4, 0.0, 0.0]),
    }
    p = {"x": jnp.ones(4), "y": -0.1 * jnp.ones(4)}
    orderer = pcf.orderers.LocalFlowOrderer(
        start_idx=0, direction="both", config=_SPATIAL
    )
    indices = np.asarray(pcf.order(q, p, orderer).indices)
    assert list(indices) == [3, 2, 0, 1]


def test_a_half_may_cross_the_start_plane_after_its_first_step():
    """Only the first step is held to the half's own side.

    The forward arm runs ahead, turns, and comes back to x < 0, behind the
    plane through the start. The forward half follows it all the way; a plane
    kept for every step would stop it at x = 0.
    """
    q = {
        "x": jnp.asarray([0.0, 1.0, 2.0, 2.0, 1.0, 0.1, -0.9, -0.5]),
        "y": jnp.asarray([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, -0.5]),
    }
    p = {"x": jnp.ones(8), "y": jnp.zeros(8)}
    orderer = pcf.orderers.LocalFlowOrderer(
        start_idx=0, direction="both", config=_SPATIAL
    )
    indices = np.asarray(pcf.order(q, p, orderer).indices)
    assert list(indices) == [7, 0, 1, 2, 3, 4, 5, 6]


def _epitrochoid(n, seed, sigma=0.01):
    """Make a noisy epitrochoid (R=3, r=1, d=2) over t in [0, pi], shuffled."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, np.pi, n)
    xy = np.stack(
        [4 * np.cos(t) - 2 * np.cos(4 * t), 4 * np.sin(t) - 2 * np.sin(4 * t)]
    )
    v = np.stack(
        [-4 * np.sin(t) + 8 * np.sin(4 * t), 4 * np.cos(t) - 8 * np.cos(4 * t)]
    )
    v /= np.hypot(*v)
    perm = rng.permutation(n)
    xy = xy[:, perm] + sigma * rng.standard_normal((2, n))
    v = v[:, perm] + sigma * rng.standard_normal((2, n))
    q = {"x": jnp.asarray(xy[0]), "y": jnp.asarray(xy[1])}
    p = {"x": jnp.asarray(v[0]), "y": jnp.asarray(v[1])}
    return t[perm], q, p, int(np.where(perm == n // 2)[0][0])


@pytest.mark.parametrize("config", [_SPATIAL, _ALIGNED], ids=["spatial", "aligned"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_curve_that_loops_is_ordered_monotonically(config, seed):
    """On a looping curve the order follows the curve, not a plane through the start.

    A plane through the start, perpendicular to the start velocity, hands part of
    the far arm to the wrong half and the order comes out close to random. Main
    stops the spatial walk at 51% of this curve, the first-step rule reaches
    more than 70%.
    """
    t, q, p, start = _epitrochoid(150, seed)
    orderer = pcf.orderers.LocalFlowOrderer(
        start_idx=start, direction="both", config=config, metric_scale=1.0
    )
    indices = np.asarray(pcf.order(q, p, orderer).indices)
    kept = indices[indices >= 0]
    assert len(set(kept.tolist())) == len(kept)
    assert len(kept) > 0.6 * len(t)
    rho = spearmanr(np.arange(len(kept)), t[kept]).statistic
    assert rho > 0.95
