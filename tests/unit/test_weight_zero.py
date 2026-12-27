"""Weight 0 means absent, and positive weights leave nearest-neighbour orderers alone.

Weights are multiplicities. A tracer of weight 0 is not there, so every orderer
leaves it unvisited (``-1`` in ``indices``). A positive weight does not change
which tracer is nearest, so the walk and the MST order the same with any
positive weights as with none.
"""

import dataclasses
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phasecurvefit as pcf
from phasecurvefit._src.checks import fill_absent
from phasecurvefit._src.nn.autoencoder import (
    EncoderDecoderTrainingConfig,
    compute_decoder_loss,
    train_ordering_and_track_net,
)
from phasecurvefit._src.nn.track_net import TrackTrainingConfig, train_track_net

pytest.importorskip("scipy")

N = 20
ABSENT = (3, 11)  # interior tracers given weight 0


def _line(far: bool = False):  # noqa: FBT001, FBT002
    """Tracers along a gently curved line, moving in +x.

    With ``far`` the absent tracer 11 is moved far off the line, where it would
    split the MST's graph or pull the SOM's axis if it were there.
    """
    x = jnp.linspace(0.0, 19.0, N)
    y = 0.05 * x**2 / 19.0
    if far:
        x = x.at[11].set(500.0)
        y = y.at[11].set(-300.0)
    q = {"x": x, "y": y}
    p = {"x": jnp.ones(N), "y": jnp.full(N, 0.1)}
    return q, p


def _zero_weights() -> jax.Array:
    return jnp.ones(N).at[jnp.array(ABSENT)].set(0.0)


def _visited(indices) -> np.ndarray:
    idx = np.asarray(indices)
    out = np.zeros(idx.shape[0], bool)
    out[idx[idx >= 0]] = True
    return out


def _present_order(indices) -> list[int]:
    idx = np.asarray(indices)
    return idx[idx >= 0].tolist()


WALK = pcf.orderers.LocalFlowOrderer()
KDTREE_WALK = pcf.orderers.LocalFlowOrderer(
    config=pcf.WalkConfig(strategy=pcf.strats.KDTree(k=6))
)
MST = pcf.orderers.MSTOrderer(k=4)


# ---------------------------------------------------------------------------
# LocalFlowOrderer


class TestWalkZeroWeight:
    """The walk never steps onto a tracer of weight 0."""

    @pytest.mark.parametrize("walk", [WALK, KDTREE_WALK], ids=["brute", "kdtree"])
    def test_zero_weight_unvisited(self, walk):
        """The absent tracers are not visited."""
        q, p = _line()
        result = pcf.order(q, p, walk, weights=_zero_weights())
        assert not _visited(result.indices)[list(ABSENT)].any()

    @pytest.mark.parametrize("walk", [WALK, KDTREE_WALK], ids=["brute", "kdtree"])
    def test_zero_weight_others_visited(self, walk):
        """The walk steps over the absent tracers and visits the rest in order."""
        q, p = _line()
        result = pcf.order(q, p, walk, weights=_zero_weights())
        expected = [i for i in range(N) if i not in ABSENT]
        assert _present_order(result.indices) == expected

    @pytest.mark.parametrize("walk", [WALK, KDTREE_WALK], ids=["brute", "kdtree"])
    def test_positive_weights_invariant(self, walk):
        """Any positive weights give exactly the walk with no weights."""
        q, p = _line()
        w = jnp.asarray(np.random.default_rng(0).uniform(0.01, 3.0, N))
        plain = pcf.order(q, p, walk).indices
        weighted = pcf.order(q, p, walk, weights=w).indices
        np.testing.assert_array_equal(plain, weighted)

    def test_zero_weight_start_raises(self):
        """An explicit start on an absent tracer is refused."""
        q, p = _line()
        walk = pcf.orderers.LocalFlowOrderer(start_idx=ABSENT[0])
        with pytest.raises(ValueError, match="cannot start"):
            pcf.order(q, p, walk, weights=_zero_weights())

    def test_zero_weight_start_raises_under_jit(self):
        """Under jit the start check runs on the device and still fails."""
        q, p = _line()
        walk = pcf.orderers.LocalFlowOrderer(start_idx=ABSENT[0])
        run = jax.jit(lambda w: pcf.order(q, p, walk, weights=w).indices)
        with pytest.raises(Exception, match="cannot start"):
            jax.block_until_ready(run(_zero_weights()))

    def test_default_start_skips_absent(self):
        """With no start_idx the walk starts on the first present tracer."""
        q, p = _line()
        w = jnp.ones(N).at[0].set(0.0)
        result = pcf.order(q, p, WALK, weights=w)
        assert int(result.indices[0]) == 1

    def test_jit(self):
        """Under jit the walk leaves the same tracers out."""
        q, p = _line()
        eager = pcf.order(q, p, WALK, weights=_zero_weights()).indices
        jitted = jax.jit(lambda w: pcf.order(q, p, WALK, weights=w).indices)(
            _zero_weights()
        )
        np.testing.assert_array_equal(eager, jitted)

    def test_vmap(self):
        """Under vmap over weights, each row leaves out its own absent tracers."""
        q, p = _line()
        ws = jnp.stack([_zero_weights(), jnp.ones(N).at[7].set(0.0)])
        out = jax.vmap(lambda w: pcf.order(q, p, WALK, weights=w).indices)(ws)
        assert not _visited(out[1])[7]

    def test_vmap_first_row(self):
        """The first row of the vmap matches the eager walk."""
        q, p = _line()
        ws = jnp.stack([_zero_weights(), jnp.ones(N).at[7].set(0.0)])
        out = jax.vmap(lambda w: pcf.order(q, p, WALK, weights=w).indices)(ws)
        eager = pcf.order(q, p, WALK, weights=_zero_weights()).indices
        np.testing.assert_array_equal(out[0], eager)

    @pytest.mark.parametrize("given_to", ["init", "run"])
    def test_weights_given_to_one_call(self, given_to):
        """Weights given to `init` or to `run` alone keep the walk off them."""
        q, p = _line()
        w = _zero_weights()
        state = WALK.init(None, q, p, weights=w if given_to == "init" else None)
        state, _ = WALK.run(state, q, p, N, weights=w if given_to == "run" else None)
        expected = [i for i in range(N) if i not in ABSENT]
        assert _present_order(WALK.project(state, q, p).indices) == expected

    def test_step_by_step(self):
        """Stepping one tracer at a time also skips the absent ones."""
        q, p = _line()
        w = _zero_weights()
        state = WALK.init(None, q, p, weights=w)
        for _ in range(N):
            state, _ = WALK.step(state, q, p, weights=w)
        result = WALK.project(state, q, p, weights=w)
        assert not _visited(result.indices)[list(ABSENT)].any()

    @pytest.mark.parametrize("direction", ["forward", "backward", "both"])
    @pytest.mark.parametrize("call", ["run", "step"])
    @pytest.mark.parametrize("gone", [0, 2, 5])
    def test_absent_after_its_visit_raises(self, direction, call, gone):
        """Weight 0 on the start, an earlier or the current tracer raises."""
        q, p = _line()
        walk = pcf.orderers.LocalFlowOrderer(
            direction=direction, start_idx=N - 1 if direction == "backward" else 0
        )
        if direction == "backward":
            gone = N - 1 - gone
        state, _ = walk.run(walk.init(None, q, p), q, p, 5)
        w = jnp.ones(N).at[gone].set(0.0)
        q = {"x": q["x"].at[gone].set(jnp.nan), "y": q["y"]}

        def go(w):
            args = (3,) if call == "run" else ()
            return getattr(walk, call)(state, q, p, *args, weights=w)[0].halves

        with pytest.raises(ValueError, match="already visited"):
            go(w)
        with pytest.raises(Exception, match="already visited"):
            jax.block_until_ready(jax.jit(go)(w))

    def test_absent_before_its_visit(self):
        """Weights given only to a later `run` leave out what is still ahead."""
        q, p = _line()
        state, _ = WALK.run(WALK.init(None, q, p), q, p, 5)
        w = jnp.ones(N).at[jnp.array([9, 11])].set(0.0)
        state, _ = WALK.run(state, q, p, N, weights=w)
        got = _present_order(WALK.project(state, q, p, weights=w).indices)
        assert got == [i for i in range(N) if i not in (9, 11)]

    def test_params_projection_leaves_absent_out(self):
        """Projecting on the walk's path leaves zero-weight tracers unvisited."""
        q, p = _line()
        w = _zero_weights()
        state = WALK.init(None, q, p)
        state, _ = WALK.run(state, q, p, N)
        result = WALK.project(WALK.params(state), q, p, weights=w)
        assert not _visited(result.indices)[list(ABSENT)].any()

    def test_absent_nan_velocity_not_read(self):
        """A NaN velocity on an absent tracer does not raise."""
        q, p = _line()
        p = {"x": p["x"].at[ABSENT[0]].set(jnp.nan), "y": p["y"]}
        result = pcf.order(q, p, WALK, weights=_zero_weights())
        assert int(result.n_visited) == N - len(ABSENT)

    def test_quantity(self):
        """Quantity inputs leave the absent tracers out too."""
        u = pytest.importorskip("unxt")
        q, p = _line()
        qq = {k: u.Q(v, "kpc") for k, v in q.items()}
        pp = {k: u.Q(v, "km/s") for k, v in p.items()}
        meta = pcf.StateMetadata(usys=u.unitsystems.galactic)
        walk = pcf.orderers.LocalFlowOrderer(metric_scale=u.Q(1.0, "kpc"))
        result = pcf.order(qq, pp, walk, weights=_zero_weights(), metadata=meta)
        assert not _visited(result.indices)[list(ABSENT)].any()


# ---------------------------------------------------------------------------
# MSTOrderer


class TestMSTZeroWeight:
    """The MST leaves a tracer of weight 0 out of the tree."""

    def test_zero_weight_unvisited(self):
        """The absent tracers are not visited."""
        q, p = _line()
        result = pcf.order(q, p, MST, weights=_zero_weights())
        assert not _visited(result.indices)[list(ABSENT)].any()

    def test_zero_weight_others_visited(self):
        """Every present tracer is visited."""
        q, p = _line()
        result = pcf.order(q, p, MST, weights=_zero_weights())
        assert int(result.n_visited) == N - len(ABSENT)

    def test_far_absent_does_not_split_the_graph(self):
        """A far-off tracer of weight 0 is not a component of the graph.

        With it present the default ``on_disconnected="raise"`` refuses.
        """
        q, p = _line(far=True)
        result = pcf.order(q, p, MST, weights=_zero_weights())
        assert int(result.n_visited) == N - len(ABSENT)

    def test_far_absent_under_jit(self):
        """The traced path masks the far absent tracer out as well."""
        q, p = _line(far=True)
        eager = pcf.order(q, p, MST, weights=_zero_weights()).indices
        jitted = jax.jit(lambda w: pcf.order(q, p, MST, weights=w).indices)(
            _zero_weights()
        )
        np.testing.assert_array_equal(eager, jitted)

    @pytest.mark.parametrize("stationary", [False, True])
    def test_far_rows_are_distinct(self, stationary):
        """No two rows of a neighbour search are equal: that makes it quadratic."""
        seen = []

        class Recorder(pcf.neighbors.BucketKDTree):
            def knn(self, points, /, k, *, queries=None):
                jax.debug.callback(
                    lambda x: seen.append(np.asarray(x)), points, ordered=True
                )
                return super().knn(points, k, queries=queries)

        q, p, _ = _jnp(_arc_with("random"))
        n = len(q["x"])
        w = jnp.ones(n).at[::3].set(0.0)
        if stationary:  # tracers without a direction are moved away too
            p = jax.tree.map(lambda v: v.at[1::3].set(0.0), p)
        orderer = pcf.orderers.MSTOrderer(
            k=5, neighbors=Recorder(), sever_cos_threshold=0.0 if stationary else None
        )
        jax.jit(lambda w: orderer.init(jax.random.key(0), q, p, weights=w).visited)(w)
        jax.effects_barrier()
        assert len(seen) == (3 if stationary else 1)
        assert [len(np.unique(x, axis=0)) for x in seen] == [n] * len(seen)

    def test_positive_weights_invariant(self):
        """Any positive weights give exactly the ordering with no weights."""
        q, p = _line()
        w = jnp.asarray(np.random.default_rng(1).uniform(0.01, 3.0, N))
        plain = pcf.order(q, p, MST).indices
        weighted = pcf.order(q, p, MST, weights=w).indices
        np.testing.assert_array_equal(plain, weighted)

    def test_params_projection_leaves_absent_out(self):
        """Projecting on the fitted backbone leaves zero-weight tracers out."""
        q, p = _line()
        state = MST.init(None, q, p)
        result = MST.project(MST.params(state), q, p, weights=_zero_weights())
        assert not _visited(result.indices)[list(ABSENT)].any()

    def test_quantity(self):
        """Quantity inputs leave the absent tracers out too."""
        u = pytest.importorskip("unxt")
        q, p = _line(far=True)
        qq = {k: u.Q(v, "kpc") for k, v in q.items()}
        pp = {k: u.Q(v, "km/s") for k, v in p.items()}
        meta = pcf.StateMetadata(usys=u.unitsystems.galactic)
        result = pcf.order(qq, pp, MST, weights=_zero_weights(), metadata=meta)
        assert int(result.n_visited) == N - len(ABSENT)


# ---------------------------------------------------------------------------
# RidgeOrderer, SOMOrderer, ChainOrderer


class TestDensityOrderersZeroWeight:
    """The ridge and the SOM fit multiplicities, so weight 0 is absent there too."""

    @pytest.mark.parametrize(
        "orderer",
        [
            pcf.orderers.RidgeOrderer(),
            pcf.orderers.SOMOrderer(n_prototypes=5),
            MST | pcf.orderers.SOMOrderer(n_prototypes=5),
        ],
        ids=["ridge", "som", "mst|som"],
    )
    def test_zero_weight_unvisited(self, orderer):
        """The absent tracers come out as ``-1``."""
        q, p = _line(far=True)
        result = pcf.order(
            q, p, orderer, weights=_zero_weights(), key=jax.random.key(0)
        )
        assert not _visited(result.indices)[list(ABSENT)].any()

    def test_som_seed_ignores_absent(self):
        """A far absent tracer does not tilt the axis the SOM is seeded along.

        The seeded lattice equals the one seeded on the present tracers alone.
        """
        q, p = _line(far=True)
        som = pcf.orderers.SOMOrderer(n_prototypes=5)
        keep = np.array([i for i in range(N) if i not in ABSENT])
        sub = som.init(
            None, {k: v[keep] for k, v in q.items()}, {k: v[keep] for k, v in p.items()}
        )
        full = som.init(None, q, p, weights=_zero_weights())
        np.testing.assert_allclose(
            full.prototype_positions["x"], sub.prototype_positions["x"], atol=1e-4
        )

    @pytest.mark.parametrize("far", [500.0, 1e25], ids=["box", "unit_frame"])
    def test_som_fit_ignores_absent_position(self, far):
        """Where an absent tracer sits changes nothing in the SOM fit.

        At 500 it would stretch the mixture's bounding box, and at 1e25 it
        would set the unit frame the SOM trains in.
        """
        q, p = _line()
        q_far = {"x": q["x"].at[ABSENT[0]].set(far), "y": q["y"]}
        som = pcf.orderers.SOMOrderer(
            n_prototypes=5, outlier_mixture=pcf.som.SOMMixture()
        )
        w = _zero_weights()
        near = pcf.order(q, p, som, weights=w).chord
        moved = pcf.order(q_far, p, som, weights=w).chord
        np.testing.assert_allclose(moved, near, rtol=1e-6)


# ---------------------------------------------------------------------------
# Weight 0 is the same as deleting the tracer


def _arc_with(case: str):
    """Build a noisy arc and weights: ``(q, p, w)``, as NumPy arrays.

    ``clump``: 120 present tracers and 60 absent ones in a tight clump on the
    track, more than a KD-tree query returns. ``random``: 49 of the 120 absent.
    ``few``: only 4 present, fewer than the KD-tree's ``k``.
    """
    rng = np.random.default_rng(3)
    ang = np.linspace(0.0, np.pi, 120)
    x = np.cos(ang) + rng.normal(0, 0.01, 120)
    y = np.sin(ang) + rng.normal(0, 0.01, 120)
    vx, vy, w = -np.sin(ang), np.cos(ang), np.ones(120)
    if case == "clump":
        cx, cy = np.cos(1.5), np.sin(1.5)
        x = np.append(x, cx + rng.normal(0, 0.004, 60))
        y = np.append(y, cy + rng.normal(0, 0.004, 60))
        vx, vy = np.append(vx, np.full(60, -cy)), np.append(vy, np.full(60, cx))
        w = np.append(w, np.zeros(60))
        shuffle = rng.permutation(180)
        x, y, vx, vy, w = (a[shuffle] for a in (x, y, vx, vy, w))
    elif case == "random":
        w[rng.choice(120, 49, replace=False)] = 0.0
    else:
        w[:] = 0.0
        w[[10, 11, 12, 13]] = 1.0
    q = {"x": x.astype(np.float32), "y": y.astype(np.float32)}
    p = {"x": vx.astype(np.float32), "y": vy.astype(np.float32)}
    return q, p, w.astype(np.float32)


def _jnp(tree: Any) -> Any:
    return jax.tree.map(jnp.asarray, tree)


def _order(data, orderer, w, **kw) -> Any:
    q, p = _jnp(data)
    return pcf.order(q, p, orderer, weights=jnp.asarray(w), **kw)


def _order_deleted(q, p, w, orderer):
    """Order the present tracers alone, with their indices in the full data."""
    keep = np.flatnonzero(w > 0)
    q, p = _jnp(jax.tree.map(lambda v: v[keep], (q, p)))
    sub: Any = pcf.order(q, p, orderer)
    return keep[np.asarray(sub.ordering)].tolist()


def _with_nan(q, p, w) -> Any:
    """Make the absent rows non-finite: NaN positions, infinite velocities."""
    gone = w <= 0
    return (
        {k: np.where(gone, np.nan, v).astype(np.float32) for k, v in q.items()},
        {k: np.where(gone, np.inf, v).astype(np.float32) for k, v in p.items()},
    )


class _TopK(pcf.strats.AbstractQueryStrategy):
    """A user's strategy: search the positions it is given, at every step."""

    def init(self, positions, /, *, metadata):  # noqa: ARG002
        return None

    def query(
        self,
        state,  # noqa: ARG002
        /,
        current_pos,
        current_vel,
        positions,
        velocities,
        metric_fn,
        metric_scale,
    ):
        d2 = sum((positions[k] - current_pos[k]) ** 2 for k in positions)
        idx = jax.lax.top_k(-d2, 6)[1]
        near = jax.tree.map(lambda v: v[idx], (positions, velocities))
        ds = metric_fn(current_pos, current_vel, *near, metric_scale)
        return pcf.strats.QueryResult(distances=ds, indices=idx)


def _walk(strategy, **kw):
    config = pcf.WalkConfig(strategy=strategy)
    return pcf.orderers.LocalFlowOrderer(config=config, metric_scale=0.1, **kw)


_MIXTURE = pcf.som.SOMMixture()
ORDERERS: dict[str, Any] = {
    "walk": _walk(pcf.strats.BruteForce()),
    "walk_both": _walk(pcf.strats.BruteForce(), direction="both"),
    "kdtree": _walk(pcf.strats.KDTree(k=5)),
    "kdtree_both": _walk(pcf.strats.KDTree(k=5), direction="both"),
    "user_strategy": _walk(_TopK()),
    "mst": pcf.orderers.MSTOrderer(),
    "ridge": pcf.orderers.RidgeOrderer(),
    "som": pcf.orderers.SOMOrderer(n_prototypes=10),
    "som_mixture": pcf.orderers.SOMOrderer(n_prototypes=10, outlier_mixture=_MIXTURE),
    "default": None,
}
WALKS = [k for k in ORDERERS if k.startswith(("walk", "kdtree"))]


class TestSameAsDeleting:
    """Ordering with zero weights equals ordering without those tracers."""

    @pytest.mark.parametrize("case", ["clump", "random"])
    @pytest.mark.parametrize("name", ORDERERS)
    def test_order(self, name, case):
        """The visit order is the one of the present tracers alone."""
        q, p, w = _arc_with(case)
        full = _order((q, p), ORDERERS[name], w)
        assert full.ordering.tolist() == _order_deleted(q, p, w, ORDERERS[name])

    @pytest.mark.parametrize("name", ORDERERS)
    def test_order_under_jit(self, name):
        """The same when the weights are traced."""
        q, p, w = _arc_with("clump")
        run = jax.jit(lambda w: _order((q, p), ORDERERS[name], w))
        idx = np.asarray(run(jnp.asarray(w)).indices)
        assert idx[idx >= 0].tolist() == _order_deleted(q, p, w, ORDERERS[name])

    @pytest.mark.parametrize("frac", [0.5, 0.7])
    def test_mst_under_jit_with_first_tracers_absent(self, frac):
        """Traced weights: absent tracers take no neighbour slot of a present one."""
        rng = np.random.default_rng(0)
        q, p, _ = _arc_with("random")
        shuffle = rng.permutation(120)
        q, p = jax.tree.map(lambda v: v[shuffle], (q, p))
        w = (rng.uniform(size=120) > frac).astype(np.float32)
        w[:25] = 0.0
        mst = pcf.orderers.MSTOrderer(k=6)
        idx = np.asarray(jax.jit(lambda w: _order((q, p), mst, w).indices)(w))
        assert idx[idx >= 0].tolist() == _order_deleted(q, p, w, mst)

    def test_mst_keeps_a_present_outlier_unvisited(self):
        """A present tracer the fit rejects is not visited in the full frame."""
        q, p, w = _arc_with("random")
        out = np.flatnonzero(w > 0)[[4, 30]]
        q["x"][out] += np.array([50, 80], np.float32)
        mst = pcf.orderers.MSTOrderer(on_disconnected="largest")
        got = _order((q, p), mst, w).ordering.tolist()
        assert got == _order_deleted(q, p, w, mst)
        assert not set(out) & set(got)

    def test_mst_velocity_factor(self):
        """Absent tracers do not reach the tree, also with velocity-scaled edges."""
        q, p, _ = _arc_with("random")
        w = (np.random.default_rng(3).uniform(size=120) > 0.6).astype(np.float32)
        mst = pcf.orderers.MSTOrderer(
            k=6, velocity_factor=2.0, on_disconnected="connect"
        )
        assert _order((q, p), mst, w).ordering.tolist() == _order_deleted(q, p, w, mst)

    @pytest.mark.parametrize("deleted", [False, True], ids=["weights", "deleted"])
    @pytest.mark.parametrize("seed", range(6))
    def test_both_halves_leave_the_start(self, seed, deleted):
        """With ``direction="both"`` rounding stops neither half on its first step."""
        rng = np.random.default_rng(seed)
        t = np.sort(rng.uniform(0, 3, 60))
        x = 3 * np.cos(t) + rng.normal(0, 0.05, 60)
        y = 3 * np.sin(t) + rng.normal(0, 0.05, 60)
        vx = -np.sin(t) + rng.normal(0, 0.05, 60)
        vy = np.cos(t) + rng.normal(0, 0.05, 60)
        shuffle, w = rng.permutation(60), np.ones(60, np.float32)
        w[rng.permutation(60)[:18]] = 0.0
        q, p = jax.tree.map(
            lambda a: a[shuffle].astype(np.float32),
            ({"x": x, "y": y}, {"x": vx, "y": vy}),
        )
        walk = _walk(pcf.strats.BruteForce(), direction="both")
        walk = dataclasses.replace(walk, metric_scale=0.3)
        want = _order_deleted(q, p, w, walk)
        if deleted:  # each half has an end of the arc to reach
            assert len(want) >= 35
        else:
            assert _order((q, p), walk, w).ordering.tolist() == want

    def test_default_orderer_counts_present(self):
        """Its minimum of 15 tracers is of the present ones."""
        q, p, w = _arc_with("few")
        with pytest.raises(ValueError, match=r"15 tracers of positive weight.*got 4"):
            _order((q, p), None, w)

    @pytest.mark.parametrize("name", WALKS)
    def test_fewer_present_than_k(self, name):
        """Fewer present tracers than KD-tree neighbours are still all found."""
        q, p, w = _arc_with("few")
        full = _order((q, p), ORDERERS[name], w)
        assert full.ordering.tolist() == _order_deleted(q, p, w, ORDERERS[name])

    @pytest.mark.parametrize("scale", [1e-6, 1e6, 1e15])
    def test_kdtree_scales(self, scale):
        """The absent tracers stay out of reach in float32, whatever the units."""
        q, p, w = _arc_with("clump")
        q = {k: v * np.float32(scale) for k, v in q.items()}
        walk = pcf.orderers.LocalFlowOrderer(
            config=pcf.WalkConfig(strategy=pcf.strats.KDTree(k=5)),
            metric_scale=0.1 * scale,
        )
        full = _order((q, p), walk, w)
        assert full.ordering.tolist() == _order_deleted(q, p, w, walk)

    @pytest.mark.parametrize("name", ["kdtree", "user_strategy"])
    def test_step_equals_run(self, name):
        """Stepping one tracer at a time takes the same path as a run."""
        q, p, w = _arc_with("clump")
        q, p, w = _jnp((q, p, w))
        walk = ORDERERS[name]
        stepped = ran = walk.init(None, q, p, weights=w)
        for _ in range(12):
            stepped, _ = walk.step(stepped, q, p, weights=w)
        ran, _ = walk.run(ran, q, p, 12, weights=w)
        np.testing.assert_array_equal(stepped.halves[0].path, ran.halves[0].path)


class TestNonFiniteAbsent:
    """An absent tracer may hold NaN or inf: a masked pixel has no value."""

    def test_som_step(self):
        """One `step` with NaN absent rows equals one with finite ones."""
        q, p, w = _arc_with("random")
        som = ORDERERS["som"]
        ends = []
        for data in ((q, p), _with_nan(q, p, w)):
            state = som.init(None, *_jnp((q, p)), weights=jnp.asarray(w))
            ends.append(som.step(state, *_jnp(data), weights=jnp.asarray(w))[0])
        assert _same_arrays(*ends)

    @pytest.mark.parametrize("name", ORDERERS)
    def test_order(self, name):
        """The order is that of the present tracers alone."""
        q, p, w = _arc_with("random")
        full = _order(_with_nan(q, p, w), ORDERERS[name], w)
        assert full.ordering.tolist() == _order_deleted(q, p, w, ORDERERS[name])

    @pytest.mark.parametrize("name", ORDERERS)
    def test_order_under_jit(self, name):
        """The same with everything traced."""
        q, p, w = _arc_with("random")
        run = jax.jit(lambda q, p, w: pcf.order(q, p, ORDERERS[name], weights=w))
        idx = np.asarray(run(*_jnp((*_with_nan(q, p, w), w))).indices)
        assert idx[idx >= 0].tolist() == _order_deleted(q, p, w, ORDERERS[name])

    @pytest.mark.parametrize("name", [n for n in ORDERERS if n != "default"])
    def test_project_on_params(self, name):
        """Projecting onto a fit gives the present tracers their usual order."""
        q, p, w = _arc_with("random")
        orderer = ORDERERS[name]
        wj = jnp.asarray(w)
        state = orderer.init(None, *_jnp((q, p)), weights=wj)
        state, _ = orderer.run(state, *_jnp((q, p)), orderer.num_steps(120), weights=wj)
        params = orderer.params(state)
        clean = orderer.project(params, *_jnp((q, p)), weights=wj)
        nan = orderer.project(params, *_jnp(_with_nan(q, p, w)), weights=wj)
        np.testing.assert_array_equal(nan.indices, clean.indices)

    @pytest.mark.parametrize("name", ORDERERS)
    def test_result_keeps_the_callers_arrays(self, name):
        """The result carries the data as given, NaN rows included."""
        q, p, w = _arc_with("random")
        qn, pn = _with_nan(q, p, w)
        full = _order((qn, pn), ORDERERS[name], w)
        np.testing.assert_array_equal(full.positions["x"], qn["x"])
        np.testing.assert_array_equal(full.velocities["y"], pn["y"])

    @pytest.mark.parametrize("name", ["mst", "ridge", "default"])
    def test_present_nan_still_raises(self, name):
        """A NaN position on a present tracer is refused as before."""
        q, p, w = _arc_with("random")
        qn, pn = _with_nan(q, p, w)
        qn["x"][np.flatnonzero(w > 0)[5]] = np.nan
        with pytest.raises(ValueError, match="finite"):
            _order((qn, pn), ORDERERS[name], w)

    def test_first_present_nan_still_raises(self):
        """Also on the present tracer whose values stand in for the absent ones."""
        q, p, w = _arc_with("random")
        qn, pn = _with_nan(q, p, w)
        qn["x"][np.flatnonzero(w > 0)[0]] = np.nan
        with pytest.raises(ValueError, match="finite"):
            _order((qn, pn), ORDERERS["mst"], w)

    @pytest.mark.parametrize("name", ["walk", "kdtree", "mst", "ridge", "som"])
    def test_gradient_is_finite(self, name):
        """The chord's gradient is finite, and 0 on the absent rows."""
        q, p, w = _arc_with("random")
        qn, pn = _jnp(_with_nan(q, p, w))

        def length(q):
            res = pcf.order(q, pn, ORDERERS[name], weights=jnp.asarray(w))
            return jnp.sum(jnp.where(w > 0, jnp.nan_to_num(res.chord), 0.0))

        g = jax.grad(length)(qn)
        assert bool(jnp.all(jnp.isfinite(g["x"])))
        assert not np.any(np.asarray(g["x"])[w <= 0])

    def test_quantity(self):
        """Quantity rows of an absent tracer may be NaN, and come back as given."""
        u = pytest.importorskip("unxt")
        q, p, w = _arc_with("random")
        qn, pn = _jnp(_with_nan(q, p, w))
        res: Any = pcf.order(
            {k: u.Q(v, "kpc") for k, v in qn.items()},
            {k: u.Q(v, "km/s") for k, v in pn.items()},
            ORDERERS["mst"],
            weights=jnp.asarray(w),
            metadata=pcf.StateMetadata(usys=u.unitsystems.galactic),
        )
        assert int(res.n_visited) == int((w > 0).sum())
        np.testing.assert_array_equal(res.positions["x"].value, qn["x"])


class TestNormalizer:
    """The training normalizer is fitted to the present tracers only."""

    PLAN = pcf.nn.Plan(encoder=0, decoder=0, joint=0)

    def _fit(self, data, w=None, decoder=None, **kw):
        trainer = pcf.nn.TrackTrainer(**kw)
        q, p = _jnp(data)
        w = None if w is None else jnp.asarray(w)
        ordering = pcf.order(q, p, ORDERERS["mst"], weights=w)
        return trainer.init(
            jax.random.key(0), q, p, ordering, plan=self.PLAN, decoder=decoder
        )

    @staticmethod
    def _stats(state):
        n = state.model.normalizer
        return jnp.concat([n.q_mean, n.q_std, n.p_mean, n.p_std])

    def _deleted(self, q, p, w, **kw):
        keep = w > 0
        return self._fit(jax.tree.map(lambda v: v[keep], (q, p)), **kw)

    @pytest.mark.parametrize("nan", [False, True], ids=["finite", "nan"])
    def test_equals_deletion(self, nan):
        """Mean and standard deviation equal those of the present tracers."""
        q, p, w = _arc_with("random")
        data = _with_nan(q, p, w) if nan else (q, p)
        got = self._stats(self._fit(data, w))
        want = self._stats(self._deleted(q, p, w))
        np.testing.assert_allclose(got, want, atol=2e-6)

    def test_under_jit(self):
        """The same with traced weights."""
        q, p, w = _arc_with("random")
        got = jax.jit(lambda w: self._stats(self._fit((q, p), w)))(jnp.asarray(w))
        want = self._stats(self._deleted(q, p, w))
        np.testing.assert_allclose(got, want, atol=2e-6)

    def test_positive_weights_change_nothing(self):
        """With every weight positive it is exactly the unweighted normalizer."""
        q, p, _ = _arc_with("random")
        w = np.random.default_rng(1).uniform(0.01, 3.0, 120).astype(np.float32)
        np.testing.assert_array_equal(
            self._stats(self._fit((q, p), w)), self._stats(self._fit((q, p)))
        )

    def test_positive_weights_change_nothing_under_jit(self):
        """Exactly so under jit too, to the last bit.

        The data is traced on both sides: XLA folds constant data at compile
        time, which rounds differently.
        """
        q, p, _ = _arc_with("random")
        weighted = jax.jit(lambda q, p, w: self._stats(self._fit((q, p), w)))
        plain = jax.jit(lambda q, p: self._stats(self._fit((q, p))))
        np.testing.assert_array_equal(weighted(q, p, np.ones(120)), plain(q, p))

    def test_background_density(self):
        """The mixture's background density is that of the present tracers."""
        q, p, w = _arc_with("random")
        kw = {"membership": pcf.nn.MixtureMembershipConfig()}
        got = self._fit(_with_nan(q, p, w), w, **kw).log_bg_density
        want = self._deleted(q, p, w, **kw).log_bg_density
        np.testing.assert_allclose(got, want, rtol=1e-5)

    @pytest.mark.parametrize("absent", [1e4, np.nan])
    def test_background_velocity(self, absent):
        """An absent tracer's velocity does not reach the velocity background."""
        q, p, w = _arc_with("random")
        net = pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=jax.random.key(1))
        kw = {
            "membership": pcf.nn.MixtureMembershipConfig(velocity_membership=True),
            "decoder": pcf.nn.PhaseSpaceTrackNet(net, net),
        }
        p_wild = {c: np.where(w > 0, v, absent) for c, v in p.items()}
        got = self._fit((q, p_wild), w, **kw).log_bg_velocity
        want = self._deleted(q, p, w, **kw).log_bg_velocity
        np.testing.assert_allclose(got, want, rtol=1e-5)

    def test_quantity(self):
        """Quantity data gives the same statistics, with units."""
        u = pytest.importorskip("unxt")
        q, p, w = _arc_with("random")
        present = jnp.asarray(w > 0)
        qn, pn = _jnp((q, p))
        plain = pcf.nn.StandardScalerNormalizer(qn, pn, where=present)
        units: Any = pcf.nn.StandardScalerNormalizer(
            {k: u.Q(v, "kpc") for k, v in qn.items()},
            {k: u.Q(v, "km/s") for k, v in pn.items()},
            where=present,
        )
        for name, unit in (
            ("q_mean", "kpc"),
            ("q_std", "kpc"),
            ("p_mean", "km/s"),
            ("p_std", "km/s"),
        ):
            got = getattr(units, name)
            assert got.unit == u.unit(unit)
            np.testing.assert_allclose(got.value, getattr(plain, name), rtol=1e-5)


# ---------------------------------------------------------------------------
# Weights given with a prior, or only at project


class TestPriorWithWeights:
    """A prior ordered without the weights does not bring absent tracers back."""

    PRIOR = pcf.orderers.MSTOrderer(velocity_weight=0.3, orient_by_velocity=True)
    CASES: ClassVar[dict[str, Any]] = {
        "walk": _walk(pcf.strats.BruteForce()),
        "som": pcf.orderers.SOMOrderer(n_prototypes=10),
    }

    def _setup(self, name):
        """Give the prior's first tracer, and every third along it, weight 0."""
        q, p, w = _arc_with("random")
        q, p = _jnp((q, p))
        prior = pcf.order(q, p, self.PRIOR)
        w = np.ones_like(w)
        w[np.asarray(prior.ordering)[::3]] = 0.0
        return q, p, prior, w, self.CASES[name]

    def _deleted(self, q, p, prior, w, orderer) -> Any:
        """Order the present tracers after the same prior without the others."""
        keep = np.flatnonzero(w > 0)
        q, p = jax.tree.map(lambda v: v[keep], (q, p))
        idx = np.asarray(prior.ordering)
        idx = np.searchsorted(keep, idx[w[idx] > 0])
        sub = dataclasses.replace(
            prior, positions=q, velocities=p, indices=jnp.asarray(idx), chord=None
        )
        return keep, sub, pcf.order(q, p, orderer, prior=sub)

    @pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
    @pytest.mark.parametrize("name", CASES)
    def test_order(self, name, jit):
        """The order is that of the present tracers with the prior cut to them."""
        q, p, prior, w, orderer = self._setup(name)

        def run(prior, w):
            return pcf.order(q, p, orderer, prior=prior, weights=w).indices

        got = (jax.jit(run) if jit else run)(prior, jnp.asarray(w))
        keep, _, want = self._deleted(q, p, prior, w, orderer)
        assert _present_order(got) == keep[np.asarray(want.ordering)].tolist()

    def test_som_start(self):
        """The metric scale and the lattice seed do not see absent tracers."""
        q, p, prior, w, som = self._setup("som")
        got = som.init(None, q, p, prior=prior, weights=jnp.asarray(w))
        keep, sub, _ = self._deleted(q, p, prior, w, som)
        q, p = jax.tree.map(lambda v: v[keep], (q, p))
        want = som.init(None, q, p, prior=sub)
        np.testing.assert_allclose(got.metric_scale, want.metric_scale, rtol=1e-5)
        for k in q:
            np.testing.assert_allclose(
                got.prototype_positions[k], want.prototype_positions[k], atol=1e-5
            )

    def test_prior_with_no_present_tracer(self):
        """The walk then starts on the first present tracer, as with no prior."""
        q, p = _line()
        prior = pcf.order(q, p, MST)
        first = np.asarray(prior.ordering)[:3]
        prior = dataclasses.replace(
            prior, indices=jnp.full(N, -1).at[:3].set(jnp.asarray(first))
        )
        w = jnp.ones(N).at[first].set(0.0)
        got = pcf.order(q, p, WALK, prior=prior, weights=w).indices
        np.testing.assert_array_equal(got, pcf.order(q, p, WALK, weights=w).indices)

    def test_prior_of_a_larger_dataset_still_raises(self):
        """An index past the data keeps its error, whatever the last weight is."""
        q, p = _line()
        big = {k: jnp.append(v, 2 * v[-1] - v[-2]) for k, v in q.items()}
        prior = pcf.order(big, {k: jnp.append(v, v[-1]) for k, v in p.items()}, MST)
        w = jnp.ones(N).at[-1].set(0.0)
        with pytest.raises(ValueError, match="outside"):
            pcf.order(q, p, self.CASES["som"], prior=prior, weights=w)


class TestWeightsOnlyAtProject:
    """A tracer given weight 0 only at `project` is left out of the walk's order."""

    @pytest.mark.parametrize("direction", ["forward", "backward", "both"])
    @pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
    def test_indices(self, direction, jit):
        """The walk's order without them, as a prefix."""
        q, p = _line()
        walk = pcf.orderers.LocalFlowOrderer(direction=direction, start_idx=9)
        state, _ = walk.run(walk.init(None, q, p), q, p, N)
        visited = walk.project(state, q, p).ordering.tolist()

        def run(w):
            return walk.project(state, q, p, weights=w).indices

        got = np.asarray((jax.jit(run) if jit else run)(_zero_weights()))
        want = [i for i in visited if i not in ABSENT]
        assert got.tolist() == want + [-1] * (N - len(want))

    def test_chord(self):
        """The chord runs along the present tracers only."""
        q, p = _line(far=True)
        w = _zero_weights()
        state, _ = WALK.run(WALK.init(None, q, p), q, p, N)
        got: Any = WALK.project(state, q, p, weights=w).chord
        want: Any = pcf.order(q, p, WALK, weights=w).chord
        np.testing.assert_allclose(got, want, rtol=1e-6)


@pytest.mark.parametrize("seed", range(12))
def test_som_direction_with_tracer_zero_absent(seed):
    """A stand-alone SOM runs the same way as with the absent tracers deleted."""
    rng = np.random.default_rng(seed)
    q = {k: rng.normal(size=40).astype(np.float32) * s for k, s in (("x", 3), ("y", 1))}
    p = {k: np.ones(40, np.float32) for k in q}
    w = (rng.uniform(size=40) > 0.4).astype(np.float32)
    w[0] = 0.0
    som = pcf.orderers.SOMOrderer(n_prototypes=5)
    assert _order((q, p), som, w).ordering.tolist() == _order_deleted(q, p, w, som)


# ---------------------------------------------------------------------------
# Training


def _same_arrays(a, b) -> bool:
    return bool(
        eqx.tree_equal(eqx.filter(a, eqx.is_array), eqx.filter(b, eqx.is_array))
    )


class TestTrainingIgnoresAbsent:
    """No phase of the track fit counts a tracer of weight 0."""

    PLAN = pcf.nn.Plan(encoder=3, decoder=3, joint=4)
    # The threshold makes the encoder call every tracer a member.
    TRAINER = pcf.nn.TrackTrainer(member_threshold=0.0)

    def _fit(self, trainer, ordering, w, decoder=None, **errors):
        q, p = ordering.positions, ordering.velocities
        state = trainer.init(
            jax.random.key(0), q, p, ordering, plan=self.PLAN, decoder=decoder
        )
        data = trainer.prepare(q, p, ordering, weights=w, **errors)
        state, info = trainer.run(state, data)
        assert bool(jnp.all(jnp.isfinite(info.loss)))
        return state.model

    @pytest.mark.parametrize("absent_error", [1e-3, 1e-30, 1e30])
    @pytest.mark.parametrize(
        "kind", ["plain", "mixture", "velocity", "v_width", "v_width-mixture"]
    )
    def test_errors_of_absent_rows(self, kind, absent_error):
        """An absent row's placeholder errors do not change the trained model."""
        q, p, w = _jnp(_arc_with("random"))
        ordering = pcf.order(q, p, ORDERERS["mst"], weights=w)
        trainer, decoder = self.TRAINER, None
        if "mixture" in kind:
            trainer = pcf.nn.TrackTrainer(
                member_threshold=0.0, membership=pcf.nn.MixtureMembershipConfig()
            )
        elif kind == "v_width":  # a fitted width warns at the default lambda_q
            trainer = pcf.nn.TrackTrainer(member_threshold=0.0, lambda_q=100.0)
        if kind.startswith("v"):
            k1, k2, k3 = jax.random.split(jax.random.key(1), 3)
            decoder = pcf.nn.PhaseSpaceTrackNet(
                pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=k1),
                pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=k2),
                v_width=pcf.nn.VelocityWidthNet(2, key=k3) if "width" in kind else None,
            )
        models = []
        for e in (0.1, absent_error):
            errors = {k: jnp.where(w > 0, 0.1, e) for k in q}
            kw = {"position_errors": errors}
            if kind.startswith("v"):
                kw["velocity_errors"] = errors
            models.append(self._fit(trainer, ordering, w, decoder, **kw))
        assert _same_arrays(*models)

    def test_weights_only_at_prepare(self):
        """Weights given to `prepare` alone take the tracers out of every phase."""
        q, p, w = _jnp(_arc_with("random"))
        ordering = pcf.order(q, p, ORDERERS["mst"])
        idx = np.asarray(ordering.ordering)
        idx = idx[np.asarray(w)[idx] > 0]
        cut = dataclasses.replace(
            ordering, indices=jnp.full(len(w), -1).at[: len(idx)].set(idx)
        )
        assert _same_arrays(
            self._fit(self.TRAINER, ordering, w), self._fit(self.TRAINER, cut, w)
        )

    def test_track_net_mask(self):
        """`train_track_net` ignores the target of a tracer of weight 0."""
        gamma = jnp.linspace(0.0, 1.0, 20)
        w = jnp.ones(20).at[4].set(0.0)
        net = pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=jax.random.key(0))
        nets = [
            train_track_net(
                net,
                gamma,
                jnp.stack([gamma, gamma], 1).at[4].set(target),
                jnp.ones(20, bool),
                config=TrackTrainingConfig(n_epochs=3, show_pbar=False),
                weights=w,
                key=jax.random.key(1),
            )[0]
            for target in (0.0, jnp.nan)
        ]
        assert _same_arrays(*nets)

    def test_track_net_batches(self):
        """`train_track_net` puts no tracer of weight 0 in a batch."""
        gamma = jnp.linspace(0.0, 1.0, 20)
        w = jnp.ones(20).at[jnp.array([1, 4, 5, 9, 13, 16])].set(0.0)
        net = pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=jax.random.key(0))
        nets = [
            train_track_net(
                net,
                gamma,
                jnp.stack([gamma, gamma], 1),
                mask,
                config=TrackTrainingConfig(n_epochs=3, batch_size=4, show_pbar=False),
                weights=w,
                key=jax.random.key(1),
            )[0]
            for mask in (jnp.ones(20, bool), w > 0)
        ]
        assert _same_arrays(*nets)

    @pytest.mark.parametrize("why", ["weights", "exclude", "both"])
    @pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
    def test_nothing_to_train_on_raises(self, why, jit):
        """No ordered tracer left to fit is an error, not a NaN loss."""
        q, p, w = _jnp(_arc_with("random"))
        ordering = pcf.order(q, p, ORDERERS["mst"], weights=w)
        w, ex = {
            "weights": (1.0 - w, None),  # only the unordered tracers are present
            "exclude": (w, jnp.ones(120, bool)),
            "both": (w.at[:60].set(0.0), jnp.arange(120) >= 60),
        }[why]

        def prepare(w):
            return self.TRAINER.prepare(q, p, ordering, weights=w, exclude=ex)

        if jit:
            with pytest.raises(RuntimeError, match="nothing to train on"):
                eqx.filter_jit(prepare)(w)
        else:
            with pytest.raises(ValueError, match="nothing to train on"):
                prepare(w)

    def test_joint_mask(self):
        """The joint phase takes weight-0 tracers out of the mask it is given."""
        q, p, w = _jnp(_arc_with("random"))
        norm = pcf.nn.StandardScalerNormalizer(q, p)
        model = pcf.nn.PathAutoencoder.make(
            norm, gamma_range=(-1.0, 1.0), key=jax.random.key(0)
        )
        ws = jnp.concat(norm.transform(q, p), axis=1)
        errors = jnp.where(w[:, None] > 0, 0.1, 1e-3) * jnp.ones((1, 2))
        config = EncoderDecoderTrainingConfig(
            n_epochs=3, show_pbar=False, member_threshold=0.0
        )
        models = [
            train_ordering_and_track_net(
                model,
                ws,
                mask,
                config=config,
                weights=w,
                position_errors=errors,
                key=jax.random.key(2),
            )[0]
            for mask in (jnp.ones(len(w), bool), w > 0)
        ]
        assert _same_arrays(*models)


class TestJointLossCountsPresent:
    """The joint loss averages over the present tracers, not over every row."""

    N = 24

    def _model(self):
        t = jnp.linspace(0.0, 2.0, self.N)
        q, p = (
            {"x": jnp.cos(t), "y": jnp.sin(t)},
            {"x": -jnp.sin(t), "y": jnp.cos(t)},
        )
        norm = pcf.nn.StandardScalerNormalizer(q, p)
        model = pcf.nn.PathAutoencoder.make(
            norm, gamma_range=(-1.0, 1.0), key=jax.random.key(0)
        )
        return model, jnp.concat(norm.transform(q, p), axis=1)

    @pytest.mark.parametrize("threshold", [0.0, 1.0], ids=["positives", "negatives"])
    @pytest.mark.parametrize("n_absent", [8, 200])
    def test_loss_equals_deletion(self, n_absent, threshold):
        """Adding absent rows leaves the loss as it was.

        A threshold of 0 calls every tracer a member (false positives), one of 1
        calls none (false negatives).
        """
        model, ws = self._model()
        mask = jnp.arange(self.N) % 2 == 0

        def loss(ws, w, mask):
            return compute_decoder_loss(
                model,
                ws,
                w,
                jnp.ones((len(ws), 2)),
                mask,
                lambda_q=1.0,
                lambda_p=1.0,
                member_threshold=threshold,
                key=jax.random.key(1),
            )

        rows = jnp.repeat(ws[:1], n_absent, axis=0)
        got = loss(
            jnp.concat([ws, rows]),
            jnp.pad(jnp.ones(self.N), (0, n_absent)),
            jnp.concat([mask, jnp.ones(n_absent, bool)]),
        )
        np.testing.assert_allclose(got, loss(ws, jnp.ones(self.N), mask), rtol=1e-5)

    def test_batch_padding_is_absent(self):
        """The rows that fill the last batch train like tracers of weight 0."""
        model, ws = self._model()
        mask = jnp.arange(self.N) % 2 == 0
        n_pad = 32 - self.N
        config = EncoderDecoderTrainingConfig(
            n_epochs=3, batch_size=32, show_pbar=False, member_threshold=0.0
        )
        kw: dict[str, Any] = {"config": config, "key": jax.random.key(2)}
        padded = train_ordering_and_track_net(model, ws, mask, **kw)[0]
        absent = train_ordering_and_track_net(
            model,
            jnp.pad(ws, ((0, n_pad), (0, 0))),
            jnp.pad(mask, (0, n_pad)),
            weights=jnp.pad(jnp.ones(self.N), (0, n_pad)),
            **kw,
        )[0]
        for a, b in zip(
            jax.tree.leaves(eqx.filter(padded, eqx.is_array)),
            jax.tree.leaves(eqx.filter(absent, eqx.is_array)),
            strict=True,
        ):
            np.testing.assert_allclose(a, b, atol=1e-6)


class TestRunningMeanDecoder:
    """The running mean does not see tracers of weight 0."""

    def _make(self, *, nan=False, update=False, **kw):
        q, p, w = _arc_with("random")
        norm = pcf.nn.StandardScalerNormalizer(*_jnp((q, p)))
        if nan:
            q, p = _with_nan(q, p, w)
        encoder = pcf.nn.OrderingNet(
            in_size=4,
            width_size=8,
            depth=1,
            gamma_range=(0.0, 1.0),
            key=jax.random.key(0),
        )
        make: Any = pcf.nn.RunningMeanDecoder.make
        kw = {"weights": jnp.asarray(w), "member_threshold": 0.0, **kw}
        q, p = _jnp((q, p))
        decoder = make(encoder, norm, q, p, **kw)
        if update:
            model = pcf.nn.EncoderExternalDecoder(encoder, decoder, norm)
            ws = jnp.concat(norm.transform(q, p), axis=1)
            decoder = decoder.update(model, ws, weights=jnp.asarray(w))
        return decoder, w

    def test_nearest_is_present(self):
        """An empty window falls back to present tracers only."""
        decoder, w = self._make(empty_window="nearest", window_size=1e-9)
        clean, _ = self._make(window_size=1e-9)
        assert not np.asarray(clean.member_train)[w <= 0].any()
        out = jax.vmap(decoder)(decoder.gamma_train)
        d = jnp.linalg.norm(
            out[:, None] - decoder.positions_train[w > 0][None], axis=-1
        )
        assert float(jnp.max(jnp.min(d, axis=1))) < 1e-5

    @pytest.mark.parametrize("update", [False, True], ids=["make", "update"])
    def test_nan_rows(self, update):
        """NaN on absent rows gives the same finite track as numbers there."""
        got, w = self._make(nan=True, update=update, window_size=0.5)
        want, _ = self._make(update=update, window_size=0.5)
        gamma = want.gamma_train[jnp.asarray(np.flatnonzero(w > 0))]
        track = jax.vmap(want)(gamma)
        assert bool(jnp.all(jnp.isfinite(track)))
        np.testing.assert_array_equal(jax.vmap(got)(gamma), track)


@pytest.mark.parametrize("mixture", [None, _MIXTURE], ids=["plain", "mixture"])
def test_som_fit_equals_deletion(mixture):
    """`som.fit` ignores where a datum of weight 0 sits, as if it were deleted."""
    q, p, w = _arc_with("random")
    q = {k: np.where(w > 0, v, 50.0).astype(np.float32) for k, v in q.items()}
    q_cut, p_cut = _jnp(jax.tree.map(lambda v: v[w > 0], (q, p)))
    seed = pcf.som.init_prototypes(q_cut, p_cut, n_prototypes=8)

    def fit(q, p, **kw):
        metric = pcf.metrics.SpatialDistanceMetric()
        res = pcf.som.fit(*seed, q, p, metric=metric, outlier_mixture=mixture, **kw)
        return res.prototype_positions

    got, want = fit(*_jnp((q, p)), weights=jnp.asarray(w)), fit(q_cut, p_cut)
    for k in want:
        np.testing.assert_allclose(got[k], want[k], atol=1e-5)


# ---------------------------------------------------------------------------
# NumPy data and plain Python weights


class TestInputTypes:
    """The training calls take NumPy data with traced weights, and list weights."""

    PIPE = pcf.TrackPipeline(MST, plan=pcf.Plan(encoder=1, decoder=1, joint=1))
    KEY = jax.random.key(0)

    def _calls(self) -> dict[str, Any]:
        """Each call as a function of the weights, on NumPy data."""
        qj, pj = _line()
        q, p = jax.tree.map(np.asarray, (qj, pj))
        pipe, trainer = self.PIPE, pcf.nn.TrackTrainer()
        ordering: Any = pcf.order(qj, pj, MST)
        state, _ = pipe.fit(self.KEY, qj, pj)
        norm = pcf.nn.StandardScalerNormalizer(qj, pj)
        encoder = pcf.nn.OrderingNet(
            in_size=4, width_size=8, depth=1, key=jax.random.key(0)
        )

        def init(w):
            o = dataclasses.replace(ordering, weights=w)
            return trainer.init(
                self.KEY, q, p, o, plan=pipe.plan
            ).model.normalizer.q_mean

        def make(w):
            make: Any = pcf.nn.RunningMeanDecoder.make
            return make(encoder, norm, q, p, weights=w).positions_train

        return {
            "fit": lambda w: pipe.fit(self.KEY, q, p, weights=w)[1].train.loss,
            "init": init,
            "prepare": lambda w: trainer.prepare(q, p, ordering, weights=w).weights,
            "result": lambda w: pipe.result(state, q, p, weights=w).gamma,
            "make": make,
        }

    @pytest.mark.parametrize("name", ["fit", "init", "prepare", "result", "make"])
    def test_numpy_data_under_jit(self, name):
        """Traced weights with NumPy data give what they give eagerly."""
        call, w = self._calls()[name], _zero_weights()
        np.testing.assert_allclose(jax.jit(call)(w), call(w), rtol=1e-3, atol=1e-4)

    def test_numpy_data_under_vmap(self):
        """The same under vmap over the weights."""
        call = self._calls()["fit"]
        out = jax.vmap(call)(jnp.stack([_zero_weights(), jnp.ones(N)]))
        assert bool(jnp.all(jnp.isfinite(out)))

    @pytest.mark.parametrize("name", ["fit", "prepare", "result", "make"])
    def test_list_weights(self, name):
        """A plain list of weights does what the array does."""
        call, w = self._calls()[name], _zero_weights()
        np.testing.assert_array_equal(call(w.tolist()), call(w))

    def test_fill_keeps_units(self):
        """Quantities filled under jit keep their unit."""
        u = pytest.importorskip("unxt")
        x = {"x": u.Q(jnp.arange(N, dtype=float), "kpc")}
        out: Any = jax.jit(lambda w: fill_absent(x, w))(_zero_weights())
        assert out["x"].unit == x["x"].unit
