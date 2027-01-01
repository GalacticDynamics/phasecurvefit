"""Tests for the MST-backbone orderer (``pcf.orderers.MSTOrderer``)."""

import functools
import re
import warnings
from typing import TypedDict

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import phasecurvefit as pcf
from phasecurvefit._src.abstract_result import AbstractResult
from phasecurvefit._src.optional_deps import OptDeps
from phasecurvefit._src.orderers import mst


class _MSTKwargs(TypedDict, total=False):
    """Graph keyword arguments for ``MSTOrderer`` shared between calls in a test."""

    k: int
    jump_cap: float
    velocity_weight: float


class _WarnKwargs(TypedDict):
    """Keyword arguments for ``mst._warn_if_disconnected``."""

    k: int
    jump_cap: float
    sever_cos_threshold: float | None


def _open_ring(n=240, gap_deg=20.0, seed=0):
    """Points on a near-closed ring with a small angular gap (an open loop).

    Evenly spaced in angle so the along-ring kNN graph stays connected while the
    gap chord exceeds ``jump_cap`` and is severed.
    """
    rng = np.random.default_rng(seed)
    ang = np.linspace(0.0, (360.0 - gap_deg), n) * np.pi / 180.0
    x, y = np.cos(ang), np.sin(ang)
    perm = rng.permutation(n)
    pos = {"x": jnp.asarray(x[perm]), "y": jnp.asarray(y[perm])}
    vel = {"x": jnp.asarray(-np.sin(ang)[perm]), "y": jnp.asarray(np.cos(ang)[perm])}
    return pos, vel, jnp.asarray(ang[perm])


class TestMSTNamespace:
    """Tests for MST namespace."""

    def test_exported(self):
        """Exported."""
        assert hasattr(pcf.orderers, "MSTOrderer")


class TestMSTConformance:
    """Tests for MST conformance."""

    def test_returns_orderingresult_with_backbone(self, sine_arc):
        """Returns orderingresult with backbone."""
        pos, vel, _ = sine_arc(scatter=0.02)
        res = pcf.order(pos, vel, pcf.orderers.MSTOrderer(k=8, jump_cap=2.0))
        assert isinstance(res, AbstractResult)
        assert res.backbone is not None
        assert res.gamma_range == (-1.0, 1.0)
        # every tracer ordered (no -1) for a connected graph
        assert jnp.all(res.indices >= 0)
        assert set(res.indices.tolist()) == set(range(len(res.indices)))
        out = res(jnp.linspace(-1.0, 1.0, 11))
        assert jnp.all(jnp.isfinite(out["x"]))

    def test_mismatched_component_keys_raise(self):
        """Positions and velocities must share the same component keys."""
        pos = {"x": jnp.arange(4.0), "y": jnp.arange(4.0)}
        vel = {"x": jnp.ones(4), "z": jnp.ones(4)}  # 'z' != 'y'
        with pytest.raises(ValueError, match="same component keys"):
            pcf.order(pos, vel, pcf.orderers.MSTOrderer(k=2, jump_cap=10.0))


class TestMSTOrderingCorrectness:
    """Tests for MST ordering correctness."""

    def test_monotone_in_true_arclength(self, sine_arc):
        """Monotone in true arclength."""
        pos, vel, t = sine_arc(n=300, scatter=0.02)
        res = pcf.order(pos, vel, pcf.orderers.MSTOrderer(k=8, jump_cap=2.0))
        t_ordered = np.asarray(t)[np.asarray(res.ordering)]
        # rank correlation with position-in-order is ~ +/-1 for a clean arc
        rho = np.corrcoef(np.arange(t_ordered.size), t_ordered)[0, 1]
        assert abs(rho) > 0.99

    def test_endpoints_are_extremes(self, sine_arc):
        """Endpoints are extremes."""
        pos, vel, t = sine_arc(n=300, scatter=0.02)
        res = pcf.order(pos, vel, pcf.orderers.MSTOrderer(k=8, jump_cap=2.0))
        order = np.asarray(res.ordering)
        t = np.asarray(t)
        # the two tips sit at the two ends of the true parameter range
        tip_t = sorted([t[order[0]], t[order[-1]]])
        assert tip_t[0] < 0.02
        assert tip_t[1] > 0.98


class TestMSTChord:
    """``chord`` is the arc length along the backbone at the nearest vertex."""

    @staticmethod
    def _line_with_interloper():
        t = jnp.linspace(0.0, 3.0, 40)
        pos = {"x": t, "y": jnp.zeros(40).at[20].set(0.5)}
        vel = {"x": jnp.ones(40), "y": jnp.zeros(40)}
        return pos, vel

    def test_interloper_adds_no_length(self):
        """A sample off to the side gets the backbone's arc length beside it.

        Summing steps along the ordering would add the step out to the
        interloper and back, about 1 on this line of length 3.
        """
        pos, vel = self._line_with_interloper()
        res = pcf.order(pos, vel, pcf.orderers.MSTOrderer(k=5, jump_cap=10.0))
        assert res.chord is not None
        assert float(jnp.nanmax(res.chord)) == pytest.approx(3.0, abs=0.1)

    def test_increases_along_ordering(self):
        """The chord never decreases along the ordering."""
        pos, vel = self._line_with_interloper()
        res = pcf.order(pos, vel, pcf.orderers.MSTOrderer(k=5, jump_cap=10.0))
        idx = np.asarray(res.indices)
        chord = np.asarray(res.chord)[idx[idx >= 0]]
        assert bool(np.all(np.diff(chord) >= 0))

    def test_unvisited_is_nan(self):
        """Samples the MST leaves unvisited carry ``nan``."""
        # Two pieces 5 apart: only the longer one is ordered.
        x = jnp.concat([jnp.linspace(0.0, 3.0, 30), jnp.linspace(8.0, 9.0, 10)])
        pos = {"x": x, "y": jnp.zeros(40)}
        vel = {"x": jnp.ones(40), "y": jnp.zeros(40)}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = pcf.order(
                pos,
                vel,
                pcf.orderers.MSTOrderer(k=4, jump_cap=1.0, on_disconnected="largest"),
            )
        assert res.chord is not None
        idx = np.asarray(res.indices)
        visited = np.zeros(len(res.chord), dtype=np.bool_)
        visited[idx[idx >= 0]] = True
        assert bool(np.all(np.isnan(np.asarray(res.chord)[~visited])))
        assert bool(np.all(np.isfinite(np.asarray(res.chord)[visited])))

    def test_jit_and_grad(self):
        """Traced, it matches eager on the same backend, with a finite gradient."""
        pos, vel = self._line_with_interloper()
        orderer = pcf.orderers.MSTOrderer(
            k=5, jump_cap=10.0, neighbors=pcf.neighbors.BucketKDTree()
        )
        eager = pcf.order(pos, vel, orderer).chord
        traced = jax.jit(lambda q: pcf.order(q, vel, orderer).chord)(pos)
        assert eager is not None
        np.testing.assert_allclose(traced, eager, rtol=1e-6)
        grad = jax.grad(lambda q: jnp.sum(pcf.order(q, vel, orderer).chord))(pos)
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in grad.values())
        assert any(float(jnp.max(jnp.abs(g))) > 0 for g in grad.values())


class TestMSTLoop:
    """Tests for MST loop."""

    def test_full_coverage_and_tips_at_gap(self):
        """Full coverage and tips at gap."""
        pos, vel, ang = _open_ring(n=240, gap_deg=20.0)
        res = pcf.order(pos, vel, pcf.orderers.MSTOrderer(k=10, jump_cap=0.1))
        assert jnp.all(res.indices >= 0)  # ~100% coverage
        order = np.asarray(res.ordering)
        ang = np.asarray(ang)
        # the two ends of the ordering sit at the two sides of the gap
        tip_angs = sorted([ang[order[0]], ang[order[-1]]])
        assert tip_angs[0] < np.deg2rad(20.0)  # near angle 0
        assert tip_angs[1] > np.deg2rad(320.0)  # near angle 340 (other gap edge)


class TestMSTDeterminism:
    """Tests for MST determinism."""

    def test_deterministic(self, sine_arc):
        """Deterministic."""
        pos, vel, _ = sine_arc(scatter=0.02)
        o = pcf.orderers.MSTOrderer(k=8, jump_cap=2.0)
        assert jnp.array_equal(
            pcf.order(pos, vel, o).indices, pcf.order(pos, vel, o).indices
        )


def _two_clusters(n_a=80, n_b=30):
    """Two well-separated line clusters -> a disconnected kNN graph."""
    xa = np.linspace(0.0, 1.0, n_a)
    xb = np.linspace(0.0, 1.0, n_b) + 100.0
    x = np.concatenate([xa, xb])
    y = np.zeros_like(x)
    pos = {"x": jnp.asarray(x), "y": jnp.asarray(y)}
    vel = {"x": jnp.ones_like(jnp.asarray(x)), "y": jnp.zeros_like(jnp.asarray(x))}
    return pos, vel


class TestMSTDisconnected:
    """Tests for MST disconnected."""

    def test_raise_on_disconnected(self, sine_arc):
        """Raise on disconnected."""
        pos, vel, _ = sine_arc(n=100, scatter=0.02)
        # jump_cap far below inter-point spacing -> disconnected graph
        with pytest.raises(ValueError, match=r"disconnected|connected"):
            pcf.order(
                pos,
                vel,
                pcf.orderers.MSTOrderer(k=8, jump_cap=1e-6, on_disconnected="raise"),
            )

    def test_largest_orders_bigger_component(self):
        """Largest orders bigger component."""
        pos, vel = _two_clusters(n_a=80, n_b=30)
        res = pcf.order(
            pos,
            vel,
            pcf.orderers.MSTOrderer(k=5, jump_cap=0.5, on_disconnected="largest"),
        )
        assert int((res.indices >= 0).sum()) == 80  # bigger cluster ordered
        assert int((res.indices < 0).sum()) == 30  # smaller left unvisited

    def test_warn_on_disconnected(self):
        """Warn on disconnected."""
        pos, vel = _two_clusters()
        with pytest.warns(UserWarning, match="disconnected"):
            pcf.order(
                pos,
                vel,
                pcf.orderers.MSTOrderer(k=5, jump_cap=0.5, on_disconnected="warn"),
            )

    @pytest.mark.parametrize("entry", ["method", "pcf.order", "chain"])
    def test_warning_points_at_the_caller(self, entry):
        """The warning names the user's line, whichever entry point they used."""
        pos, vel = _two_clusters()
        mst = pcf.orderers.MSTOrderer(k=5, jump_cap=0.5, on_disconnected="warn")
        calls = {
            "method": lambda: pcf.order(pos, vel, mst),
            "pcf.order": lambda: pcf.order(pos, vel, mst),
            "chain": lambda: pcf.order(pos, vel, mst | mst),
        }
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            calls[entry]()
        hits = [w for w in record if "disconnected" in str(w.message)]
        assert hits
        assert {w.filename for w in hits} == {__file__}

    def test_connect_orders_every_component_without_warning(self):
        """``"connect"`` bridges the pieces: nothing is dropped, nothing warns."""
        pos, vel = _two_clusters(n_a=80, n_b=30)
        res = pcf.order(
            pos,
            vel,
            pcf.orderers.MSTOrderer(k=5, jump_cap=0.5, on_disconnected="connect"),
        )  # `filterwarnings = error`: a warning would fail this
        assert int(res.n_visited) == 110
        x = np.asarray(pos["x"])[np.asarray(res.ordering)]
        # Tip to tip across the gap: one cluster, then the other, monotonically.
        assert np.all(np.diff(x) >= 0) or np.all(np.diff(x) <= 0)

    def test_connect_handles_many_components(self):
        """Several pieces, found and joined over more than one bridging round."""
        centers = np.array([0.0, 50.0, 120.0, 130.0, 400.0])
        x = np.concatenate([np.linspace(c, c + 1.0, 20) for c in centers])
        pos = {"x": jnp.asarray(x), "y": jnp.zeros(x.size)}
        vel = {"x": jnp.ones(x.size), "y": jnp.zeros(x.size)}
        res = pcf.order(
            pos,
            vel,
            pcf.orderers.MSTOrderer(k=5, jump_cap=2.0, on_disconnected="connect"),
        )
        assert int(res.n_visited) == x.size
        xs = x[np.asarray(res.ordering)]
        assert np.all(np.diff(xs) >= 0) or np.all(np.diff(xs) <= 0)

    def test_connect_is_a_no_op_on_a_connected_graph(self, sine_arc):
        """With nothing to bridge, ``"connect"`` gives the ``"raise"`` answer."""
        pos, vel, _ = sine_arc(n=100, scatter=0.02)
        kw: _MSTKwargs = {"k": 8, "jump_cap": 2.0}
        a = pcf.order(
            pos, vel, pcf.orderers.MSTOrderer(**kw, on_disconnected="connect")
        )
        b = pcf.order(pos, vel, pcf.orderers.MSTOrderer(**kw, on_disconnected="raise"))
        assert jnp.array_equal(a.indices, b.indices)

    def test_connect_ignores_jump_cap_for_the_bridge_only(self):
        """The bridge may be longer than ``jump_cap``; ordinary edges may not."""
        pos, vel = _two_clusters(n_a=80, n_b=30)  # the gap is ~99, jump_cap is 0.5
        res = pcf.order(
            pos,
            vel,
            pcf.orderers.MSTOrderer(k=5, jump_cap=0.5, on_disconnected="connect"),
        )
        assert int(res.n_visited) == 110

    def test_disconnected_message_does_not_blame_an_infinite_jump_cap(self):
        """``jump_cap=inf`` cannot be "too small": the message must not say so."""
        pos, vel = _two_clusters(n_a=80, n_b=30)
        with pytest.raises(ValueError, match="disconnected") as exc:
            pcf.order(
                pos,
                vel,
                pcf.orderers.MSTOrderer(
                    k=5, jump_cap=float("inf"), on_disconnected="raise"
                ),
            )
        msg = str(exc.value)
        assert "jump_cap=inf" not in msg
        assert "connect" in msg  # names the way out

    def test_unknown_on_disconnected_raises(self):
        """An unknown policy is rejected at construction, not treated as 'largest'."""
        with pytest.raises(ValueError, match="on_disconnected"):
            pcf.orderers.MSTOrderer(on_disconnected="nonsense")  # type: ignore[arg-type]  # deliberately invalid


def _arc_with_interlopers(n_arc=200, n_out=15, seed=0):
    """Build a noisy open arc plus interlopers scattered across its footprint.

    Returns ``(pos, vel, is_outlier)`` with the interlopers appended after the
    arc points, each carrying a velocity uncorrelated with the arc.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n_arc)
    x = 10.0 * t + rng.normal(0.0, 0.02, n_arc)
    y = np.sin(3.0 * t) + rng.normal(0.0, 0.02, n_arc)
    xi = rng.uniform(x.min(), x.max(), n_out)
    yi = rng.uniform(y.min() - 3.0, y.max() + 3.0, n_out)
    pos = {"x": jnp.asarray(np.r_[x, xi]), "y": jnp.asarray(np.r_[y, yi])}
    vel = {
        "x": jnp.asarray(np.r_[np.ones(n_arc), rng.normal(0.0, 1.0, n_out)]),
        "y": jnp.asarray(np.r_[3.0 * np.cos(3.0 * t), rng.normal(0.0, 1.0, n_out)]),
    }
    is_outlier = np.r_[np.zeros(n_arc, bool), np.ones(n_out, bool)]
    return pos, vel, is_outlier


_CLIP_PATHS = ["scipy", "jax-eager", "jax-jit"]


def _order_on(path, pos, vel, **kw):
    """Order on the host (SciPy), the eager JAX stage, or the JAX stage under jit."""
    nb = pcf.neighbors.SciPy() if path == "scipy" else pcf.neighbors.BucketKDTree()
    orderer = pcf.orderers.MSTOrderer(neighbors=nb, **kw)
    return (
        jax.jit(lambda p, v: pcf.order(p, v, orderer))(pos, vel)
        if path == "jax-jit"
        else pcf.order(pos, vel, orderer)
    )


def _bridged_by_interloper(n_a=100, n_b=300):
    """Two segments, 2 apart, whose only short link is one interloper midway.

    The MST routes the gap through the interloper (two edges of 1 beat one of
    2), so clipping it -- correctly, as an outlier -- splits the survivors in
    two. Segment ``a`` holds the lowest indices.
    """
    rng = np.random.default_rng(3)
    xa = np.linspace(0.0, 5.0, n_a)
    xb = np.linspace(7.0, 22.0, n_b)
    x = np.r_[xa, xb, 6.0]
    y = np.r_[rng.normal(0, 0.01, n_a + n_b), 0.0]
    n = x.size
    pos = {"x": jnp.asarray(x, jnp.float32), "y": jnp.asarray(y, jnp.float32)}
    vel = {"x": jnp.ones(n), "y": jnp.zeros(n)}
    return pos, vel


def _gapped_with_interlopers(seed=1, n=420):
    """Make an S-stream with a gap and 4% uniform interlopers (issue #223)."""
    rng = np.random.default_rng(seed)
    t = np.sort(np.r_[rng.uniform(0, 0.45, n // 2), rng.uniform(0.55, 1, n - n // 2)])
    x = 20 * t + rng.normal(0, 0.2, n)
    y = 3 * np.sin(2 * np.pi * t) + rng.normal(0, 0.2, n)
    vx, vy = np.full(n, 20.0), 6 * np.pi * np.cos(2 * np.pi * t)
    m = int(0.04 * n)
    out = rng.choice(n, m, replace=False)
    x[out], y[out] = rng.uniform(-1, 21, m), rng.uniform(-6, 6, m)
    vx[out], vy[out] = rng.normal(size=(2, m))
    pos = {"x": jnp.asarray(x, jnp.float32), "y": jnp.asarray(y, jnp.float32)}
    vel = {"x": jnp.asarray(vx, jnp.float32), "y": jnp.asarray(vy, jnp.float32)}
    return pos, vel, out


class TestMSTEdgeClip:
    """Optional sigma-clipping of MST edge lengths (``edge_clip_sigma``)."""

    def test_none_is_a_noop(self):
        """``edge_clip_sigma=None`` (default) leaves every point visited."""
        pos, vel, _ = _arc_with_interlopers()
        res = pcf.order(pos, vel, pcf.orderers.MSTOrderer(k=10, jump_cap=20.0))
        assert int(res.n_skipped) == 0

    def test_rejects_interlopers_keeps_stream(self):
        """Clipping rejects the scattered interlopers, keeps the arc."""
        pos, vel, is_outlier = _arc_with_interlopers(n_arc=200, n_out=15)
        res = pcf.order(
            pos, vel, pcf.orderers.MSTOrderer(k=10, jump_cap=20.0, edge_clip_sigma=3.0)
        )
        rejected = np.asarray(res.indices)
        visited = {int(i) for i in rejected if i >= 0}
        rej = set(range(is_outlier.size)) - visited
        n_out_rej = sum(is_outlier[i] for i in rej)
        n_in_rej = sum(1 for i in rej if not is_outlier[i])
        assert n_out_rej >= 0.6 * int(is_outlier.sum())  # most interlopers gone
        assert n_in_rej <= 0.05 * int((~is_outlier).sum())  # few genuine cut

    def test_clean_stream_not_clipped(self, sine_arc):
        """A clean arc with no interlopers loses no genuine points."""
        pos, vel, _t = sine_arc(n=200, scatter=0.02)
        res = pcf.order(
            pos, vel, pcf.orderers.MSTOrderer(k=10, jump_cap=20.0, edge_clip_sigma=3.0)
        )
        assert int(res.n_skipped) == 0

    @pytest.mark.parametrize("path", _CLIP_PATHS)
    def test_connect_rebridges_after_clipping(self, path):
        """Clipping an interloper the tree ran through keeps the stream whole.

        Regression for #223: with ``connect``, the tree bridged the gap through
        interlopers; clipping them split the survivors in two, and the
        backbone covered one half only (the other ordered almost at random).
        """
        pos, vel, out = _gapped_with_interlopers()
        x = np.asarray(pos["x"])
        res = _order_on(
            path,
            pos,
            vel,
            k=10,
            jump_cap=float("inf"),
            orient_by_velocity=True,
            on_disconnected="connect",
            edge_clip_sigma=3.0,
        )
        bx = np.asarray(res.backbone["x"])[: int(res.backbone_size)]
        assert bx.min() < 1.0  # the backbone spans both halves of the gap
        assert bx.max() > 19.0
        idx = np.asarray(res.indices)
        idx = idx[idx >= 0]
        stream = idx[~np.isin(idx, out)]
        assert np.all(np.diff(x[stream]) > -1.0)  # ordered along the stream

    @pytest.mark.parametrize("path", _CLIP_PATHS)
    def test_clipped_cut_vertex_keeps_largest_piece(self, path):
        """Without ``connect``, a split left by clipping keeps the largest piece."""
        pos, vel = _bridged_by_interloper(n_a=100, n_b=300)
        res = _order_on(path, pos, vel, k=5, jump_cap=float("inf"), edge_clip_sigma=3.0)
        idx = np.asarray(res.indices)
        visited = idx[idx >= 0]
        np.testing.assert_array_equal(np.sort(visited), np.arange(100, 400))

    @pytest.mark.parametrize("path", _CLIP_PATHS)
    def test_clipped_cut_vertex_rebridged_with_connect(self, path):
        """With ``connect``, both pieces survive and are bridged directly."""
        pos, vel = _bridged_by_interloper(n_a=100, n_b=300)
        res = _order_on(
            path,
            pos,
            vel,
            k=5,
            jump_cap=float("inf"),
            edge_clip_sigma=3.0,
            on_disconnected="connect",
        )
        idx = np.asarray(res.indices)
        visited = idx[idx >= 0]
        # Everything but the interloper (index 400), in one monotone sweep.
        np.testing.assert_array_equal(np.sort(visited), np.arange(400))
        steps = np.sign(np.diff(np.asarray(pos["x"])[visited]))
        assert np.all(steps == steps[0])

    @pytest.mark.parametrize(
        ("n_body", "n_pairs", "visited"),
        [(400, 300, 1000), (600, 200, 600)],
        ids=["60%-small-kept", "40%-small-clipped"],
    )
    def test_reject_fraction_is_one_half(self, n_body, n_pairs, visited):
        """Small pieces holding over half the points are kept; under half, clipped."""
        gaps = np.r_[np.ones(n_body - 1), 10.0, np.tile([1.0, 10.0], n_pairs)[:-1]]
        x = np.concatenate([[0.0], np.cumsum(gaps)])
        res = pcf.order(
            {"x": jnp.asarray(x), "y": jnp.zeros(x.size)},
            {"x": jnp.ones(x.size), "y": jnp.zeros(x.size)},
            pcf.orderers.MSTOrderer(k=4, jump_cap=1e9, edge_clip_sigma=0.1),
        )
        assert int(res.n_visited) == visited

    @pytest.mark.parametrize("extra", [0, 7], ids=["pairs", "pairs+7"])
    def test_fragmenting_cuts_keep_everything(self, extra):
        """Cuts that shatter the stream stop clipping instead of emptying it.

        Gaps alternate 1 and 10, so a tight clip cuts every long edge and leaves
        300 pairs, each under 1% of the points: there is no main body. With
        ``extra`` points in one more run, that run is not "small", but rejecting
        everything else would still discard most of the stream.
        """
        gaps = np.tile([1.0, 10.0], 300)
        if extra:
            gaps = np.r_[gaps, np.ones(extra - 1), 10.0]
        x = np.concatenate([[0.0], np.cumsum(gaps)])
        pos = {"x": jnp.asarray(x), "y": jnp.zeros(x.size)}
        vel = {"x": jnp.ones(x.size), "y": jnp.zeros(x.size)}
        res = pcf.order(
            pos, vel, pcf.orderers.MSTOrderer(k=4, jump_cap=1e9, edge_clip_sigma=0.1)
        )
        assert int(res.n_visited) == x.size

    def test_composes_with_velocity_weight(self):
        """Clipping uses spatial length, so it still works with velocity weights."""
        pos, vel, is_outlier = _arc_with_interlopers(n_arc=200, n_out=15)
        res = pcf.order(
            pos,
            vel,
            pcf.orderers.MSTOrderer(
                k=10, jump_cap=20.0, velocity_weight=1.0, edge_clip_sigma=3.0
            ),
        )
        visited = {int(i) for i in np.asarray(res.indices) if i >= 0}
        rej = set(range(is_outlier.size)) - visited
        assert sum(is_outlier[i] for i in rej) >= 0.6 * int(is_outlier.sum())

    @pytest.mark.parametrize("dup", [False, True], ids=["plain", "duplicates"])
    @pytest.mark.parametrize("subset", [False, True], ids=["all", "subset"])
    def test_matches_reference_loop(self, dup, subset):
        """The mask-based clip keeps exactly the nodes the per-slice loop kept."""
        from scipy.sparse import csr_matrix  # noqa: PLC0415
        from scipy.sparse.csgraph import (  # noqa: PLC0415
            connected_components,
            minimum_spanning_tree,
        )
        from scipy.spatial import cKDTree  # noqa: PLC0415

        from phasecurvefit._src.orderers import mst  # noqa: PLC0415

        def reference(tree, P, nodes, *, sigma, max_iters):
            log_floor = np.log(mst._EDGE_CLIP_MIN_RATIO)
            current = nodes
            for _ in range(max_iters):
                sub = tree[current][:, current].tocoo()
                upper = sub.row < sub.col
                ei, ej = sub.row[upper], sub.col[upper]
                length = np.linalg.norm(P[current[ei]] - P[current[ej]], axis=1)
                pos = length > 0.0
                if not pos.any():
                    break
                loglen = np.log(length[pos])
                med = float(np.median(loglen))
                scale = 1.4826 * float(np.median(np.abs(loglen - med)))
                cut = np.zeros_like(pos)
                cut[pos] = loglen > med + max(sigma * scale, log_floor)
                if not cut.any():
                    break
                m = current.size
                keep = ~cut
                g = csr_matrix(
                    (np.ones(int(keep.sum())), (ei[keep], ej[keep])), shape=(m, m)
                )
                _, labels = connected_components(g.maximum(g.T), directed=False)
                sizes = np.bincount(labels)
                size_min = max(2, int(np.ceil(mst._EDGE_CLIP_SMALL_FRAC * m)))
                small = np.isin(labels, np.flatnonzero(sizes < size_min))
                if not small.any():
                    break
                current = current[~small]
            return current

        pos, _, _ = _arc_with_interlopers(n_arc=400, n_out=30)
        P = np.stack([np.asarray(pos[c]) for c in sorted(pos)], axis=1)
        if dup:
            P = np.r_[P, P[::3]]
        d, i = cKDTree(P).query(P, k=11)
        # Self by index, as MSTOrderer does: with duplicates cKDTree may list a
        # coincident copy before the point itself.
        not_self = i != np.arange(len(P))[:, None]
        rows = np.nonzero(not_self)[0]
        w = np.maximum(d[not_self], np.finfo(d.dtype).tiny)
        tree = minimum_spanning_tree(
            csr_matrix((w, (rows, i[not_self])), shape=(len(P),) * 2)
        )
        tree = tree + tree.T
        nodes = np.arange(len(P))
        if subset:
            nodes = nodes[np.asarray(P[:, 0]) > 2.0]
        for sigma in (1.5, 3.0):
            got = mst._sigma_clip_edges(tree, P, nodes, sigma=sigma, max_iters=5)
            want = reference(tree, P, nodes, sigma=sigma, max_iters=5)
            np.testing.assert_array_equal(got, want)
            assert got.size < nodes.size  # the comparison exercised a real clip

    def test_invalid_sigma_raises(self):
        """A non-positive ``edge_clip_sigma`` is rejected at construction."""
        with pytest.raises(ValueError, match="edge_clip_sigma"):
            pcf.orderers.MSTOrderer(edge_clip_sigma=0.0)

    def test_invalid_max_iters_raises(self):
        """``edge_clip_max_iters < 1`` is rejected at construction."""
        with pytest.raises(ValueError, match="edge_clip_max_iters"):
            pcf.orderers.MSTOrderer(edge_clip_sigma=3.0, edge_clip_max_iters=0)


class TestMSTJaxTraceability:
    """``order()`` stays traceable under jit/vmap/grad.

    The graph stage runs in pure JAX on stop-gradiented inputs, returning only
    indices; backbone coordinates are gathered from positions/velocities in
    ordinary JAX, so gradient flows through them like any other data-dependent
    gather. See the module docstring.
    """

    def test_jit(self, sine_arc):
        """``order()`` composed with interpolation runs under ``jax.jit``."""
        pos, vel, _t = sine_arc(n=60, scatter=0.02)
        orderer = pcf.orderers.MSTOrderer(k=8, jump_cap=2.0)

        @jax.jit
        def run(pos, vel):
            return pcf.order(pos, vel, orderer)(jnp.linspace(-1.0, 1.0, 5))

        eager = pcf.order(pos, vel, orderer)(jnp.linspace(-1.0, 1.0, 5))
        jitted = run(pos, vel)
        assert jnp.allclose(jitted["x"], eager["x"])
        assert jnp.allclose(jitted["y"], eager["y"])

    def test_vmap(self, sine_arc):
        """``order()`` runs one host call per batch element under ``jax.vmap``."""
        pos, vel, _t = sine_arc(n=60, scatter=0.02)
        orderer = pcf.orderers.MSTOrderer(k=8, jump_cap=2.0)
        pos_batch = {k: jnp.stack([v, v]) for k, v in pos.items()}
        vel_batch = {k: jnp.stack([v, v]) for k, v in vel.items()}

        def single(p, v):
            return pcf.order(p, v, orderer)(jnp.array(0.0))

        out = jax.vmap(single)(pos_batch, vel_batch)
        assert out["x"].shape == (2,)
        assert jnp.all(jnp.isfinite(out["x"]))

    def test_grad_through_backbone_gather_is_nonzero(self, sine_arc):
        """Backbone coordinates are a gather of positions, so gradient flows.

        ``Cb = P[backbone_nodes]`` is a literal gather, so -- away from the
        measure-zero set of configurations where the selected nodes themselves
        would change -- its true derivative is the ordinary gather Jacobian,
        not zero (unlike the discrete ``indices``/``backbone_size``, which
        stay gradient-free; see ``test_grad_of_indices_is_zero``).
        """
        pos, vel, _t = sine_arc(n=60, scatter=0.02)

        def loss(x):
            res = pcf.order(
                {"x": x, "y": pos["y"]}, vel, pcf.orderers.MSTOrderer(k=8, jump_cap=2.0)
            )
            return jnp.sum(res(jnp.array(0.3))["x"] ** 2)

        assert jnp.any(jax.grad(loss)(pos["x"]) != 0.0)

    def test_jit_does_not_crash_the_process_on_unlucky_knn_shapes(self):
        """Regression input for a past segfault, not just a failing assertion.

        When the graph stage ran on the host through ``jax.pure_callback``,
        this exact input crashed the whole process (scipy's ``cKDTree`` on the
        callback's dispatch thread). The graph stage is pure JAX now; the input
        stays as a jit + edge-clip regression case.
        """
        xs = jnp.concat([jnp.linspace(0.0, 9.0, 40), jnp.array([30.0])])
        ys = jnp.concat([jnp.zeros(40), jnp.array([30.0])])
        vel = {"x": jnp.ones(41), "y": jnp.zeros(41)}
        clipper = pcf.orderers.MSTOrderer(k=10, jump_cap=50.0, edge_clip_sigma=3.0)

        @jax.jit
        def run(pos, vel):
            return pcf.order(pos, vel, clipper).indices

        out = run({"x": xs, "y": ys}, vel)
        assert int((out >= 0).sum()) == 40  # the lone interloper still rejected

    def test_grad_of_indices_is_zero(self, sine_arc):
        """The discrete ordering/backbone_size have no gradient (backbone coords do)."""
        pos, vel, _t = sine_arc(n=60, scatter=0.02)

        def loss(x):
            res = pcf.order(
                {"x": x, "y": pos["y"]}, vel, pcf.orderers.MSTOrderer(k=8, jump_cap=2.0)
            )
            assert res.backbone_size is not None
            # indices/backbone_size are int32; grad needs a float cotangent
            # target, so combine them into one float loss to check both.
            return jnp.sum(res.indices.astype(jnp.float32)) + res.backbone_size.astype(
                jnp.float32
            )

        assert jnp.all(jax.grad(loss)(pos["x"]) == 0.0)

    def test_grad_through_direct_positions_is_nonzero(self, sine_arc):
        """A loss on the untouched ``positions`` passthrough still differentiates."""
        pos, vel, _t = sine_arc(n=60, scatter=0.02)

        def loss(x):
            res = pcf.order(
                {"x": x, "y": pos["y"]}, vel, pcf.orderers.MSTOrderer(k=8, jump_cap=2.0)
            )
            return jnp.sum(res.positions["x"] ** 2)

        assert jnp.any(jax.grad(loss)(pos["x"]) != 0.0)

    def test_grad_wrt_velocity_only_is_traced(self, sine_arc):
        """Positions concrete, velocities traced: still takes the traced path.

        The two are independent tracer checks (``P`` and ``V``), so this covers
        the case the ``positions``-only grad test above does not: ``V`` traced
        while ``P`` stays a plain, concrete array.
        """
        pos, vel, _t = sine_arc(n=60, scatter=0.02)

        def loss(vx):
            res = pcf.order(
                pos,
                {"x": vx, "y": vel["y"]},
                pcf.orderers.MSTOrderer(k=8, jump_cap=2.0),
            )
            return jnp.sum(res(jnp.array(0.3))["x"] ** 2)

        assert jnp.all(jax.grad(loss)(vel["x"]) == 0.0)


def _with_copies(pos, vel, idx, n_copies):
    """Append ``n_copies`` exact copies of the points at ``idx`` (repeat obs)."""
    rep = np.repeat(np.atleast_1d(idx), n_copies)
    pos = {k: jnp.concat([v, v[rep]]) for k, v in pos.items()}
    vel = {k: jnp.concat([v, v[rep]]) for k, v in vel.items()}
    return pos, vel


class TestMSTDuplicates:
    """Coincident points (zero-length edges) must stay in the graph."""

    def test_clump_larger_than_k_stays_connected(self, sine_arc):
        """More copies than ``k``: the clump's kNN edges are all zero-length."""
        pos, vel, _ = sine_arc(n=100, scatter=0.02)
        pos, vel = _with_copies(pos, vel, 50, n_copies=10)
        res = pcf.order(pos, vel, pcf.orderers.MSTOrderer(k=8, jump_cap=20.0))
        assert int(res.n_skipped) == 0

    def test_edge_clip_with_duplicates(self):
        """Zero-length edges neither poison the clip statistic nor get cut."""
        pos, vel, is_outlier = _arc_with_interlopers(n_arc=200, n_out=15)
        pos, vel = _with_copies(pos, vel, np.arange(0, 200, 2), n_copies=1)
        is_outlier = np.r_[is_outlier, np.zeros(100, bool)]
        res = pcf.order(
            pos, vel, pcf.orderers.MSTOrderer(k=10, jump_cap=20.0, edge_clip_sigma=3.0)
        )
        visited = {int(i) for i in np.asarray(res.indices) if i >= 0}
        rej = set(range(is_outlier.size)) - visited
        assert sum(is_outlier[i] for i in rej) >= 0.6 * int(is_outlier.sum())
        assert sum(1 for i in rej if not is_outlier[i]) <= 0.05 * 300

    def test_edge_clip_all_coincident(self):
        """Only zero-length edges: nothing to clip, every point kept."""
        pos = {"x": jnp.ones(12), "y": jnp.zeros(12)}
        vel = {"x": jnp.ones(12), "y": jnp.zeros(12)}
        res = pcf.order(pos, vel, pcf.orderers.MSTOrderer(k=4, edge_clip_sigma=3.0))
        assert int(res.n_skipped) == 0


def _cases():
    """Return reference configs: (name, positions, velocities, MSTOrderer kwargs)."""
    rng = np.random.default_rng(11)

    def stream(n, interlopers=0.0, dup=0):
        t = np.linspace(0, 1, n)
        p = np.c_[10 * t, np.sin(3 * t), 0.3 * np.cos(2 * t)] + rng.normal(
            0, 0.02, (n, 3)
        )
        v = np.c_[np.ones(n), 3 * np.cos(3 * t), -0.6 * np.sin(2 * t)]
        m = int(interlopers * n)
        if m:
            i = rng.choice(n, m, replace=False)
            pad = np.array([0.0, 3.0, 3.0])
            p[i] = rng.uniform(p.min(0) - pad, p.max(0) + pad, (m, 3))
            v[i] = rng.normal(size=(m, 3))
        if dup:
            src = rng.choice(n, dup // 25, replace=False)
            p = np.r_[p, np.repeat(p[src], 25, axis=0)]
            v = np.r_[v, np.repeat(v[src], 25, axis=0)]
        perm = rng.permutation(len(p))
        return p[perm].astype(np.float32), v[perm].astype(np.float32)

    def loop(n):
        a = np.linspace(0, 2 * np.pi * 0.95, n)
        p = np.c_[np.cos(a), np.sin(a), 0 * a] + rng.normal(0, 0.01, (n, 3))
        v = np.c_[-np.sin(a), np.cos(a), 0 * a]
        perm = rng.permutation(n)
        return p[perm].astype(np.float32), v[perm].astype(np.float32)

    two = stream(1500)
    two[0][:500, 0] += 50.0
    return [
        ("stream", *stream(1500), {"jump_cap": 2.0}),
        ("clip", *stream(1500, 0.01), {"jump_cap": 50.0, "edge_clip_sigma": 3.0}),
        ("dup", *stream(1500, dup=250), {"jump_cap": 2.0}),
        (
            "loop_vw",
            *loop(1000),
            {"jump_cap": 0.5, "velocity_weight": 1.0, "orient_by_velocity": True},
        ),
        (
            "loop_sever",
            *loop(1000),
            {"jump_cap": 0.5, "sever_cos_threshold": 0.0, "on_disconnected": "largest"},
        ),
        ("connect", *two, {"jump_cap": 2.0, "on_disconnected": "connect"}),
    ]


def _as_dicts(p, v):
    comps = "xyz"[: p.shape[1]]
    return (
        {c: jnp.asarray(p[:, i]) for i, c in enumerate(comps)},
        {c: jnp.asarray(v[:, i]) for i, c in enumerate(comps)},
    )


def _distinct_backbone(result):
    """Backbone coordinates (valid prefix) with consecutive repeats collapsed."""
    n = int(result.backbone_size)
    bb = np.stack([np.asarray(c)[:n] for c in result.backbone.values()], axis=1)
    return bb[np.r_[True, np.any(np.diff(bb, axis=0) != 0, axis=1)]]


_JAX_BACKENDS = [
    pytest.param(pcf.neighbors.BucketKDTree, id="bucket"),
    pytest.param(pcf.neighbors.BruteForce, id="brute"),
    pytest.param(
        pcf.neighbors.JaxKD,
        id="jaxkd",
        marks=pytest.mark.skipif(
            not OptDeps.JAXKD.installed, reason="jaxkd not installed"
        ),
    ),
]


class TestMSTBackends:
    """``MSTOrderer(neighbors=...)``: every backend gives the scipy result."""

    def test_integer_positions(self):
        """Integer positions work with the kd-tree backend and match scipy."""
        pos = {"x": jnp.arange(40), "y": jnp.arange(40) // 3}
        vel = {"x": jnp.ones(40), "y": jnp.ones(40)}
        want = pcf.order(
            pos,
            vel,
            pcf.orderers.MSTOrderer(k=5, jump_cap=3, neighbors=pcf.neighbors.SciPy()),
        )
        got = pcf.order(
            pos,
            vel,
            pcf.orderers.MSTOrderer(
                k=5, jump_cap=3, neighbors=pcf.neighbors.BucketKDTree()
            ),
        )
        np.testing.assert_array_equal(np.asarray(got.indices), np.asarray(want.indices))

    @pytest.mark.parametrize(
        "make",
        [
            pytest.param(pcf.neighbors.BucketKDTree, id="bucket"),
            pytest.param(pcf.neighbors.BruteForce, id="brute"),
            pytest.param(
                pcf.neighbors.JaxKD,
                id="jaxkd",
                marks=pytest.mark.skipif(
                    not OptDeps.JAXKD.installed,
                    reason="jaxkd not installed",
                ),
            ),
        ],
    )
    @pytest.mark.parametrize("case", _cases(), ids=lambda c: c[0])
    def test_matches_scipy(self, case, make):
        """Same ordering and backbone as the scipy backend on reference configs."""
        backend = make()
        _, p, v, kw = case
        pos, vel = _as_dicts(p, v)
        want = pcf.order(
            pos,
            vel,
            pcf.orderers.MSTOrderer(k=10, neighbors=pcf.neighbors.SciPy(), **kw),
        )
        got = pcf.order(
            pos, vel, pcf.orderers.MSTOrderer(k=10, neighbors=backend, **kw)
        )
        np.testing.assert_array_equal(np.asarray(got.indices), np.asarray(want.indices))
        if case[0] == "dup":
            # Coincident points tie in distance, so backends may thread the MST
            # through a clump in a different order; compare the backbone with
            # consecutive repeats collapsed.
            np.testing.assert_array_equal(
                _distinct_backbone(got), _distinct_backbone(want)
            )
            return
        assert got.backbone_size is not None
        assert want.backbone_size is not None
        assert got.backbone is not None
        assert want.backbone is not None
        assert int(got.backbone_size) == int(want.backbone_size)
        np.testing.assert_array_equal(
            np.asarray(got.backbone["x"]), np.asarray(want.backbone["x"])
        )

    def test_default_picks_scipy_eager_and_kdtree_traced(self, sine_arc):
        """``neighbors=None``: SciPy for concrete inputs, the kd-tree when traced."""
        assert pcf.orderers.MSTOrderer().neighbors is None
        pos, vel, _ = sine_arc(n=200, scatter=0.02)
        kw: _MSTKwargs = {"k": 10, "jump_cap": 2.0}
        auto = pcf.orderers.MSTOrderer(**kw)
        scipy = pcf.orderers.MSTOrderer(neighbors=pcf.neighbors.SciPy(), **kw)
        bucket = pcf.orderers.MSTOrderer(neighbors=pcf.neighbors.BucketKDTree(), **kw)
        np.testing.assert_array_equal(
            np.asarray(pcf.order(pos, vel, auto).indices),
            np.asarray(pcf.order(pos, vel, scipy).indices),
        )
        jitted = jax.jit(lambda p, v: pcf.order(p, v, auto).indices)(pos, vel)
        want = jax.jit(lambda p, v: pcf.order(p, v, bucket).indices)(pos, vel)
        np.testing.assert_array_equal(np.asarray(jitted), np.asarray(want))

    def test_custom_backend_takes_the_generic_path(self, sine_arc):
        """A new ``AbstractNeighborSearch`` needs no change to ``MSTOrderer``.

        The graph and ordering stages are dispatched on the backend type: a
        subclass with no method of its own falls through to the generic JAX
        path, eager and under ``jit``.
        """

        class Wrapped(pcf.neighbors.AbstractNeighborSearch):
            def knn(self, points, /, k, *, queries=None):
                return pcf.neighbors.BruteForce().knn(points, k, queries=queries)

        pos, vel, _ = sine_arc(n=120, scatter=0.02)
        kw: _MSTKwargs = {"k": 8, "jump_cap": 2.0, "velocity_weight": 1.0}
        custom = pcf.orderers.MSTOrderer(neighbors=Wrapped(), **kw)
        brute = pcf.orderers.MSTOrderer(neighbors=pcf.neighbors.BruteForce(), **kw)
        np.testing.assert_array_equal(
            np.asarray(pcf.order(pos, vel, custom).indices),
            np.asarray(pcf.order(pos, vel, brute).indices),
        )
        got = jax.jit(lambda p, v: pcf.order(p, v, custom).indices)(pos, vel)
        want = jax.jit(lambda p, v: pcf.order(p, v, brute).indices)(pos, vel)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

    def test_scipy_raises_under_jit(self, sine_arc):
        """The scipy backend is eager-only, with a pointer to BucketKDTree."""
        pos, vel, _ = sine_arc(n=60, scatter=0.02)
        orderer = pcf.orderers.MSTOrderer(
            k=8, jump_cap=2.0, neighbors=pcf.neighbors.SciPy()
        )
        with pytest.raises(TypeError, match="BucketKDTree"):
            jax.jit(lambda p, v: pcf.order(p, v, orderer).indices)(pos, vel)

    def test_scipy_raises_under_grad_wrt_velocities(self, sine_arc):
        """Grad w.r.t. velocities alone (positions concrete) also raises TypeError."""
        pos, vel, _ = sine_arc(n=60, scatter=0.02)
        orderer = pcf.orderers.MSTOrderer(
            k=8, jump_cap=2.0, neighbors=pcf.neighbors.SciPy()
        )

        def loss(vx):
            backbone = pcf.order(pos, {**vel, "x": vx}, orderer).backbone
            assert backbone is not None
            return jnp.sum(backbone["x"])

        with pytest.raises(TypeError, match="BucketKDTree"):
            jax.grad(loss)(vel["x"])

    @pytest.mark.parametrize("bad", ["scipy", pcf.neighbors.SciPy])
    def test_bad_neighbors_rejected_at_construction(self, bad):
        """A string or a class (not an instance) fails at construction."""
        with pytest.raises(TypeError, match="neighbors must be"):
            pcf.orderers.MSTOrderer(neighbors=bad)

    def test_grid_ties_jit_matches_eager(self):
        """Equidistant neighbours (a grid) give the same ordering eager and jit."""
        g = np.stack(np.meshgrid(np.arange(7.0), np.arange(5.0)), -1).reshape(-1, 2)
        pos = {"x": jnp.asarray(g[:, 0], jnp.float32), "y": jnp.asarray(g[:, 1])}
        vel = {"x": jnp.ones(35), "y": jnp.zeros(35)}
        orderer = pcf.orderers.MSTOrderer(
            k=3,
            jump_cap=1e9,
            on_disconnected="largest",
            neighbors=pcf.neighbors.BucketKDTree(),
        )
        eager = pcf.order(pos, vel, orderer).indices
        jitted = jax.jit(lambda p, v: pcf.order(p, v, orderer).indices)(pos, vel)
        np.testing.assert_array_equal(np.asarray(jitted), np.asarray(eager))

    def test_large_k_kdtree_backend(self, sine_arc):
        """k=50 on the kd-tree backend compiles in reasonable time (was a hang)."""
        pos, vel, _ = sine_arc(n=200, scatter=0.02)
        result = pcf.order(
            pos,
            vel,
            pcf.orderers.MSTOrderer(
                k=50, jump_cap=2.0, neighbors=pcf.neighbors.BucketKDTree()
            ),
        )
        assert int(result.n_visited) == 200

    def test_workers_moved_to_scipy_backend(self):
        """``MSTOrderer(workers=...)`` is gone; the thread count is on SciPy."""
        with pytest.raises(TypeError, match="workers"):
            pcf.orderers.MSTOrderer(workers=4)
        orderer = pcf.orderers.MSTOrderer(neighbors=pcf.neighbors.SciPy(workers=2))
        assert isinstance(orderer.neighbors, pcf.neighbors.SciPy)
        assert orderer.neighbors.workers == 2

    @pytest.mark.parametrize("make", _JAX_BACKENDS)
    def test_jit_matches_eager(self, sine_arc, make):
        """Every JAX backend traces, and jit equals eager."""
        pos, vel, _ = sine_arc(n=200, scatter=0.02)
        orderer = pcf.orderers.MSTOrderer(k=10, jump_cap=2.0, neighbors=make())
        eager = pcf.order(pos, vel, orderer).indices
        jitted = jax.jit(lambda p, v: pcf.order(p, v, orderer).indices)(pos, vel)
        np.testing.assert_array_equal(np.asarray(jitted), np.asarray(eager))

    @pytest.mark.parametrize("n", [0, 1, 2, 3, 9])
    def test_tiny_inputs_match_scipy(self, n):
        """Review Focus 3: tiny n (and n <= k) match the scipy backend."""
        rng = np.random.default_rng(n)
        pos, vel = _as_dicts(
            rng.normal(size=(n, 3)).astype(np.float32),
            rng.normal(size=(n, 3)).astype(np.float32),
        )
        kw: _MSTKwargs = {"k": 10, "jump_cap": 100.0}
        want = pcf.order(
            pos, vel, pcf.orderers.MSTOrderer(neighbors=pcf.neighbors.SciPy(), **kw)
        )
        got = pcf.order(
            pos,
            vel,
            pcf.orderers.MSTOrderer(neighbors=pcf.neighbors.BucketKDTree(), **kw),
        )
        np.testing.assert_array_equal(np.asarray(got.indices), np.asarray(want.indices))

    def test_one_dimensional_matches_scipy(self):
        """Review Focus 5: a single position component."""
        rng = np.random.default_rng(5)
        x = rng.permutation(np.linspace(0, 10, 400)).astype(np.float32)
        pos, vel = {"x": jnp.asarray(x)}, {"x": jnp.ones(400)}
        want = pcf.order(
            pos,
            vel,
            pcf.orderers.MSTOrderer(k=8, jump_cap=1.0, neighbors=pcf.neighbors.SciPy()),
        )
        got = pcf.order(
            pos,
            vel,
            pcf.orderers.MSTOrderer(
                k=8, jump_cap=1.0, neighbors=pcf.neighbors.BucketKDTree()
            ),
        )
        np.testing.assert_array_equal(np.asarray(got.indices), np.asarray(want.indices))

    def test_non_finite_positions_raise(self, sine_arc):
        """Review Focus 2: NaN positions raise instead of mis-ordering."""
        pos, vel, _ = sine_arc(n=60, scatter=0.02)
        pos = {**pos, "x": pos["x"].at[5].set(jnp.nan)}
        with pytest.raises(Exception, match="finite"):
            jax.block_until_ready(
                pcf.order(pos, vel, pcf.orderers.MSTOrderer(k=8, jump_cap=2.0)).indices
            )

    def test_vmap_over_velocities_only(self, sine_arc):
        """Concrete positions, batched velocities: the traced path still runs."""
        pos, vel, _ = sine_arc(n=120, scatter=0.02)
        orderer = pcf.orderers.MSTOrderer(k=8, jump_cap=2.0, orient_by_velocity=True)
        vx = jnp.stack([vel["x"], -vel["x"]])
        got = jax.vmap(lambda v: pcf.order(pos, {**vel, "x": v}, orderer).indices)(vx)
        for i in range(2):
            want = pcf.order(pos, {**vel, "x": vx[i]}, orderer).indices
            np.testing.assert_array_equal(np.asarray(got[i]), np.asarray(want))

    @pytest.mark.parametrize("make", _JAX_BACKENDS)
    def test_vmap_matches_loop(self, sine_arc, make):
        """Vmap over two clouds equals two separate eager calls."""
        a, b = (
            sine_arc(n=120, seed=0, scatter=0.02),
            sine_arc(n=120, seed=1, scatter=0.02),
        )
        orderer = pcf.orderers.MSTOrderer(k=8, jump_cap=2.0, neighbors=make())
        batch_p = {c: jnp.stack([a[0][c], b[0][c]]) for c in a[0]}
        batch_v = {c: jnp.stack([a[1][c], b[1][c]]) for c in a[1]}
        got = jax.vmap(lambda p, v: pcf.order(p, v, orderer).indices)(batch_p, batch_v)
        for i, (p, v, _) in enumerate((a, b)):
            np.testing.assert_array_equal(
                np.asarray(got[i]), np.asarray(pcf.order(p, v, orderer).indices)
            )

    def test_float64_matches_scipy(self):
        """Under x64 the default backend (eager and jit) matches SciPy."""
        rng = np.random.default_rng(12)
        t = np.sort(rng.uniform(0, 1, 300))
        p = np.c_[10 * t, np.sin(3 * t), 0.1 * t] + rng.normal(0, 0.01, (300, 3))
        p = p[rng.permutation(300)]
        with jax.enable_x64(new_val=True):
            pos, vel = _as_dicts(p, np.ones_like(p))
            want = pcf.order(
                pos,
                vel,
                pcf.orderers.MSTOrderer(
                    k=10, jump_cap=2.0, neighbors=pcf.neighbors.SciPy()
                ),
            )
            orderer = pcf.orderers.MSTOrderer(
                k=10, jump_cap=2.0, neighbors=pcf.neighbors.BucketKDTree()
            )
            eager = pcf.order(pos, vel, orderer)
            jitted = jax.jit(lambda q, v: pcf.order(q, v, orderer).indices)(pos, vel)
            assert eager.backbone is not None
            assert jnp.asarray(eager.backbone["x"]).dtype == jnp.float64
        np.testing.assert_array_equal(
            np.asarray(eager.indices), np.asarray(want.indices)
        )
        np.testing.assert_array_equal(np.asarray(jitted), np.asarray(want.indices))

    @pytest.mark.parametrize("make", [pcf.neighbors.SciPy, pcf.neighbors.BucketKDTree])
    def test_kpc_in_metres_gaps(self, make):
        """3e19-metre gaps: float32 arc lengths overflowed and scrambled the order."""
        x = np.random.default_rng(3).permutation(np.linspace(0, 40 * 3e19, 40))
        pos = {"x": jnp.asarray(x, jnp.float32), "y": jnp.zeros(40, jnp.float32)}
        vel = {"x": jnp.ones(40), "y": jnp.zeros(40)}
        res = pcf.order(
            pos, vel, pcf.orderers.MSTOrderer(k=5, jump_cap=1e30, neighbors=make())
        )
        steps = np.diff(x[np.asarray(res.ordering)])
        assert np.all(np.abs(steps) > 0)
        assert np.all(np.sign(steps) == np.sign(steps[0]))

    def test_tiny_coordinates_match_scipy(self):
        """1e-16-scale float32 data: the projection picked index-ordered ties."""
        rng = np.random.default_rng(8)
        t = np.sort(rng.uniform(0, 1, 400))
        p = (np.c_[10 * t, np.sin(3 * t)] + rng.normal(0, 0.01, (400, 2))) * 1e-16
        p = p[rng.permutation(400)].astype(np.float32)
        pos = {"x": jnp.asarray(p[:, 0]), "y": jnp.asarray(p[:, 1])}
        vel = {"x": jnp.ones(400), "y": jnp.zeros(400)}
        kw: _MSTKwargs = {"k": 10, "jump_cap": 1.0}
        want = pcf.order(
            pos, vel, pcf.orderers.MSTOrderer(neighbors=pcf.neighbors.SciPy(), **kw)
        )
        got = pcf.order(
            pos,
            vel,
            pcf.orderers.MSTOrderer(neighbors=pcf.neighbors.BucketKDTree(), **kw),
        )
        np.testing.assert_array_equal(np.asarray(got.indices), np.asarray(want.indices))

    def test_huge_coordinates_match_scipy(self):
        """Float32 positions in metres at kpc scale: no d2 overflow (was IndexError)."""
        x = np.random.default_rng(2).permutation(np.linspace(0, 32e19, 40))
        pos = {"x": jnp.asarray(x, jnp.float32), "y": jnp.zeros(40, jnp.float32)}
        vel = {"x": jnp.ones(40), "y": jnp.zeros(40)}
        kw: _MSTKwargs = {"k": 5, "jump_cap": 1e30}
        want = pcf.order(
            pos, vel, pcf.orderers.MSTOrderer(neighbors=pcf.neighbors.SciPy(), **kw)
        )
        got = pcf.order(
            pos,
            vel,
            pcf.orderers.MSTOrderer(neighbors=pcf.neighbors.BucketKDTree(), **kw),
        )
        assert int(got.n_visited) == 40
        np.testing.assert_array_equal(np.asarray(got.indices), np.asarray(want.indices))


def _host_callbacks(jaxpr):
    """``(primitive, callback module)`` of every callback in a jaxpr, recursively."""
    from jax.extend import core as jcore  # noqa: PLC0415

    found = set()
    for eqn in jaxpr.eqns:
        if "callback" in eqn.primitive.name:
            cb = eqn.params.get("callback")
            fn = getattr(cb, "callback_func", cb)
            found.add((eqn.primitive.name, getattr(fn, "__module__", "?")))
        for value in eqn.params.values():
            for sub in value if isinstance(value, (list, tuple)) else [value]:
                if isinstance(sub, jcore.ClosedJaxpr):
                    found |= _host_callbacks(sub.jaxpr)
                elif isinstance(sub, jcore.Jaxpr):
                    found |= _host_callbacks(sub)
    return found


_BKD = pcf.neighbors.BucketKDTree()


def _two_segments():
    """Two separated, slightly jittered segments: disconnected for jump_cap=1.

    The jitter breaks exact distance ties (uniform spacing has many), so the
    MST is unique and eager and traced calls must agree.
    """
    rng = np.random.default_rng(7)
    x = np.concat([np.linspace(0.0, 5.0, 30), np.linspace(20.0, 25.0, 30)])
    y = rng.normal(0.0, 0.01, 60)
    vel = {"x": jnp.ones(60), "y": jnp.zeros(60)}
    return {"x": jnp.asarray(x, jnp.float32), "y": jnp.asarray(y, jnp.float32)}, vel


@pytest.mark.heavy
class TestMSTPureJax:
    """The JAX backends' graph stage runs in pure JAX: no host computation."""

    @pytest.mark.parametrize("connect", [False, True])
    def test_connect_kernel_folds_no_large_constants(self, connect):
        """No constant scatter updates or masks: XLA folds them to big literals."""
        n = 256
        P = jr.normal(jr.key(0), (n, 2))
        nbr, _ = pcf.neighbors.BucketKDTree().knn(P, 5)
        fn = jax.jit(
            functools.partial(
                mst._jax_graph,
                jump_cap=1.0,
                velocity_weight=0.0,
                velocity_factor=0.0,
                sever_cos_threshold=None,
                orient_by_velocity=False,
                connect=connect,
                edge_clip_sigma=None,
                edge_clip_max_iters=5,
            )
        )
        real = jnp.ones(n, bool)  # no split: nbr doubles as the directed table
        one = jnp.ones((), P.dtype)  # scale: P is already in range
        hlo = fn.lower(P, P, nbr, nbr, nbr[:, 0], real, one).compile().as_text()
        assert hlo is not None
        big = []
        for line in hlo.splitlines():
            if " constant(" in line:
                m = re.search(r"\w+\[([\d,]*)\]", line)
                assert m is not None
                size = int(np.prod([int(s) for s in m.group(1).split(",") if s]))
                if size > n // 2:
                    big.append(line.strip())
        assert not big, big

    @pytest.mark.parametrize("mode", ["raise", "warn", "largest", "connect"])
    def test_no_host_callbacks(self, mode):
        """Only equinox's error hook remains (plus debug_callback for "warn")."""
        pos, vel = _two_segments()
        orderer = pcf.orderers.MSTOrderer(
            k=5, jump_cap=1.0, on_disconnected=mode, edge_clip_sigma=3.0
        )
        jaxpr = jax.make_jaxpr(lambda p, v: pcf.order(p, v, orderer).indices)(pos, vel)
        found = _host_callbacks(jaxpr.jaxpr)
        pure = {mod for prim, mod in found if prim == "pure_callback"}
        assert all(mod.startswith("equinox") for mod in pure), pure
        prims = {prim for prim, _ in found}
        assert prims <= {"pure_callback", "debug_callback"}
        assert ("debug_callback" in prims) == (mode == "warn")

    def test_no_worker_thread(self):
        """The host-callback worker thread and its helper are gone."""
        import threading  # noqa: PLC0415

        from phasecurvefit._src.orderers import mst  # noqa: PLC0415

        assert not hasattr(mst, "_run_in_thread")
        assert "phasecurvefit-mst-host" not in {t.name for t in threading.enumerate()}

    def test_eager_count_ignores_padding(self):
        """Eager calls pad n=60 to a 64-row bucket; padded rows never count."""
        pos, vel = _two_segments()
        orderer = pcf.orderers.MSTOrderer(
            k=5, jump_cap=1.0, on_disconnected="warn", neighbors=_BKD
        )
        with pytest.warns(UserWarning, match="disconnected into 2 components"):
            pcf.order(pos, vel, orderer)

    def test_eager_raise(self):
        """Eager ``"raise"`` on a JAX backend is today's ValueError, with the count."""
        pos, vel = _two_segments()
        orderer = pcf.orderers.MSTOrderer(
            k=5, jump_cap=1.0, on_disconnected="raise", neighbors=_BKD
        )
        with pytest.raises(ValueError, match="disconnected into 2 components"):
            pcf.order(pos, vel, orderer)

    def test_warn_callback(self):
        """The traced warn callback warns on several components, not on one.

        Called directly: coverage cannot see ``jax.debug.callback``'s thread.
        """
        kw: _WarnKwargs = {"k": 5, "jump_cap": 1.0, "sever_cos_threshold": None}
        with pytest.warns(UserWarning, match="disconnected into 3 components"):
            mst._warn_if_disconnected(jnp.int32(3), **kw)
        mst._warn_if_disconnected(jnp.int32(1), **kw)  # `filterwarnings = error`

    def test_raise_under_jit(self):
        """``"raise"`` is a runtime error under jit, with a static message."""
        pos, vel = _two_segments()
        orderer = pcf.orderers.MSTOrderer(k=5, jump_cap=1.0, on_disconnected="raise")
        with pytest.raises(Exception, match="multiple components"):
            jax.block_until_ready(
                jax.jit(lambda p, v: pcf.order(p, v, orderer).indices)(pos, vel)
            )

    def test_warn_under_jit(self):
        """``"warn"`` warns under jit with today's message (the real count)."""
        pos, vel = _two_segments()
        orderer = pcf.orderers.MSTOrderer(k=5, jump_cap=1.0, on_disconnected="warn")
        with pytest.warns(UserWarning, match="disconnected into 2 components"):
            out = jax.block_until_ready(
                jax.jit(lambda p, v: pcf.order(p, v, orderer).indices)(pos, vel)
            )
        assert int((out >= 0).sum()) == 30  # the largest piece is ordered

    @pytest.mark.parametrize(
        "kw",
        [
            {"jump_cap": 1.0, "on_disconnected": "connect"},
            {"jump_cap": 50.0, "edge_clip_sigma": 3.0, "on_disconnected": "largest"},
            {
                "jump_cap": 2.0,
                "velocity_weight": 1.0,
                "orient_by_velocity": True,
                "on_disconnected": "largest",
            },
            {"jump_cap": 1.0, "sever_cos_threshold": 0.0, "on_disconnected": "largest"},
        ],
        ids=["connect", "clip", "velocity", "sever"],
    )
    def test_jit_matches_eager(self, kw):
        """Every graph-stage option gives the same result traced and eager."""
        pos, vel = _two_segments()
        orderer = pcf.orderers.MSTOrderer(k=5, **kw, neighbors=_BKD)
        eager = pcf.order(pos, vel, orderer)  # the padded eager JAX path, not SciPy
        jitted = jax.jit(lambda p, v: pcf.order(p, v, orderer))(pos, vel)
        np.testing.assert_array_equal(
            np.asarray(jitted.indices), np.asarray(eager.indices)
        )
        assert jitted.backbone_size is not None
        assert eager.backbone_size is not None
        assert int(jitted.backbone_size) == int(eager.backbone_size)

    def test_vmap_connect(self):
        """Vmap over bridged graphs equals separate eager (JAX) calls."""
        a = _two_segments()
        b = ({"x": a[0]["x"] * 1.1 + 3.0, "y": a[0]["y"][::-1]}, a[1])  # also split
        orderer = pcf.orderers.MSTOrderer(
            k=5, jump_cap=1.0, on_disconnected="connect", neighbors=_BKD
        )
        batch_p = {c: jnp.stack([a[0][c], b[0][c]]) for c in a[0]}
        batch_v = {c: jnp.stack([a[1][c], b[1][c]]) for c in a[1]}
        got = jax.vmap(lambda p, v: pcf.order(p, v, orderer).indices)(batch_p, batch_v)
        for i, (p, v) in enumerate((a, b)):
            np.testing.assert_array_equal(
                np.asarray(got[i]), np.asarray(pcf.order(p, v, orderer).indices)
            )

    @pytest.mark.parametrize(
        "kw",
        [
            {},
            {"edge_clip_sigma": 3.0},
            {"velocity_weight": 1.0, "sever_cos_threshold": 0.0},
        ],
        ids=["plain", "clip", "velocity"],
    )
    def test_connect_many_components(self, kw):
        """A stream with 3% interlopers at a small jump_cap: dozens of pieces.

        Bridging (and its kd-tree ``exclude`` queries) matches SciPy's host
        stage, eager and under jit; bridges ignore velocity severing.
        """
        rng = np.random.default_rng(0)
        n = 1000
        t = np.sort(rng.random(n))
        p = np.c_[10 * t, np.sin(3 * t)] + rng.normal(0, 0.01, (n, 2))
        i = rng.choice(n, n * 3 // 100, replace=False)
        p[i] = rng.uniform(p.min(0), p.max(0), (len(i), 2))
        pos = {
            "x": jnp.asarray(p[:, 0], jnp.float32),
            "y": jnp.asarray(p[:, 1], jnp.float32),
        }
        vel = {"x": jnp.ones(n), "y": jnp.asarray(3 * np.cos(3 * t))}
        cfg = {"k": 8, "jump_cap": 0.05, "on_disconnected": "connect", **kw}
        want = pcf.orderers.MSTOrderer(**cfg, neighbors=pcf.neighbors.SciPy())
        bkd = pcf.orderers.MSTOrderer(**cfg, neighbors=_BKD)
        ref = pcf.order(pos, vel, want)
        eager = pcf.order(pos, vel, bkd)
        jitted = jax.jit(lambda p, v: pcf.order(p, v, bkd))(pos, vel)
        for got in (eager, jitted):
            np.testing.assert_array_equal(
                np.asarray(got.indices), np.asarray(ref.indices)
            )
            assert got.backbone_size is not None
            assert ref.backbone_size is not None
            assert int(got.backbone_size) == int(ref.backbone_size)

    def test_eager_bucket_reuses_compiled_graph(self, sine_arc):
        """Eager calls of different n in one size bucket share the graph kernel."""
        orderer = pcf.orderers.MSTOrderer(k=5, neighbors=_BKD)
        pos, vel, _ = sine_arc(n=120, scatter=0.02)
        pcf.order(pos, vel, orderer)
        size = mst._jax_graph_jit._cache_size()  # type: ignore[attr-defined]  # private jax API
        cut = {c: x[:-3] for c, x in pos.items()}, {c: x[:-3] for c, x in vel.items()}
        pcf.order(*cut, orderer)
        new_size = mst._jax_graph_jit._cache_size()  # type: ignore[attr-defined]  # private jax API
        assert new_size == size


@pytest.mark.parametrize("path", _CLIP_PATHS)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_chord_monotone_in_visit_order_on_exact_ties(path, sign):
    """A tracer equidistant from two backbone vertices gets one vertex from both.

    The ordering keys and the chord both read the nearest backbone vertex. On
    an integer grid a tracer off the backbone can be exactly equidistant from
    two vertices; the two reads used to pick different ones, so the chord was
    not monotone along the visit order.
    """
    x = np.array([1.0, 4.0, 2.0, 0.0, 1.0, 0.0, 3.0])
    y = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0])
    pos = {"x": jnp.asarray(x), "y": jnp.asarray(y)}
    vel = {"x": jnp.full(7, sign), "y": jnp.zeros(7)}
    res = _order_on(
        path, pos, vel, k=6, orient_by_velocity=True, on_disconnected="connect"
    )
    visit = np.asarray(res.indices)
    chord = np.asarray(res.chord)[visit[visit >= 0]]
    assert np.all(np.diff(chord) >= 0)
