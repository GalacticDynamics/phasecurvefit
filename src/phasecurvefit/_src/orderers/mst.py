"""The MST-backbone orderer.

Orders tracers along a 1-D manifold via the longest path (graph diameter) of the
minimum spanning tree of a kNN graph. Unlike the velocity-following walk, it has
no progenitor and no forward/backward split: the graph diameter finds the two
tips itself, giving a clean tip-to-tip ordering. This is the algorithm of choice
for near-closed-loop / self-overlapping paths where the velocity field reverses
and a single walk cannot traverse the arc.

Velocity information is **opt-in** (pure-spatial is the default) via three
mechanisms, all reusing the phase-space notion of velocity alignment
``cos(v_i, v_j)`` (cf. ``AlignedMomentumDistanceMetric``):

1. *phase-space edge weights* (``velocity_weight``): edge weight
   ``||dq|| + velocity_weight * (1 - cos(v_i, v_j))`` — anti-parallel arms cost
   more, so the MST avoids bridging spatially-close arms that move oppositely;
2. *velocity-aware severing* (``sever_cos_threshold``): drop edges with
   ``cos(v_i, v_j) < threshold`` — cuts the reversal seam of a near-closed loop;
3. *tip orientation* (``orient_by_velocity``): flip the ordering so ``gamma``
   increases along the mean velocity.

The exact kNN is computed by the selected ``neighbors`` backend (by default
SciPy's ``cKDTree`` for concrete inputs and the JAX-native ``BucketKDTree``
when traced). For every JAX backend the graph algorithms (MST, components,
diameter, edge-clip, bridging) run in pure JAX (``phasecurvefit._src.graph``),
so ``order()`` traces under ``jax.jit``, ``vmap`` and ``grad`` with no host
callback; ``neighbors=SciPy()`` keeps the eager, all-host SciPy pipeline. The
*selection* the graph stage makes (which edges, which nodes, in what order) is
combinatorial and has no meaningful gradient, so it runs on stop-gradiented
inputs and returns only indices. The backbone *coordinates* are then gathered
from ``positions``/``velocities`` (``P[backbone_idx]``), so -- away from the
measure-zero set of points where the selection itself changes -- gradient flows
through them exactly as through any other data-dependent gather (e.g.
``x[jnp.argmax(x)]``): real w.r.t. the gathered values, zero w.r.t. the
(integer, non-differentiable) index that picked them.
"""

__all__: tuple[str, ...] = ("MSTOrderer", "MSTState")

import functools
import warnings
from types import ModuleType
from typing import Literal, TypeAlias, get_args

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import plum
from jaxknn import bucket, far_rows, pow2_scale, tree as _kd
from jaxtyping import Array, Bool, Float, PRNGKeyArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import (
    connected_components,
    minimum_spanning_tree,
    shortest_path,
)
from scipy.spatial import cKDTree

from .base import (
    _NOT_CALLER,
    AbstractOrderer,
    check_fitted_size,
)
from .result import OrderingResult, Polyline
from phasecurvefit._src import graph as _graph
from phasecurvefit._src.abstract_result import AbstractResult
from phasecurvefit._src.algorithm import NanPolicy
from phasecurvefit._src.checks import (
    check_matching_keys,
    check_nan_policy,
    check_velocities,
)
from phasecurvefit._src.neighbors import (
    SCIPY_TRACED,
    AbstractNeighborSearch,
    BucketKDTree,
    SciPy,
    _as_float,
    _traced,
)
from phasecurvefit._src.phasespace import safe_norm

OnDisconnected = Literal["raise", "warn", "largest", "connect"]
# An array from either backend: the stage helpers below run on NumPy or JAX,
# chosen by their ``xp`` module argument.
_XArray: TypeAlias = np.ndarray | jax.Array  # noqa: UP040
# An edge must be at least this multiple of the median length to be a clip
# candidate. Floors the (multiplicative) threshold so a uniformly-sampled
# backbone -- where the robust spread collapses to ~0 -- is not shredded by
# microscopic edge-length variation.
_EDGE_CLIP_MIN_RATIO = 2.0
# After cutting, a component is an outlier clump (rejected) only if it holds
# fewer than this fraction of the working points. Larger pieces are kept and
# reconnected, so cutting a genuine sparse-region edge never discards the path.
_EDGE_CLIP_SMALL_FRAC = 0.01
# Never reject more than this fraction of the working points in one iteration.
_EDGE_CLIP_MAX_REJECT_FRAC = 0.5


def _edge_cosine(V: np.ndarray, rows: np.ndarray, cols: np.ndarray, /) -> np.ndarray:
    """Cosine similarity of velocities across each candidate edge (i, j).

    An edge with an end that has no direction -- a stationary tracer, or a
    missing (NaN) velocity under ``nan_policy="omit"`` -- gets ``cos = 1``
    (no ``velocity_weight`` penalty, not severed). That edge is its single
    leaf edge from ``_directionless_as_leaves`` -- unless *no* tracer has a
    direction, when there is no split and every edge gets ``cos = 1``, i.e.
    the graph is purely spatial.
    Scale-free otherwise: an absolute floor on ``|v_i| |v_j|`` would read
    every small-unit velocity (``|v| <~ 1e-6``) as directionless. Each row is
    divided by its largest component first, so a velocity with a direction
    (``_has_direction``) never has its norm underflow to 0, even ~1e-200 in
    float64, which would give it ``cos = 1`` and let it bridge two arms.
    """
    big = np.max(np.abs(V), axis=1, keepdims=True)  # NaN for NaN rows
    U = np.divide(V, big, out=np.zeros(V.shape), where=big > 0.0)
    ui, uj = U[rows], U[cols]
    num = np.sum(ui * uj, axis=1)
    den = np.linalg.norm(ui, axis=1) * np.linalg.norm(uj, axis=1)
    # A float buffer: ``ones_like`` would inherit an integer dtype from integer
    # velocities, which the float quotient cannot be cast into.
    return np.divide(num, den, out=np.ones(num.shape), where=den > 0.0)


def _has_direction[XA: (np.ndarray, jax.Array)](V: XA, xp: ModuleType, /) -> XA:
    """Rows with a velocity direction: some component nonzero, none NaN.

    Component-wise rather than ``norm > 0``: a float32 norm of a tiny velocity
    underflows to 0, and the JAX (float32) and host (float64) sides must agree.
    """
    return xp.any(V != 0, axis=1) & ~xp.any(xp.isnan(V), axis=1)


def _directed_knn(
    P: jax.Array, V: jax.Array, k_eff: int, neighbors: AbstractNeighborSearch, /
) -> tuple[jax.Array, jax.Array]:
    """KNN among directed tracers, and each tracer's nearest directed one.

    Stage (a) of ``_directionless_as_leaves``, in the selected backend with
    static shapes (so it traces): directionless tracers are moved onto far
    rows, which are never nearer than any real tracer, so each directed
    tracer's nearest neighbours are exactly its nearest directed ones (any
    far row past them is dropped by the graph stage). Returns ``(nbr_dir (n, k_eff),
    leaf (n,))``.
    """
    directed = _has_direction(V, jnp)
    # Exact power-of-two scaling (neighbours unchanged) so the far rows cannot
    # overflow: float32 coordinates near 1e38 would otherwise put it at inf.
    P = P / pow2_scale(P, None)
    # One row each: identical rows make the kd-tree search quadratic.
    P_dir = jnp.where(directed[:, None], P, far_rows(P, P.shape[0]))
    nbr_dir = neighbors.knn(P_dir, k_eff)[0]
    leaf = neighbors.knn(P_dir, 1, queries=P)[0][:, 0]
    return nbr_dir, leaf


def _directionless_as_leaves(
    V: np.ndarray, nbr_dir: np.ndarray, leaf: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray] | None:
    """KNN edges among tracers with a direction, plus a leaf for each other.

    A stationary tracer (or a missing velocity under ``nan_policy="omit"``)
    gives mechanisms 1 and 2 nothing to compare, and any cosine it is given
    -- 0, 1 -- lets it bridge two close, anti-parallel arms: one merged the
    hairpin's arms under severing. So split: build the kNN graph among the
    tracers that have a direction (a run of directionless ones then leaves
    no hole: their neighbours do not spend kNN slots on them), and recombine
    by attaching each directionless tracer to its nearest directed one. A
    leaf has one edge, so it cannot join two components. A leaf longer than
    ``jump_cap`` is cut like any edge, leaving that tracer to
    ``on_disconnected``. A single directed tracer is still a valid split: the
    graph is then a star around it. ``None`` when there is nothing to split
    -- every tracer, or none, has a direction; with none there is nothing
    for mechanisms 1 and 2 to compare, and the graph stays spatial.

    ``nbr_dir`` and ``leaf`` come from ``_directed_knn`` (the selected
    backend); returns ``(rows, cols)``.
    """
    directed = _has_direction(V, np)
    if directed.all() or not directed.any():
        return None
    n, k_eff = nbr_dir.shape
    rows = np.repeat(np.arange(n), k_eff)
    cols = np.asarray(nbr_dir).ravel()
    keep = directed[rows] & directed[np.minimum(cols, n - 1)] & (cols < n)
    dirless = np.flatnonzero(~directed)
    return (
        np.concatenate([rows[keep], dirless]),
        np.concatenate([cols[keep], np.asarray(leaf)[dirless]]),
    )


def _sigma_clip_edges(
    tree: csr_matrix,
    P: np.ndarray,
    nodes: np.ndarray,
    /,
    *,
    sigma: float,
    max_iters: int,
) -> np.ndarray:
    """Reject outlier nodes by robust, iterated MST edge-length clipping.

    Works on the *spatial* edge lengths (not the possibly velocity-augmented
    graph weights) in *log* space -- a multiplicative rule, since lengths are
    positive and heavy-tailed. Each iteration:

    1. cut every edge longer than
       ``median(L) * exp(sigma * 1.4826 * MAD(log L))``, but never one shorter
       than ``_EDGE_CLIP_MIN_RATIO * median(L)`` (the floor keeps a
       uniformly-sampled backbone, where the robust spread is ~0, from being
       shredded, and still catches a large jump when ``MAD`` is degenerate);
    2. split the tree at the cut edges and **reject only the small components**
       (< ``_EDGE_CLIP_SMALL_FRAC`` of the working points) -- the isolated
       interlopers. Larger pieces are retained and reconnect through the intact
       ``tree`` (or, if a rejected node was what joined them, through a rebuilt
       one: ``_retree_survivors``), so cutting a genuine sparse-region edge
       cannot discard half the track;
    3. recompute the statistic on the survivors and repeat, until nothing small
       is split off (or ``max_iters``). If the small pieces would hold more than
       ``_EDGE_CLIP_MAX_REJECT_FRAC`` of the working points, the cuts have
       fragmented the track rather than isolated interlopers, so clipping
       stops and keeps them.

    Returns the surviving node set (a subset of ``nodes``, in ascending order).
    """
    log_floor = np.log(_EDGE_CLIP_MIN_RATIO)
    # The edges among ``nodes`` and their lengths, once, relabelled to
    # 0..m-1; survivors are then tracked by a mask rather than by re-slicing
    # the tree each iteration, and every iteration costs O(m), not O(n).
    m = nodes.size
    local = np.full(tree.shape[0], -1)
    local[nodes] = np.arange(m)
    tree_edges = tree.tocoo()
    ei, ej = local[tree_edges.row], local[tree_edges.col]
    upper = (ei >= 0) & (ej >= 0) & (ei < ej)  # undirected edges, once each
    ei, ej = ei[upper], ej[upper]
    length = np.linalg.norm(P[nodes[ei]] - P[nodes[ej]], axis=1)
    alive = np.ones(m, dtype=bool)
    for _ in range(max_iters):
        live = alive[ei] & alive[ej]
        # Zero-length edges join coincident points: they have no log length,
        # carry no spacing information, and can never be too long to keep.
        pos = live & (length > 0.0)
        if not pos.any():
            break
        loglen = np.log(length[pos])
        med = float(np.median(loglen))
        scale = 1.4826 * float(np.median(np.abs(loglen - med)))
        cut = np.zeros_like(pos)
        cut[pos] = loglen > med + max(sigma * scale, log_floor)
        if not cut.any():
            break
        keep = live & ~cut
        g = csr_matrix((np.ones(int(keep.sum())), (ei[keep], ej[keep])), shape=(m, m))
        # Dead nodes have no kept edges, so each is its own component and the
        # live components' sizes count live nodes only.
        _, labels = connected_components(g, directed=False)
        sizes = np.bincount(labels)
        size_min = max(2, int(np.ceil(_EDGE_CLIP_SMALL_FRAC * int(alive.sum()))))
        small = alive & (sizes[labels] < size_min)
        if not small.any():  # cuts split off nothing small (e.g. a sparse gap)
            break
        if small.sum() > _EDGE_CLIP_MAX_REJECT_FRAC * alive.sum():
            break  # no main body: this is fragmentation, not outlier rejection
        alive &= ~small
    return nodes[alive]


_LINK_KS = (2, 4, 8, 16)  # neighbours tried before a component gets its own tree


def _small_links(
    P: np.ndarray, labels: np.ndarray, n_comp: int, workers: int, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shortest link out of each component, where its points' neighbours show it.

    Queries one k-d tree of every point. A point's nearest outside point is the
    first neighbour with another label, so a component's best hit is exact once
    it is no farther than the ``k``-th neighbour of every point that had no hit
    (those points' outside points all lie beyond it). Components that never get
    there in ``_LINK_KS`` are left with a NaN length.
    """
    rows = np.zeros(n_comp, dtype=np.intp)
    cols = np.zeros(n_comp, dtype=np.intp)
    lengths = np.full(n_comp, np.nan)
    tree = cKDTree(P)
    for k in _LINK_KS:
        pending = np.isnan(lengths)
        if not pending.any():
            break
        pts = np.flatnonzero(pending[labels])
        lab = labels[pts]
        d, idx = tree.query(P[pts], k=min(k, len(P)), workers=workers)
        out = labels[idx] != lab[:, None]
        hit = out.any(axis=1)
        r = np.arange(len(pts))
        first = out.argmax(axis=1)
        dh = np.where(hit, d[r, first], np.inf)
        oh = idx[r, first]
        # Per component: its nearest hit. Among outside points at the same
        # distance the tree decides which one a point gets, so with ties the link
        # may differ from a full query's, at the same length.
        order = np.lexsort((pts, oh, dh, lab))
        head = order[np.r_[True, lab[order][1:] != lab[order][:-1]]]
        floor = np.full(n_comp, np.inf)
        np.minimum.at(floor, lab[~hit], d[~hit, -1])
        exact = dh[head] <= floor[lab[head]]
        for i in head[exact]:
            rows[lab[i]], cols[lab[i]], lengths[lab[i]] = pts[i], oh[i], dh[i]
    return rows, cols, lengths


def _connect_components(
    P: np.ndarray, graph: csr_matrix, /, *, workers: int
) -> csr_matrix:
    """Join a graph's connected components along their shortest links.

    Each round, every component adds one edge: the shortest spatial link from
    one of its points to any point outside it. Components that pick each other
    merge, so the count at least halves and the loop ends in ``O(log m)``
    rounds. The bridge edges are spatial lengths only -- they deliberately
    ignore ``jump_cap`` and velocity severing, which are what split the graph.

    Performance: a component whose shortest link can be confirmed from the
    first few neighbours of its own points is bridged from one shared k-d tree
    (``_small_links``): a ``jump_cap`` far below the spacing shatters the graph
    into ~``n`` such pieces. The others, typically dense clumps of more
    than a few points, get a k-d tree of their own per round, ``O(n log n)``
    each.
    """
    n = P.shape[0]
    tiny = np.finfo(graph.dtype).tiny  # scipy treats zero weights as missing
    n_comp, labels = connected_components(graph, directed=False)
    while n_comp > 1:
        rows, cols, lengths = _small_links(P, labels, n_comp, workers)
        for c in np.flatnonzero(np.isnan(lengths)):  # no exact link found yet
            inside = np.flatnonzero(labels == c)
            outside = np.flatnonzero(labels != c)
            dist, nearest = cKDTree(P[inside]).query(P[outside], workers=workers)
            best = int(np.argmin(dist))
            rows[c], cols[c], lengths[c] = (
                inside[nearest[best]],
                outside[best],
                dist[best],
            )
        bridges = csr_matrix((np.maximum(lengths, tiny), (rows, cols)), shape=(n, n))
        graph = graph.maximum(bridges.maximum(bridges.T))
        n_comp, labels = connected_components(graph, directed=False)
    return graph


def _retree_survivors(
    graph: csr_matrix,
    tree: csr_matrix,
    P: np.ndarray,
    nodes: np.ndarray,
    /,
    *,
    connect: bool,
    workers: int,
) -> tuple[csr_matrix, np.ndarray]:
    """Keep the clipped survivors in one tree: ``(tree, nodes)``.

    Clipping can reject an interloper the tree ran *through* (it bridged a gap,
    or ``connect`` routed a bridge via it), leaving the survivors in pieces of
    the old tree; the diameter would then follow one piece and the rest be
    ordered by projection onto a backbone that never reaches them (#223).
    Then the MST is rebuilt on the kNN graph among the survivors, bridging the
    pieces when ``connect`` and otherwise keeping the largest. When the
    survivors stay connected nothing changes: the old tree, restricted to them,
    is already their MST.
    """
    if connected_components(tree[nodes][:, nodes], directed=False)[0] == 1:
        return tree, nodes
    sub = graph[nodes][:, nodes]
    if connect:
        sub = _connect_components(P[nodes], sub, workers=workers)
    sub_tree = minimum_spanning_tree(sub)
    sub_tree = sub_tree + sub_tree.T
    _, labels = connected_components(sub_tree, directed=False)
    keep = labels == int(np.argmax(np.bincount(labels)))
    nodes = nodes[keep]
    # Back to the full index space, which _diameter_path expects.
    local = sub_tree[keep][:, keep].tocoo()
    n = tree.shape[0]
    tree = csr_matrix((local.data, (nodes[local.row], nodes[local.col])), shape=(n, n))
    return tree, nodes


def _disconnected_message(
    n_comp: int | str, k: int, jump_cap: float, sever_cos_threshold: float | None, /
) -> str:
    """Explain a disconnected kNN graph, blaming only what could be the cause."""
    causes = [f"k={k} too low"]
    if np.isfinite(jump_cap):  # an infinite cap cannot be "too small"
        causes.insert(0, f"jump_cap={jump_cap} too small")
    if sever_cos_threshold is not None:
        causes.append("severing too aggressive")
    return (
        f"kNN graph is disconnected into {n_comp} components "
        f"({', '.join(causes)}). Set on_disconnected='connect' to bridge the "
        "pieces along their shortest links, or increase k (and jump_cap, relax "
        "sever_cos_threshold) to connect them; 'warn'/'largest' order only the "
        "largest piece and leave the rest unvisited."
    )


def _diameter_path(tree: csr_matrix, nodes: np.ndarray, /) -> np.ndarray:
    """Tip-to-tip backbone (original indices) of the tree restricted to ``nodes``."""
    sub = tree[nodes][:, nodes]
    # graph diameter via double shortest-path: farthest node a, then farthest b
    d0 = shortest_path(sub, method="D", indices=0)
    a = int(np.nanargmax(np.where(np.isinf(d0), -1.0, d0)))
    da, pred = shortest_path(sub, method="D", indices=a, return_predecessors=True)
    b = int(np.nanargmax(np.where(np.isinf(da), -1.0, da)))
    bb: list[int] = []
    j = b
    while j != a and j >= 0:
        bb.append(j)
        j = int(pred[j])
    bb.append(a)
    return nodes[np.asarray(bb[::-1])]


def _host_graph(
    P: np.ndarray,
    V: np.ndarray,
    nbr: np.ndarray,
    nbr_dir: np.ndarray,
    leaf: np.ndarray,
    /,
    *,
    k: int,
    jump_cap: float,
    velocity_weight: float,
    velocity_factor: float,
    sever_cos_threshold: float | None,
    orient_by_velocity: bool,
    on_disconnected: OnDisconnected,
    edge_clip_sigma: float | None,
    edge_clip_max_iters: int,
    workers: int,
) -> tuple[np.ndarray, np.int32, np.ndarray, np.bool_]:
    """Stage (b): the graph algorithms, on the host.

    ``nbr`` (n, k_eff) holds each point's self-excluded neighbour indices from
    any backend; ``nbr_dir`` and ``leaf`` the same among directed tracers
    (``_directed_knn``), used only when a velocity mechanism splits off
    directionless tracers. Edge lengths, cosines and weights are computed
    here in float64, exactly as before the backends existed, so backends that
    return the same neighbours give the same graph. (With equidistant neighbours, only
    ``BucketKDTree`` and ``BruteForce`` are guaranteed to agree: both take the
    lower index, for ``BucketKDTree`` up to n ~ 2**24.)

    Returns ``(backbone (n,) int32 padded by repeating its last index,
    backbone_len int32, in_component (n,) bool, flip bool)``; ``flip`` says the
    ordering must run against the backbone's stored direction.
    """
    # Host-side geometry in float64: float32 squared lengths overflow once
    # coordinate gaps exceed ~1.8e19 (metres at kpc scale).
    P = np.asarray(P, np.float64)
    V = np.asarray(V, np.float64)
    n, k_eff = nbr.shape
    need_cos = _graph.reads_direction(
        velocity_weight, velocity_factor, sever_cos_threshold
    )
    # Directionless tracers (stationary, or NaN under nan_policy="omit") join
    # only as leaves, using the backend's kNN among directed tracers.
    split = _directionless_as_leaves(V, nbr_dir, leaf) if need_cos else None
    if split is not None:
        rows, cols = split
    else:
        rows = np.repeat(np.arange(n), k_eff)
        cols = np.asarray(nbr).ravel()
    d_edges = np.linalg.norm(P[rows] - P[cols], axis=1)
    cos = _edge_cosine(V, rows, cols) if need_cos else None
    weights = d_edges.copy()
    if velocity_weight > 0.0 or velocity_factor > 0.0:  # Mechanism 1
        assert cos is not None  # noqa: S101  # need_cos
        # velocity_factor is in units of the median kNN edge length
        penalty = velocity_weight + velocity_factor * float(np.median(d_edges))
        weights = d_edges + penalty * (1.0 - cos)
    # scipy's csgraph treats zero weights as missing edges, which would cut
    # coincident points (repeat observations) out of the graph. Floor to the
    # smallest positive float: still "free", but a real edge.
    weights = np.maximum(weights, np.finfo(weights.dtype).tiny)
    keep = d_edges <= jump_cap  # sever long cross-loop edges (spatial)
    if sever_cos_threshold is not None:  # Mechanism 2: velocity-aware severing
        assert cos is not None  # noqa: S101  # need_cos
        keep = keep & (cos >= sever_cos_threshold)
    # Left directed: csgraph treats it as undirected, taking the smaller nonzero
    # of graph[i, j] and graph[j, i]. Distances and cosines are symmetric.
    graph = csr_matrix((weights[keep], (rows[keep], cols[keep])), shape=(n, n))
    if on_disconnected == "connect":  # bridge the pieces instead of dropping any
        graph = _connect_components(P, graph, workers=workers)
    tree = minimum_spanning_tree(graph)
    tree = tree + tree.T
    n_comp, labels = connected_components(tree, directed=False)
    if n_comp != 1:
        msg = _disconnected_message(n_comp, k, jump_cap, sever_cos_threshold)
        if on_disconnected == "raise":
            raise ValueError(msg)
        if on_disconnected == "warn":
            warnings.warn(msg, skip_file_prefixes=_NOT_CALLER)
        nodes = np.flatnonzero(labels == int(np.argmax(np.bincount(labels))))
    else:
        nodes = np.arange(n)
    if edge_clip_sigma is not None:  # optional: reject outliers by MST edge length
        nodes = _sigma_clip_edges(
            tree, P, nodes, sigma=edge_clip_sigma, max_iters=edge_clip_max_iters
        )
        tree, nodes = _retree_survivors(
            graph, tree, P, nodes, connect=on_disconnected == "connect", workers=workers
        )
    bb = _diameter_path(tree, nodes)
    flip = False
    if orient_by_velocity:  # Mechanism 3: orient gamma along mean velocity
        vseg = V[bb]
        # Skip segments whose velocity is not wholly finite (NaN, under
        # ``nan_policy="omit"``): one NaN velocity must not turn this test into
        # a coin flip (``nan < 0`` is False, so the flip would silently never
        # happen), and a partly NaN one must not count half a dot.
        dots = np.diff(P[bb], axis=0) * 0.5 * (vseg[:-1] + vseg[1:])
        flip = bool(np.sum(dots[np.isfinite(dots).all(axis=1)]) < 0.0)
    in_comp = np.zeros(n, bool)
    in_comp[nodes] = True
    full = np.empty(n, np.int32)
    full[: bb.size] = bb
    full[bb.size :] = bb[-1]
    return full, np.int32(bb.size), in_comp, np.bool_(flip)


def _order_keys(
    s: _XArray,
    in_comp: _XArray,
    flip: _XArray | np.bool_,
    n: int,
    xp: ModuleType,
    /,
) -> tuple[_XArray, _XArray]:
    """Sort keys (primary, secondary): (s, idx), or (-s, -idx) when flipped.

    Unvisited points sort last. This reproduces the original arc-length argsort
    (ties by ascending index) and its reversal under ``orient_by_velocity``.
    """
    idx = xp.arange(n)
    primary = xp.where(in_comp, xp.where(flip, -s, s), xp.inf)
    secondary = xp.where(flip, -idx, idx)
    return primary, secondary


def _orient_backbone[XA: (np.ndarray, jax.Array)](
    full: XA, blen: _XArray | np.int32, flip: _XArray | np.bool_, xp: ModuleType, /
) -> XA:
    """Reverse the valid prefix of the padded backbone when ``flip``."""
    i = xp.arange(full.shape[0])
    rev = xp.where(i < blen, blen - 1 - i, 0)
    return xp.where(flip, full[rev], full)


def _finish_numpy(
    P: np.ndarray,
    cb: np.ndarray,
    in_comp: np.ndarray,
    flip: np.bool_,
    workers: int,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Order by arc length along the backbone, in NumPy (the eager scipy path).

    ``cb`` is the backbone's real vertices in the order the graph found them,
    before any flip. Also returns each tracer's nearest vertex as an index into
    the *oriented* backbone, the one ``_backbone_chord`` reads its arc length
    at. It is chosen here, once: a tracer exactly equidistant from two vertices
    must get the same vertex from the ordering keys and from the chord.
    """
    P = np.asarray(P, np.float64)  # float32 segment lengths overflow (~1.8e19)
    cb = np.asarray(cb, np.float64)
    n = P.shape[0]
    seg = np.linalg.norm(np.diff(cb, axis=0), axis=1)
    s_bb = np.concat([[0.0], np.cumsum(seg)])
    _, near = cKDTree(cb).query(P, workers=workers)
    primary, secondary = _order_keys(s_bb[near], in_comp, flip, n, np)
    order = np.lexsort((secondary, primary)).astype(np.int32)
    idx = np.where(np.arange(n) < in_comp.sum(), order, -1)  # int32 (NumPy 2)
    near_oriented = np.where(flip, cb.shape[0] - 1 - near, near).astype(np.int32)
    return idx, near_oriented


def _finish_jax(
    P: jax.Array,
    cb: jax.Array,
    blen: jax.Array,
    in_comp: jax.Array,
    flip: jax.Array,
    neighbors: AbstractNeighborSearch,
    /,
) -> tuple[jax.Array, jax.Array]:
    """Order by arc length along the backbone, in JAX.

    ``cb`` is the padded backbone in the order the graph found it, before any
    flip. The padded tail repeats the last real vertex, so a nearest vertex in
    the tail has the same arc length as the real one; it is clamped to the real
    one. Also returns each tracer's nearest vertex as an index into the
    *oriented* backbone, which ``_backbone_chord`` reads its arc length at: it
    is chosen here, once, so a tracer exactly equidistant from two vertices gets
    the same vertex from the ordering keys and from the chord.
    """
    n = P.shape[0]
    # Arc lengths in units of an exact power of two: the order keys only need
    # their ratios, and neither the segments nor their sum can overflow.
    scale = pow2_scale(P, None)
    seg = jnp.linalg.norm(jnp.diff(cb / scale, axis=0), axis=1)
    s_bb = jnp.concat([jnp.zeros(1, P.dtype), jnp.cumsum(seg)])
    near = neighbors.knn(cb, 1, queries=P)[0][:, 0]
    primary, secondary = _order_keys(s_bb[near], in_comp, flip, n, jnp)
    order = jnp.lexsort((secondary, primary)).astype(jnp.int32)
    idx = jnp.where(jnp.arange(n) < in_comp.sum(), order, -1)
    near = jnp.minimum(near, blen - 1)
    near_oriented = jnp.where(flip, blen - 1 - near, near).astype(jnp.int32)
    return idx, near_oriented


def _backbone_chord(
    P: jax.Array,
    cb: jax.Array,
    idx_full: jax.Array,
    near: jax.Array,
    /,
) -> jax.Array:
    """Arc length along the backbone at each tracer's nearest vertex, in input order.

    ``near`` is each tracer's nearest vertex on ``cb``, the one the ordering
    keys used (see ``_finish_jax``): taking it from there keeps the chord
    monotone in visit order when a tracer is equidistant from two vertices.

    This is the coordinate the MST orders by, measured along the oriented
    backbone ``cb`` (padded by repeating its last vertex, which adds no
    length). Summing the steps between consecutive ordered tracers instead
    would count the scatter across the curve as length, and an interloper
    threaded into the ordering would add a long step out to it and back.
    Unvisited tracers carry ``nan``.
    """
    n = P.shape[0]
    # The padded tail repeats a vertex, a zero-length segment; ``safe_norm`` has
    # a finite gradient there and does not overflow float32 at 1e19.
    seg = safe_norm(jnp.diff(cb, axis=0))
    s_bb = jnp.concat([jnp.zeros(1, cb.dtype), jnp.cumsum(seg)])
    # The nearest vertex is a discrete choice; length flows through ``cb``.
    slot = jnp.where(idx_full >= 0, idx_full, n)
    visited = jnp.zeros(n, dtype=bool).at[slot].set(True, mode="drop")
    return jnp.where(visited, s_bb[near], jnp.nan)


def _jax_graph(
    P: jax.Array,
    V: jax.Array,
    nbr: jax.Array,
    nbr_dir: jax.Array,
    leaf: jax.Array,
    real: jax.Array,
    scale: jax.Array,
    /,
    *,
    jump_cap: float,
    velocity_weight: float,
    velocity_factor: float,
    sever_cos_threshold: float | None,
    orient_by_velocity: bool,
    connect: bool,
    edge_clip_sigma: float | None,
    edge_clip_max_iters: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Stage (b) in pure JAX: the same contract as ``_host_graph``.

    ``real`` masks the eager size-bucket padding (padded rows get no edges and
    never count as components). Returns ``(backbone (n,) padded by repeating its
    last index, backbone_len, in_component (n,), flip, n_comp)``; ``n_comp``
    counts the real components (after bridging when ``connect``), for the
    caller's ``on_disconnected`` policy.

    ``nbr_dir`` and ``leaf`` (``_directed_knn``) are used when a velocity
    mechanism is on and only some real tracers have a direction: then, as in
    ``_directionless_as_leaves``, the graph is the kNN among directed tracers
    plus one leaf edge from each directionless one. ``P`` arrives divided by
    ``scale``, an exact power of two (``jaxknn.pow2_scale``, computed by the caller
    before any padding), so squared lengths cannot overflow float32. Every
    length stays in those scaled units (``knn_edges``); ``jump_cap`` and
    ``velocity_weight`` are in the caller's.
    """
    n = P.shape[0]
    if _graph.reads_direction(velocity_weight, velocity_factor, sever_cos_threshold):
        directed = _has_direction(V, jnp)
        split = jnp.any(directed & real) & jnp.any(~directed & real)
        ok_col = directed[jnp.minimum(nbr_dir, n - 1)] & (nbr_dir < n)
        among = jnp.where(ok_col, nbr_dir, n)
        leaves = jnp.full_like(nbr, n).at[:, 0].set(leaf)
        nbr = jnp.where(split, jnp.where(directed[:, None], among, leaves), nbr)
    lo, hi, d, w, valid = _graph.knn_edges(
        P,
        V,
        nbr,
        real,
        jump_cap=jump_cap,
        velocity_weight=velocity_weight,
        velocity_factor=velocity_factor,
        sever_cos_threshold=sever_cos_threshold,
        scale=scale,
    )
    if connect:  # bridge the pieces along their shortest spatial links
        lo, hi, d, w, valid = _bridge(P, lo, hi, d, w, valid, real)
    tree_mask, labels = _graph.boruvka(n, lo, hi, w, valid)
    in_comp, n_comp = _graph.largest_component(labels, real)
    if edge_clip_sigma is not None:
        in_comp = _graph.sigma_clip(
            n,
            lo,
            hi,
            d,
            tree_mask,
            in_comp,
            sigma=edge_clip_sigma,
            max_iters=edge_clip_max_iters,
        )
        # Rebuild the tree on the survivors (``_retree_survivors``, #223): the
        # old one may have run through a rejected node. The MST under a strict
        # edge order is unique, so connected survivors get the same tree back.
        valid = valid & in_comp[lo] & in_comp[hi]
        if connect:  # bridge again, among the survivors only
            far = far_rows(P, n)  # rejected rows: never anyone's nearest
            P_alive = jnp.where(in_comp[:, None], P, far)
            lo, hi, d, w, valid = _bridge(P_alive, lo, hi, d, w, valid, in_comp)
        tree_mask, labels = _graph.boruvka(n, lo, hi, w, valid)
        in_comp, _ = _graph.largest_component(labels, in_comp)
    full, blen = _graph.diameter_path(n, lo, hi, w, tree_mask, in_comp)
    flip = (
        _graph.orient_flip(P, V, full, blen)
        if orient_by_velocity
        else jnp.zeros((), bool)
    )
    return full, blen, in_comp, flip, n_comp


def _bridge(
    P: jax.Array,
    lo: jax.Array,
    hi: jax.Array,
    d: jax.Array,
    w: jax.Array,
    valid: jax.Array,
    real: jax.Array,
    /,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Append ``connect``'s bridges joining the ``real`` components of the edges."""
    _, labels = _graph.boruvka(P.shape[0], lo, hi, w, valid)
    tree = _kd.build_tree(P)

    def nearest(labels: jax.Array) -> tuple[jax.Array, jax.Array]:
        ii, d2 = _kd.knn(tree, P, 1, exclude=(labels, labels))
        return ii[:, 0], d2[:, 0]

    blo, bhi, bd, bv = _graph.connect(labels, real, nearest)
    cat = jnp.concat
    return cat([lo, blo]), cat([hi, bhi]), cat([d, bd]), cat([w, bd]), cat([valid, bv])


_GRAPH_STATIC = (
    "jump_cap",
    "velocity_weight",
    "velocity_factor",
    "sever_cos_threshold",
    "orient_by_velocity",
    "connect",
    "edge_clip_sigma",
    "edge_clip_max_iters",
)
_jax_graph_jit = jax.jit(_jax_graph, static_argnames=_GRAPH_STATIC)
# ``MSTOrderer`` fields that ``_host_graph`` takes as keywords.
_HOST_OPTIONS = (
    "k",
    "jump_cap",
    "velocity_weight",
    "velocity_factor",
    "sever_cos_threshold",
    "orient_by_velocity",
    "on_disconnected",
    "edge_clip_sigma",
    "edge_clip_max_iters",
)
_NOT_FLOAT = ("orient_by_velocity", "edge_clip_max_iters")


def _warn_if_disconnected(
    n_comp: jax.Array, *, k: int, jump_cap: float, sever_cos_threshold: float | None
) -> None:
    """``on_disconnected="warn"`` under tracing (a ``jax.debug.callback``)."""
    if int(n_comp) != 1:
        msg = _disconnected_message(int(n_comp), k, jump_cap, sever_cos_threshold)
        warnings.warn(msg, skip_file_prefixes=_NOT_CALLER)


@plum.dispatch
def _graph_and_order(
    neighbors: SciPy,
    P: Array,
    V: Array,
    nbr: Array,
    nbr_dir: Array,
    leaf: Array,
    /,
    *,
    orderer: "MSTOrderer",
    traced: bool,
    present: Array | None,
) -> tuple[Array, Array, Array, Array]:
    """Stage (b) for the host SciPy backend: the NumPy graph.

    Eager only, so ``present`` (traced weights) never reaches it. Checks
    ``traced`` (P *or* V) rather than relying on ``SciPy.knn``: under grad
    w.r.t. velocities alone, P is concrete and the kNN would not notice.
    """
    if traced:
        raise TypeError(SCIPY_TRACED)
    Pn, Vn, *knn = map(np.asarray, (P, V, nbr, nbr_dir, leaf))
    workers = neighbors.workers
    opts = {key: getattr(orderer, key) for key in _HOST_OPTIONS}
    full, blen, in_comp, flip = _host_graph(Pn, Vn, *knn, **opts, workers=workers)
    return tuple(map(jnp.asarray, (full, blen, in_comp, flip)))


@plum.dispatch
def _graph_and_order(
    neighbors: AbstractNeighborSearch,
    P: Array,
    V: Array,
    nbr: Array,
    nbr_dir: Array,
    leaf: Array,
    /,
    *,
    orderer: "MSTOrderer",
    traced: bool,
    present: Array | None,
) -> tuple[Array, Array, Array, Array]:
    """Stage (b) for a JAX backend: the pure-JAX graph. Traceable.

    ``present`` (from traced weights, so only on the traced branch) masks the
    zero-weight tracers out of the graph, as the size-bucket padding is.

    No host callback: ``_jax_graph``, padded to a size bucket when eager.
    Returns ``(full, blen, in_comp, flip)``: the backbone's tracer indices
    (padded by repeating the last), its length, the tracers kept, and whether
    to flip.
    """
    n = P.shape[0]
    opts = {key: getattr(orderer, key) for key in _GRAPH_STATIC if key != "connect"}
    # Static jit arguments must hash: plain floats (also, 3 and 3.0 share code).
    gcfg = {
        key: val if val is None or key in _NOT_FLOAT else float(val)
        for key, val in opts.items()
    }
    gcfg["connect"] = orderer.on_disconnected == "connect"
    why = (orderer.k, orderer.jump_cap, orderer.sever_cos_threshold)
    # Exact power-of-two scaling before any padding, so neither the
    # geometry nor the far padding rows can overflow float32.
    scale = pow2_scale(P, None)
    P_g = P / scale
    if traced or _traced(nbr):
        real = jnp.ones(n, bool) if present is None else present
        full, blen, in_comp, flip, n_comp = _jax_graph(
            P_g,
            V,
            nbr,
            nbr_dir,
            leaf,
            real,
            scale,
            **gcfg,  # type: ignore[arg-type]  # keywords from _GRAPH_STATIC
        )
        if orderer.on_disconnected == "raise":
            msg = _disconnected_message("multiple", *why)
            full = eqx.error_if(full, n_comp != 1, msg)
        elif orderer.on_disconnected == "warn":
            jax.debug.callback(
                functools.partial(
                    _warn_if_disconnected,
                    k=orderer.k,
                    jump_cap=orderer.jump_cap,
                    sever_cos_threshold=orderer.sever_cos_threshold,
                ),
                n_comp,
            )
    else:
        # Eager: pad to a size bucket so track lengths share compiled
        # code; padded rows are far away, edgeless and not "real".
        nb = bucket(n)
        pad = nb - n
        Pp = jnp.concat([P_g, far_rows(P_g, pad)])
        Vp = jnp.concat([V, jnp.zeros((pad, V.shape[1]), V.dtype)])

        def padded(a: jax.Array) -> jax.Array:
            fill = jnp.full((pad, *a.shape[1:]), nb, a.dtype)
            return jnp.concat([a, fill])

        real = jnp.arange(nb) < n
        full, blen, in_comp, flip, n_comp = _jax_graph_jit(
            Pp,
            Vp,
            padded(nbr),
            padded(nbr_dir),
            padded(leaf),
            real,
            scale,
            **gcfg,
        )
        full, in_comp = full[:n], in_comp[:n]
        if int(n_comp) != 1 and orderer.on_disconnected in ("raise", "warn"):
            msg = _disconnected_message(int(n_comp), *why)
            if orderer.on_disconnected == "raise":
                raise ValueError(msg)
            warnings.warn(msg, skip_file_prefixes=_NOT_CALLER)
    return full, blen, in_comp, flip


class MSTOrderer(AbstractOrderer):
    """Order tracers along the MST longest-path backbone.

    The MST is found in ``init``, so ``step`` and ``run`` leave the State
    unchanged and ignore the data they are given.

    Parameters
    ----------
    k
        Number of nearest neighbours for the kNN graph. Raise it (to 32 or 48) for
        a well-sampled curve that crosses itself, above all with
        ``sever_cos_threshold`` or in a `~phasecurvefit.bootstrap`: at a crossing
        some neighbours lie on the other branch, and a resample repeats tracers.
        On a small or contaminated sample a larger ``k`` can bridge separate parts
        of the curve.
    jump_cap
        Edges longer than this (spatially) are severed before building the MST.
        Should exceed the typical inter-tracer spacing but stay below the
        loop-opening / arm-separation scale.
    velocity_weight
        Mechanism 1. If ``> 0``, edge weights become
        ``||dq|| + velocity_weight * (1 - cos(v_i, v_j))``. ``0`` (default) is
        pure spatial and never reads velocities. See ``nan_policy`` for
        missing velocities. ``velocity_weight`` is a length, in the units of
        the positions; ``velocity_factor`` is the unit-free form.
    velocity_factor
        Mechanism 1 without units: the same penalty with
        ``velocity_weight = velocity_factor * L``, where ``L`` is the median
        length of the kNN edges. So it means the same at any scale and in any
        unit. It adds to ``velocity_weight`` if both are set. ``0`` (default)
        is off. At a crossing the edges between the branches can be much
        shorter than ``L``; a penalty that adds a length, not one that
        multiplies the edge's own length, is what keeps them out of the tree.
    sever_cos_threshold
        Mechanism 2. If not ``None``, edges with ``cos(v_i, v_j)`` below this are
        severed (e.g. ``0.0`` cuts anti-parallel arms).

        For mechanisms 1 and 2, a stationary (zero-velocity) tracer has no
        direction to compare, and any cosine it is given lets it bridge two
        close, anti-parallel arms. So it joins the graph only as a leaf, by
        its shortest kNN edge (within ``jump_cap``) to a tracer that has a
        direction: a leaf cannot join two components. Many of them close
        together (~10% of a tight hairpin at ``k=6``) still remove the edges
        that ran through them and can fragment an arm; raise ``k`` then.
    orient_by_velocity
        Mechanism 3. If ``True``, flip the ordering so ``gamma`` increases along
        the mean velocity.
    on_disconnected
        Policy when the graph splits into multiple components (a gap in the
        path, or a ``jump_cap``/``sever_cos_threshold`` that is too tight):
        ``"raise"`` (default), ``"warn"`` (order the largest component, warn,
        leave the rest unvisited), ``"largest"`` (same, silently), or
        ``"connect"`` (join the pieces along their shortest links and order
        everything; the bridge links ignore ``jump_cap`` and velocity severing,
        which is what split the graph). ``"connect"`` always finds the bridging
        links with the exact kd-tree (``exclude`` query), whichever ``neighbors``
        backend is set.
    edge_clip_sigma
        Optional outlier rejection by MST edge length. If not ``None``, robustly
        sigma-clip the backbone's *spatial* edge lengths in log space: cut edges
        longer than ``median * exp(edge_clip_sigma * 1.4826 * MAD(log L))``
        (never shorter than twice the median), split off the small components
        this isolates, and repeat (see ``edge_clip_max_iters``). Interlopers the
        MST threads in along one long edge fall away and are left unvisited
        (``indices == -1``); the rest of the track is kept and reconnected
        (bridged again under ``on_disconnected="connect"`` if a rejected
        interloper was what joined two pieces; otherwise the largest is kept), so a
        sparse but continuous tail is not rejected. ``None`` (default) disables
        clipping. Lower ``edge_clip_sigma`` clips more aggressively.
    edge_clip_max_iters
        Maximum sigma-clip iterations (default 5). Ignored when
        ``edge_clip_sigma`` is ``None``.
    neighbors
        The exact kNN backend (``phasecurvefit.neighbors``). ``None`` (default)
        picks per call: ``SciPy()`` when the inputs are concrete (fastest on
        CPU, no compilation) and ``BucketKDTree()`` when they are traced by
        jit/vmap/grad. Or pin one: ``BucketKDTree()`` (JAX-native, traceable;
        compiles once per size bucket), ``BruteForce()``, ``JaxKD()`` (optional
        dependency), or ``SciPy(workers=-1)`` (host-only: it raises inside
        jit/vmap/grad, even on arrays a jitted function captures). With
        equidistant neighbours SciPy and
        ``BucketKDTree`` may pick differently, so the default's eager and
        traced orderings can differ on tied (e.g. grid) data; pin a backend if
        that matters.
    nan_policy
        What to do with a NaN velocity when a mechanism reads velocities
        (``velocity_weight > 0``, ``velocity_factor > 0``,
        ``sever_cos_threshold`` or
        ``orient_by_velocity``). The pure-spatial default never reads them, so
        never raises.

        ``"raise"`` (default) raises ``ValueError`` (under ``jit``, a
        ``jax.errors.JaxRuntimeError`` whose message omits the counts and the
        first offending index, which are not known at trace time). ``"omit"``
        treats NaN as a missing measurement (catalogues often lack radial
        velocities): for mechanisms 1 and 2 it joins the graph as a leaf, like
        a stationary tracer, and mechanism 3 skips it. That is an opt-in, not a
        safe default: the leaf goes to the spatially nearest tracer with a
        direction, which on two close arms can be the other arm.

        A zero velocity is data (a stationary tracer), not missing. An
        infinite one is neither, so it raises under either policy.

    Notes
    -----
    ``weights``: a tracer with weight 0 is left out of the tree, so it cannot
    join two pieces or split the graph, and it stays unvisited, also in
    ``project`` on ``params(state)``. The tree is built from geometry alone,
    so any positive weights give the same ordering as none.

    ``position_errors`` and ``velocity_errors`` are validated and carried on
    the result; the MST does not use them.

    Examples
    --------
    Order a simple 2D stream using the MST backbone:

    >>> import jax.numpy as jnp
    >>> import phasecurvefit as pcf

    >>> positions = {
    ...     "x": jnp.array([0.0, 1.0, 2.0, 3.0, 4.0]),
    ...     "y": jnp.array([0.0, 0.5, 1.0, 1.5, 2.0]),
    ... }
    >>> velocities = {"x": jnp.ones(5), "y": jnp.full(5, 0.5)}

    >>> orderer = pcf.orderers.MSTOrderer(k=10, jump_cap=3.0)
    >>> result = pcf.order(positions, velocities, orderer)
    >>> result.indices
    Array([4, 3, 2, 1, 0], dtype=int32)

    For near-closed loops where the velocity field reverses, use
    ``velocity_weight`` to penalize edges between opposite-moving arms:

    >>> # Synthetic near-closed loop (two arms moving in opposite directions)
    >>> theta = jnp.linspace(0, 2 * jnp.pi, 100)
    >>> positions = {"x": jnp.cos(theta), "y": jnp.sin(theta)}
    >>> # Velocity tangent to the circle, but reversing at the crossing
    >>> velocities = {"x": -jnp.sin(theta), "y": jnp.cos(theta)}

    Use ``velocity_weight`` to down-weight edges between opposite-moving regions:

    >>> orderer = pcf.orderers.MSTOrderer(k=10, jump_cap=2.0, velocity_weight=1.0)
    >>> result = pcf.order(positions, velocities, orderer)
    >>> result.n_visited > 0  # Most points ordered
    Array(True, dtype=bool)

    Alternatively, use ``sever_cos_threshold`` to explicitly cut edges where
    velocities are anti-parallel:

    >>> orderer = pcf.orderers.MSTOrderer(k=10, jump_cap=2.0, sever_cos_threshold=0.0)
    >>> result = pcf.order(positions, velocities, orderer)

    The result includes a ``backbone`` polyline (the MST longest path) that
    ``__call__`` uses for smooth interpolation:

    >>> result.backbone is not None
    True
    >>> result.backbone["x"].shape
    (100,)

    Orient the ordering to increase along the mean velocity using
    ``orient_by_velocity``:

    >>> orderer = pcf.orderers.MSTOrderer(k=10, jump_cap=2.0, orient_by_velocity=True)
    >>> result = pcf.order(positions, velocities, orderer)

    Reject an interloper by MST edge length with ``edge_clip_sigma``. Here a lone
    point sits far off an otherwise clean line; clipping leaves it unvisited:

    >>> xs = jnp.concat([jnp.linspace(0.0, 9.0, 40), jnp.array([30.0])])
    >>> ys = jnp.concat([jnp.zeros(40), jnp.array([30.0])])
    >>> pos = {"x": xs, "y": ys}
    >>> vel = {"x": jnp.ones(41), "y": jnp.zeros(41)}
    >>> clipper = pcf.orderers.MSTOrderer(k=10, jump_cap=50.0, edge_clip_sigma=3.0)
    >>> result = pcf.order(pos, vel, clipper)
    >>> int(result.n_skipped)  # the lone interloper is rejected
    1

    """

    k: int = eqx.field(static=True, default=16)
    jump_cap: float = eqx.field(static=True, default=3.0)
    velocity_weight: float = eqx.field(static=True, default=0.0)
    velocity_factor: float = eqx.field(static=True, default=0.0)
    sever_cos_threshold: float | None = eqx.field(static=True, default=None)
    orient_by_velocity: bool = eqx.field(static=True, default=False)
    on_disconnected: OnDisconnected = eqx.field(static=True, default="raise")
    edge_clip_sigma: float | None = eqx.field(static=True, default=None)
    edge_clip_max_iters: int = eqx.field(static=True, default=5)
    neighbors: AbstractNeighborSearch | None = eqx.field(static=True, default=None)
    nan_policy: NanPolicy = eqx.field(static=True, default="raise")

    def __check_init__(self) -> None:
        """Reject invalid configuration early, at construction."""
        allowed = get_args(OnDisconnected)
        if self.on_disconnected not in allowed:
            msg = (
                f"on_disconnected must be one of {allowed}; "
                f"got {self.on_disconnected!r}."
            )
            raise ValueError(msg)
        check_nan_policy(self.nan_policy)
        if self.velocity_weight < 0.0:
            # Only ``> 0.0`` engages the phase-space edge weights, so a negative
            # value would do nothing at all -- and would make ``velocity_aware``
            # read False on an orderer the caller thought used velocity.
            msg = f"velocity_weight must be >= 0, got {self.velocity_weight}."
            raise ValueError(msg)
        if self.velocity_factor < 0.0:  # same reasoning as velocity_weight
            msg = f"velocity_factor must be >= 0, got {self.velocity_factor}."
            raise ValueError(msg)
        if self.edge_clip_sigma is not None and self.edge_clip_sigma <= 0:
            msg = f"edge_clip_sigma must be positive, got {self.edge_clip_sigma}."
            raise ValueError(msg)
        if self.edge_clip_max_iters < 1:
            msg = f"edge_clip_max_iters must be >= 1, got {self.edge_clip_max_iters}."
            raise ValueError(msg)
        if self.neighbors is not None and not isinstance(
            self.neighbors, AbstractNeighborSearch
        ):
            msg = (  # type: ignore[unreachable]  # runtime guard on a mistyped field
                "neighbors must be a phasecurvefit.neighbors backend instance, "
                f"e.g. pcf.neighbors.SciPy(); got {self.neighbors!r}."
            )
            raise TypeError(msg)

    @property
    def _splits_directionless(self) -> bool:
        """Whether a velocity mechanism reads directions (mechanisms 1, 2)."""
        return _graph.reads_direction(
            self.velocity_weight, self.velocity_factor, self.sever_cos_threshold
        )

    @property
    def _velocity_users(self) -> str:
        """Name the enabled mechanisms that read velocities ("" if none)."""
        on = (
            ("velocity_weight", self.velocity_weight > 0.0),
            ("velocity_factor", self.velocity_factor > 0.0),
            ("sever_cos_threshold", self.sever_cos_threshold is not None),
            ("orient_by_velocity", self.orient_by_velocity),
        )
        return " and ".join(name for name, enabled in on if enabled)

    def _resolve_neighbors(self, traced: bool, /) -> AbstractNeighborSearch:  # noqa: FBT001
        """Pick the backend: host SciPy when concrete, the JAX kd-tree when traced."""
        if self.neighbors is not None:
            return self.neighbors
        return BucketKDTree() if traced else SciPy()

    def _init(
        self,
        key: PRNGKeyArray,
        q: dict[str, Array],
        p: dict[str, Array],
        prior: AbstractResult | None,
        weights: Float[Array, " N"] | None,
        /,
    ) -> "MSTState":
        """Build the tree and find its backbone: stages (a) and (b).

        A tracer with weight 0 is left out of the tree and stays unvisited; a
        positive weight changes nothing, since the tree is built from geometry
        alone. Concrete weights fit the tree on the present tracers only;
        traced ones mask the absent tracers out of the JAX graph.

        (a) The kNN runs in the ``neighbors`` backend (by default SciPy when
        the inputs are concrete, ``BucketKDTree`` when traced). (b) The graph
        algorithms (MST, components, diameter, edge-clip, bridging) run in pure
        JAX for ``BucketKDTree``, ``BruteForce`` and ``JaxKD``, so they trace
        under ``jax.jit``/``vmap``/``grad`` with no host callback. With
        ``SciPy`` they run eagerly in NumPy/SciPy, and a traced call raises
        ``TypeError``.

        ``on_disconnected="raise"`` raises ``ValueError`` when called eagerly;
        under tracing it is a runtime check (``equinox.error_if``) whose
        message says "multiple components" instead of the count. ``"warn"``
        warns in both cases (through ``jax.debug.callback`` when traced).
        Velocity checks (``nan_policy``) behave the same way.
        """
        present = None if weights is None else weights > 0
        if present is not None and not _traced(present):
            keep = np.flatnonzero(np.asarray(present))
            if keep.size < present.shape[0]:
                sub = self._init(
                    key,
                    {c: v[keep] for c, v in q.items()},
                    {c: v[keep] for c, v in p.items()},
                    prior,
                    None,
                )
                return _scatter_state(sub, keep, present.shape[0])
            present = None
        comps = sorted(q)
        P = _as_float(jnp.stack([q[c] for c in comps], axis=1))
        V = _as_float(jnp.stack([p[c] for c in comps], axis=1))
        n = P.shape[0]
        traced = _traced(P, V, present)
        neighbors = self._resolve_neighbors(traced)

        if n < 2:  # nothing to connect: identity ordering and backbone
            full = jnp.arange(n, dtype=jnp.int32)
            blen = jnp.asarray(n, jnp.int32)
            in_comp = jnp.ones(n, bool)
            flip = jnp.zeros((), bool)
        else:
            # The selection is discrete, so the kNN and graph stages see only
            # stop-gradiented values; gradient flows through the backbone
            # gather below, from the original P.
            P_s = jax.lax.stop_gradient(P)
            V_s = jax.lax.stop_gradient(V)
            if present is not None:  # absent: far away, no neighbour slot taken
                # One row each: identical rows make the kd-tree search quadratic.
                P_s = jnp.where(present[:, None], P_s, far_rows(P_s, n))
            if used := self._velocity_users:  # a mechanism reads velocities
                V_s = check_velocities(
                    {"v": V_s},
                    self.nan_policy,
                    name=f"MSTOrderer ({used})",
                    nan_msg=f"{used} reads velocities, but some are NaN. To treat "
                    f"NaN as a missing velocity pass nan_policy='omit'; or drop or "
                    f"impute those tracers; or disable {used}.",
                )["v"]
            k_eff = min(self.k, n - 1)
            nbr = neighbors.knn(P_s, k_eff)[0]
            nbr_dir, leaf = nbr, nbr[:, 0]  # placeholders: unused unless split
            if self._splits_directionless:
                nbr_dir, leaf = _directed_knn(P_s, V_s, k_eff, neighbors)
            # The graph stage depends on the backend: dispatched.
            full, blen, in_comp, flip = _graph_and_order(
                neighbors,
                P_s,
                V_s,
                nbr,
                nbr_dir,
                leaf,
                orderer=self,
                traced=traced,
                present=present,
            )
        # The oriented backbone. A JAX gather: gradient flows via P.
        cb = P[_orient_backbone(full, blen, flip, jnp)]
        return MSTState(
            backbone=Polyline(
                vertices={c: cb[:, i] for i, c in enumerate(comps)},
                size=jnp.asarray(blen, jnp.int32),
            ),
            flipped=jnp.asarray(flip),
            visited=jnp.asarray(in_comp),
        )

    def _project(
        self,
        state: "MSTState",
        q: dict[str, Array],
        p: dict[str, Array],
        prior: AbstractResult | None,  # noqa: ARG002
        weights: Float[Array, " N"] | None,
        /,
    ) -> OrderingResult:
        """Order tracers by arc length along the backbone: stage (c).

        With the State, the tracers the fit dropped (``edge_clip_sigma``,
        ``on_disconnected="largest"``, weight 0) stay unvisited; with
        ``params(state)``, every tracer is ordered by its nearest vertex. A
        tracer with weight 0 stays unvisited either way.
        """
        check_matching_keys(backbone=state.backbone.vertices, positions=q)
        comps = sorted(q)
        P = _as_float(jnp.stack([q[c] for c in comps], axis=1))
        n = P.shape[0]
        check_fitted_size(state.visited, n)
        in_comp = jnp.ones(n, bool) if state.visited is None else state.visited
        if weights is not None:
            in_comp = in_comp & (weights > 0)
        cb = state.backbone.stacked().astype(P.dtype)  # oriented
        blen, flip = state.backbone.size, state.flipped
        traced = _traced(P, cb, blen, flip, in_comp)
        neighbors = self._resolve_neighbors(traced)
        if isinstance(neighbors, SciPy) and traced:
            raise TypeError(SCIPY_TRACED)

        # The ordering keys are taken along the backbone as the graph found it,
        # then flipped, so ties break exactly as they did. One tracer takes the
        # same path as many: its nearest vertex must not depend on the others.
        P_s, cb_s = jax.lax.stop_gradient((P, cb))
        raw = _orient_backbone(cb_s, blen, flip, jnp)
        if isinstance(neighbors, SciPy):
            b = int(blen)
            idx_np, near_np = _finish_numpy(
                np.asarray(P_s),
                np.asarray(raw)[:b],
                np.asarray(in_comp),
                np.bool_(flip),
                neighbors.workers,
            )
            idx, near = jnp.asarray(idx_np), jnp.asarray(near_np)
        else:
            idx, near = _finish_jax(P_s, raw, blen, in_comp, flip, neighbors)
        chord = _backbone_chord(P, cb, idx, near)
        return OrderingResult(
            positions=q,
            velocities=p,
            indices=idx,
            gamma_range=(-1.0, 1.0),
            backbone={c: cb[:, i] for i, c in enumerate(comps)},
            backbone_size=blen,
            chord=chord,
            # ``orient_by_velocity`` only picks a direction; it does not make
            # the ordering itself velocity-aware.
            velocity_aware=self._splits_directionless,
        )


def _scatter_state(sub: "MSTState", keep: np.ndarray, n: int, /) -> "MSTState":
    """Put a fit on the tracers ``keep`` back in the frame of all ``n``.

    The backbone is padded to ``n`` vertices by repeating its last, and the
    tracers left out are unvisited.
    """
    pad = n - keep.size
    vertices = {
        c: jnp.concat([v, jnp.repeat(v[-1:], pad)])
        for c, v in sub.backbone.vertices.items()
    }
    assert sub.visited is not None  # noqa: S101  # a fit always sets it
    return MSTState(
        backbone=Polyline(vertices=vertices, size=sub.backbone.size),
        flipped=sub.flipped,
        visited=jnp.zeros(n, bool).at[keep].set(sub.visited),
    )


class MSTState(eqx.Module):
    """What an :class:`MSTOrderer` fit learns.

    The backbone is the fitted tracers themselves, so ``project`` places a tracer
    at the chord of its nearest backbone vertex: a chord is quantised to the
    spacing of the fitted tracers, tracers that share a vertex tie (and keep
    their input order), and a tracer beyond an end takes that end's chord, not
    its distance past it. :class:`RidgeOrderer` extrapolates past its ends.

    Attributes
    ----------
    backbone
        The tree's longest path through the tracers, oriented, padded to one
        vertex per tracer by repeating its last real vertex. A fit on one
        tracer has a one-vertex backbone, so ``project`` gives every tracer
        the chord 0.
    flipped
        Whether the backbone was reversed from the order the graph found it
        (``orient_by_velocity``).
    visited
        Which tracers the fit kept, in input order, or ``None`` (from
        ``params``): every tracer.

    """

    backbone: Polyline
    flipped: Bool[Array, ""]
    visited: Bool[Array, " N"] | None = None
