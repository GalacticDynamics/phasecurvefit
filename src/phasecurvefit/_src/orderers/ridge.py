"""The ridge orderer: a backbone along the ridge of the weighted sample density.

Built for density fields -- an image whose pixels enter as samples weighted by
the density there -- but it works on any weighted or unweighted point cloud.

1. *Density*: a Gaussian kernel density estimate of the weighted samples at
   width ``bandwidth``. Smoothing a uniform tube or a blurred line puts the
   ridge of this density on the centre line. By default the bandwidth is
   estimated from the data (see ``RidgeOrderer``).
2. *Ends*: the two ends of the longest shortest path, by length, through the
   dense core (density at least ``core`` times its peak). Ranking the ends by
   the ridge cost below instead would pick a faint sample on the *side* of the
   track, since reaching one costs about ``1 / density**2``.
3. *Ridge path*: the shortest path between the ends on the ``k``-nearest-
   neighbour graph, with each edge costing its length over the squared density
   averaged over its two ends, so the path follows the ridge.
4. *Trim*: the path runs out through the faint ends of the track; it is cut
   where the density along it first and last reaches ``trim`` times its median.
   For a blurred line the density at the true end is half the interior value,
   so ``trim=0.5`` is the half-maximum end.
5. *Backbone*: the path, smoothed over ``bandwidth / 2`` of arc length and
   resampled to 512 vertices evenly spaced in arc length. Every sample is
   ordered by its arc-length position along it (``chord``).

Velocities are not used, so ``velocity_aware`` is ``False`` and the direction
along the curve is arbitrary. The backbone seeds a SOM well:
``RidgeOrderer() | SOMOrderer()``.

Everything is JAX with fixed shapes, so ``order()`` traces under ``jit``,
``vmap`` and ``grad``. The backbone is found from ``stop_gradient``-ed data;
only the projection onto it is differentiable, so the gradient of a sample's
chord with respect to its position is the unit tangent of the backbone there.
"""

__all__: tuple[str, ...] = ("RidgeOrderer", "RidgeState")

import dataclasses
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jaxknn
import numpy as np
from jax.scipy.special import ndtr
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from .base import AbstractOrderer, order_by_chord, static_scalar, ustrip_scalar
from .result import OrderingResult, Polyline
from phasecurvefit._src.abstract_result import AbstractResult
from phasecurvefit._src.checks import check_matching_keys
from phasecurvefit._src.custom_types import FSz0
from phasecurvefit._src.graph._clip import _median
from phasecurvefit._src.neighbors import BucketKDTree

# The density step pairs every sample with every other, so its cost grows as
# the square of the number of samples. Pixels much finer than the bandwidth add
# nothing to the density, so the backbone is found on a subsample and every
# sample is projected onto it. The bandwidth estimate, whose first guess is
# wide, uses a smaller one.
# ponytail: fixed caps; scale them with the number of samples per bandwidth if
# very wide streams need a finer backbone.
_N_RIDGE = 10_000
_N_ESTIMATE = 2000
# Vertices of the returned backbone, evenly spaced in arc length: a static
# shape, whatever the length of the ridge path.
_N_BACKBONE = 512
# Rows of the density computed at once: bounds memory at _BLOCK * m.
_BLOCK = 256


class RidgeOrderer(AbstractOrderer):
    """Order samples along the ridge of their weighted density.

    Parameters
    ----------
    bandwidth
        Width of the Gaussian kernel for the density estimate, in position
        units: roughly the half-width of the track. Too small and the ridge
        follows noise or pixel structure; too large and it cuts bends.
        ``None`` (default) estimates it from the data. It starts at a tenth of
        the data's extent, finds the backbone, sets the bandwidth to the
        weighted RMS distance of the samples from the backbone, and repeats
        until that changes by less than 2%, for at most 10 rounds. The estimate
        runs on a random subsample of at most 2000 samples, and is never below
        their median nearest-neighbour spacing.
    k
        Neighbours each sample links to in the graph the ridge path runs on.
    core
        Density, as a fraction of its peak, above which a sample can be an end.
    trim
        The backbone is cut where the density along it falls below this
        fraction of its median.

    Notes
    -----
    The ends are found to within about ``bandwidth``: the longest path through
    the core starts at its far corner, off the ridge, and a uniform image's
    round caps hold more density than a blurred line's ends, so ``trim`` stops
    a little past them. A higher ``core`` narrows the core around the ridge,
    but too high a value splits it at any gap in the track, and then the
    backbone covers only one side of the gap.

    Past 10 000 samples the backbone is found on a random subsample of 10 000
    (a fixed key), drawn from the samples with positive weight, and every
    sample is then projected onto it. Pixels much finer than the bandwidth add
    nothing to the density, and the full set would pair every pixel with every
    other.

    With two or more samples the returned ``backbone`` has 512 vertices,
    evenly spaced in arc length; with fewer it is the samples themselves. The
    inputs are padded to a size bucket (as
    :class:`~phasecurvefit.neighbors.BucketKDTree` does), so eager calls with
    a different number of samples in the same bucket reuse the compiled ridge
    code. Under an outer ``jit`` each number of samples is its own trace.

    ``weights`` are multiplicities: the density counts a sample of weight
    ``w`` like ``w`` copies of it. A sample of weight 0 is left out of the fit
    and stays unvisited, with a NaN chord. That equals deleting the sample,
    except where a random subsample is drawn: past 10 000 samples, or past 2000
    with an estimated ``bandwidth``, deleting samples changes the draw, so the
    backbone can differ slightly. ``position_errors`` and
    ``velocity_errors`` are validated and carried on the result; the ridge
    does not use them.

    Examples
    --------
    An image of a blurred arc: each pixel is a sample weighted by its density.

    >>> import jax.numpy as jnp
    >>> import phasecurvefit as pcf
    >>> g = jnp.linspace(-1.5, 1.5, 61)
    >>> X, Y = jnp.meshgrid(g, g)
    >>> R = jnp.hypot(X, Y)
    >>> image = jnp.exp(-((R - 1.0) ** 2) / (2 * 0.1**2)) * (Y > 0)
    >>> keep = image.ravel() > 0.05
    >>> pos = {"x": X.ravel()[keep], "y": Y.ravel()[keep]}
    >>> vel = {"x": jnp.zeros_like(pos["x"]), "y": jnp.zeros_like(pos["y"])}
    >>> result = pcf.order(
    ...     pos,
    ...     vel,
    ...     pcf.orderers.RidgeOrderer(),
    ...     weights=image.ravel()[keep],
    ... )
    >>> radius = jnp.hypot(result.backbone["x"], result.backbone["y"])
    >>> bool(jnp.median(jnp.abs(radius - 1.0)) < 0.03)
    True

    """

    bandwidth: float | FSz0 | None = eqx.field(default=None, converter=static_scalar)
    k: int = eqx.field(static=True, default=8)
    core: float = eqx.field(static=True, default=0.2)
    trim: float = eqx.field(static=True, default=0.5)

    def __check_init__(self) -> None:
        """Reject invalid configuration at construction."""
        # A Quantity is checked once its unit is stripped (the unxt dispatch
        # rebuilds the orderer with the bare number); anything else must be a
        # positive scalar, including a 0-d array.
        bw = self.bandwidth
        if isinstance(bw, jax.core.Tracer):
            # A traced bandwidth (under ``jit`` or ``vmap``) has no value to
            # check: it must be a positive, finite scalar, as for a bare one.
            if bw.ndim != 0:
                msg = f"bandwidth must be a scalar, got shape {bw.shape}."
                raise ValueError(msg)
            return
        if bw is not None and not hasattr(bw, "unit") and np.ndim(bw) != 0:
            msg = f"bandwidth must be a scalar, got shape {np.shape(bw)}."
            raise ValueError(msg)
        # Finite too: an infinite bandwidth would make every sample equally
        # dense, so the ridge would be undefined.
        if bw is not None and not hasattr(bw, "unit") and not 0 < float(bw) < np.inf:
            msg = f"bandwidth must be positive and finite, got {self.bandwidth}."
            raise ValueError(msg)
        if self.k < 1:
            msg = f"k must be at least 1, got {self.k}."
            raise ValueError(msg)
        for name in ("core", "trim"):
            if not 0 < getattr(self, name) <= 1:
                msg = f"{name} must be in (0, 1], got {getattr(self, name)}."
                raise ValueError(msg)

    def _with_usys(self, usys: object, /) -> "RidgeOrderer":
        if self.bandwidth is None:
            return self
        # ``replace`` re-runs ``__check_init__``, so a Quantity bandwidth is
        # checked as positive and finite once stripped, as a bare one is. It is
        # a length, and a Quantity of another dimension raises.
        return dataclasses.replace(
            self,
            bandwidth=ustrip_scalar(self.bandwidth, usys, dimension="length"),  # type: ignore[arg-type]
        )

    def _init(
        self,
        key: PRNGKeyArray,
        q: dict[str, Array],
        p: dict[str, Array],  # noqa: ARG002
        prior: AbstractResult | None,  # noqa: ARG002
        weights: Float[Array, " N"] | None,
        /,
    ) -> "RidgeState":
        """Find the backbone (steps 1-5 of the module docstring)."""
        comps, pts = _stack(q)
        n, dtype = pts.shape[0], pts.dtype
        w = jnp.ones(n, dtype) if weights is None else weights.astype(dtype)
        if n < 2:  # nothing to connect: the backbone is the samples themselves
            bb = pts
            # Nothing is estimated from fewer than 2 samples: NaN, not a made-up 1.
            h = jnp.asarray(
                jnp.nan if self.bandwidth is None else self.bandwidth, dtype
            )
        else:
            # Pad to a size bucket with far, weightless samples, so a new n in
            # the same bucket reuses the compiled ridge kernel. ponytail: the
            # few padding ops still compile per n; jit them on m if that shows.
            # Work at unit scale (see _unit_scale).
            centre, scale = _unit_scale(pts, w)
            x = (pts - centre) / scale
            m = jaxknn.bucket(n)
            pad = jaxknn.far_rows(jax.lax.stop_gradient(x), m - n)
            bw = (
                None
                if self.bandwidth is None
                else jnp.asarray(self.bandwidth, dtype) / scale
            )
            bb, h = _ridge(
                jnp.concat([x, pad]),
                jnp.concat([w, jnp.zeros(m - n, dtype)]),
                jnp.arange(m) < n,
                bw,
                key,
                k=self.k,
                core=self.core,
                trim=self.trim,
            )
            bb, h = bb * scale + centre, h * scale
        backbone = Polyline(
            vertices={c: bb[:, i] for i, c in enumerate(comps)},
            size=jnp.asarray(bb.shape[0], jnp.int32),
        )
        return RidgeState(backbone=backbone, bandwidth=h)

    def _project(
        self,
        state: "RidgeState",
        q: dict[str, Array],
        p: dict[str, Array],
        prior: AbstractResult | None,  # noqa: ARG002
        weights: Float[Array, " N"] | None,
        /,
    ) -> OrderingResult:
        """Order samples by their arc length along the backbone (``chord``).

        A sample with weight 0 stays unvisited, with a NaN chord.
        """
        check_matching_keys(backbone=state.backbone.vertices, positions=q)
        comps, pts = _stack(q)
        n = pts.shape[0]
        bb = state.backbone.stacked().astype(pts.dtype)
        if bb.shape[0] < 2:  # static: a backbone of at most one vertex
            chord = jnp.zeros(n, pts.dtype)
        else:
            centre, scale = _unit_scale(bb)
            x = (pts - centre) / scale
            m = jaxknn.bucket(n)
            pad = jaxknn.far_rows(jax.lax.stop_gradient(x), m - n)
            chord = _project_onto((bb - centre) / scale, jnp.concat([x, pad]))[0]
            chord = chord[:n] * scale
        indices, chord = order_by_chord(chord, weights)
        return OrderingResult(
            positions=q,
            velocities=p,
            indices=indices,
            gamma_range=(-1.0, 1.0),
            backbone={c: bb[:, i] for i, c in enumerate(comps)},
            chord=chord,
            velocity_aware=False,
        )


class RidgeState(eqx.Module):
    """What a :class:`RidgeOrderer` fit learns.

    Attributes
    ----------
    backbone
        The ridge, 512 vertices evenly spaced in arc length (as many as there
        are samples, when fewer than 2). ``project`` measures the chord along this
        polyline, which is up to about 0.2% shorter than the smooth path it was
        resampled from. The state is only a backbone, so ``project`` takes any
        number of tracers, as ``params`` does. A state fit on one tracer has a
        one-vertex backbone, so every tracer projects to the chord 0.
    bandwidth
        The bandwidth used, estimated or given. NaN with fewer than 2 samples
        and no bandwidth given, since nothing was estimated.

    """

    backbone: Polyline
    bandwidth: FSz0


def _stack(q: dict[str, Array], /) -> tuple[list[str], Float[Array, "n d"]]:
    """Sorted component names and the positions as an ``(n, d)`` float array.

    The positions' float dtype: float32 positions stay float32 under 64-bit
    JAX, and integer positions (pixel indices) become floats so the chord is
    not truncated.
    """
    comps = sorted(q)
    dtype = jnp.result_type(*(q[c] for c in comps), float)
    return comps, jnp.stack([jnp.asarray(q[c], dtype) for c in comps], 1)


def _unit_scale(
    pts: Float[Array, "n d"], w: Float[Array, " n"] | None = None, /
) -> tuple[Float[Array, " d"], Float[Array, ""]]:
    """Return the corner and a power-of-two scale of ``pts``, for unit scale.

    In float32 the far padding's squared distances overflow for data near
    1e17, and ``h**2`` underflows near 1e-19. Both are constants (no
    gradient), so the chord's gradient is still the unit tangent.

    With weights ``w``, zero-weight samples count as dropped (as in
    ``_subsample``): a far one must not squash the rest. All-zero weights
    keep every sample.
    """
    # The corner and a power-of-two scale keep a pixel grid exact, so ties
    # between neighbours do not move with the data's extent.
    fixed = jax.lax.stop_gradient(pts)
    on = jnp.ones(pts.shape[0], bool) if w is None else (w > 0) | ~jnp.any(w > 0)
    corner = jnp.min(jnp.where(on[:, None], fixed, jnp.inf), axis=0)
    top = jnp.max(jnp.where(on[:, None], fixed, -jnp.inf), axis=0)
    extent = jnp.max(top - corner)
    return corner, jnp.where(extent > 0, 2.0 ** jnp.ceil(jnp.log2(extent)), 1.0)


@partial(jax.jit, static_argnames=("k", "core", "trim"))
def _ridge(
    pts: Float[Array, "m d"],
    w: Float[Array, " m"],
    valid: Bool[Array, " m"],
    bandwidth: Float[Array, ""] | None,
    key: PRNGKeyArray,
    /,
    *,
    k: int,
    core: float,
    trim: float,
) -> tuple[Float[Array, "B d"], Float[Array, ""]]:
    """Backbone of ``pts`` and the bandwidth it was found with.

    ``valid`` marks the real samples; the rest are bucket padding (far away and
    weightless). ``bandwidth=None`` estimates it. ``key`` draws the subsamples.
    Jitted once per bucket size.
    """
    pts, w, bandwidth = jax.lax.stop_gradient((pts, w, bandwidth))
    h = (
        _estimate_bandwidth(pts, w, valid, key, k=k, core=core, trim=trim)
        if bandwidth is None
        else bandwidth
    )
    sub, sw, sub_valid = _subsample(pts, w, _N_RIDGE, valid, key)
    graph = _knn(sub, min(k, sub.shape[0] - 1))
    bb = _backbone(sub, sw, sub_valid, h, graph, core=core, trim=trim)
    return bb, h


def _subsample(
    pts: Float[Array, "n d"],
    w: Float[Array, " n"],
    m: int,
    valid: Bool[Array, " n"] | None = None,
    key: PRNGKeyArray | None = None,
    /,
) -> tuple[Float[Array, "s d"], Float[Array, " s"], Bool[Array, " s"]]:
    """``min(n, m)`` samples, drawn at random from those with positive weight.

    Gumbel top-k with ``key`` (default ``jr.key(0)``), so the draw is
    reproducible and does not alias with an image's rows the way a stride can.
    Each sample's Gumbel draw depends on its index alone, not on ``n``, so
    padding the input does not change which real samples are drawn.

    Zero-weight samples, and any slot short of weighted samples, come back as
    padding: far away and marked invalid, as if dropped. Near the data they
    would take real samples' kNN slots and pull the bandwidth estimate. This
    holds at every size, so the padding never changes the answer.
    """
    n = pts.shape[0]
    valid = jnp.ones(n, bool) if valid is None else valid
    if n > m:  # static
        key = jr.key(0) if key is None else key
        g = jax.vmap(lambda i: jr.gumbel(jr.fold_in(key, i), dtype=pts.dtype))(
            jnp.arange(n)
        )
        score = jnp.where(valid, jnp.where(w > 0, g, g - 1e3), -jnp.inf)
        idx = jnp.sort(jax.lax.top_k(score, m)[1])
        pts, w, valid = pts[idx], w[idx], valid[idx]
    keep = valid & (w > 0)
    anchor = jnp.where(keep[:, None], pts, pts[jnp.argmax(keep)])
    far = jaxknn.far_rows(anchor, pts.shape[0])
    return jnp.where(keep[:, None], pts, far), w, keep


def _density(
    pts: Float[Array, "m d"],
    w: Float[Array, " m"],
    h: Float[Array, ""],
    valid: Bool[Array, " m"] | None = None,
    /,
) -> Float[Array, " m"]:
    """Weighted Gaussian KDE at every sample, from neighbours within ``3 h``.

    Brute force, ``_BLOCK`` rows at a time. Normalized to a peak of 1. Floored
    above 0 so a zero-weight sample far from the rest gives a finite, if huge,
    ridge cost rather than a division by 0.
    """
    tiny = jnp.finfo(pts.dtype).tiny ** 0.25  # type: ignore[no-untyped-call]
    cut = 9 * h * h

    # Scale the weights to a peak of 1 first: tiny weights would otherwise all
    # underflow in the sum, and 0 / 0 below would make every depth NaN.
    w = w / jnp.max(w)

    def row(p: Float[Array, " d"]) -> Float[Array, ""]:
        d2 = jnp.sum((pts - p) ** 2, -1)
        return jnp.sum(jnp.where(d2 <= cut, w * jnp.exp(-0.5 * d2 / h**2), 0.0))

    depth = jax.lax.map(row, pts, batch_size=_BLOCK)
    # Padding gets the floor: it never joins the dense core, however wide h is.
    if valid is not None:
        depth = jnp.where(valid, depth, 0.0)
    return jnp.maximum(depth / depth.max(), tiny)


def _knn(
    pts: Float[Array, "m d"], k: int, /
) -> tuple[Float[Array, "m k"], Int[Array, "m k"]]:
    """Find the ``k`` nearest other samples of each (self excluded by index)."""
    idx, dist = BucketKDTree().knn(pts, k)
    return dist, idx


def _shortest_paths(
    n: int,
    src: Int[Array, " e"],
    dst: Int[Array, " e"],
    wt: Float[Array, " e"],
    source: Int[Array, ""],
    /,
) -> tuple[Float[Array, " n"], Int[Array, " n"]]:
    """Bellman-Ford distances and predecessors from ``source``.

    Arcs of infinite weight are absent. A predecessor changes only on a strict
    improvement, to the lowest-numbered arc achieving it, so ties break the
    same way every time. ``pred[v] == v`` for ``source`` and unreached ``v``.
    """
    e = src.shape[0]
    arcs = jnp.arange(e)
    dist0 = jnp.full(n, jnp.inf, wt.dtype).at[source].set(0.0)

    def body(
        c: tuple[Array, Array, Array],
    ) -> tuple[Array, Array, Array]:
        dist, pred, _ = c
        cand = dist[src] + wt
        new = jax.ops.segment_min(cand, dst, n)
        better = new < dist
        arc = jax.ops.segment_min(jnp.where(cand == new[dst], arcs, e), dst, n)
        pred = jnp.where(better, src[jnp.minimum(arc, e - 1)], pred)
        return jnp.where(better, new, dist), pred, jnp.any(better)

    dist, pred, _ = jax.lax.while_loop(
        lambda c: c[2], body, (dist0, jnp.arange(n), jnp.ones((), bool))
    )
    return dist, pred


def _ridge_path(
    depth: Float[Array, " m"],
    graph: tuple[Float[Array, "m k"], Int[Array, "m k"]],
    /,
    *,
    core: float,
) -> tuple[Int[Array, " m"], Int[Array, ""]]:
    """Sample indices of the ridge path between the two ends of the core.

    Padded to length ``m`` by repeating the last vertex, with the path's size.
    """
    ndist, nbr = graph
    n, k = nbr.shape
    rows = jnp.repeat(jnp.arange(n), k)
    cols = nbr.ravel()
    # Coincident samples would give zero-length edges.
    ell = jnp.maximum(ndist.ravel(), jnp.finfo(ndist.dtype).eps)  # type: ignore[no-untyped-call]
    src, dst = jnp.concat([rows, cols]), jnp.concat([cols, rows])
    ell = jnp.concat([ell, ell])

    # Ends: two-pass longest path, by length, within the core around the peak.
    in_core = depth >= core
    core_len = jnp.where(in_core[src] & in_core[dst], ell, jnp.inf)
    d0, _ = _shortest_paths(n, src, dst, core_len, jnp.argmax(depth))
    a = jnp.argmax(jnp.where(jnp.isfinite(d0), d0, -1))
    da, _ = _shortest_paths(n, src, dst, core_len, a)
    b = jnp.argmax(jnp.where(jnp.isfinite(da), da, -1))

    # Ridge path between them: edge cost = length / (mean of the end densities)^2.
    cost = ell / (0.5 * (depth[src] + depth[dst])) ** 2
    _, pred = _shortest_paths(n, src, dst, cost, a)  # pred[a] == a
    _, rev = jax.lax.scan(lambda cur, _: (pred[cur], cur), b, None, length=n)
    size = jnp.argmax(rev == a) + 1
    path = rev[jnp.maximum(size - 1 - jnp.arange(n), 0)]
    return path, size


def _smooth(
    raw: Float[Array, "m d"], sigma: Float[Array, ""], /
) -> Float[Array, "m d"]:
    """Gaussian smoothing of the rows of ``raw``, ``mode="nearest"``.

    ``raw`` holds a path padded by repeating its last vertex, so the padding
    acts as the nearest-mode extension past that end. Each weight is the
    Gaussian integrated over its unit bin (a CDF difference), so the result is
    exact for any ``sigma > 0`` and needs no window. Written in differences,
    ``out[i] = raw[i] + sum_j (raw[j] - raw[j+1]) E(j - i)`` with
    ``E(o) = Phi((o + 1/2) / sigma) - [o >= 0]``, and done by FFT.
    """
    n = raw.shape[0]
    nfft = 1 << (2 * n).bit_length()
    diff = raw[:-1] - raw[1:]  # 0 past the end of the path
    lag = jnp.arange(nfft)
    lag = jnp.where(lag < nfft // 2, lag, lag - nfft)  # signed i - j
    kern = ndtr((0.5 - lag) / sigma) - (lag <= 0)
    conv = jnp.fft.irfft(
        jnp.fft.rfft(diff, nfft, axis=0) * jnp.fft.rfft(kern, nfft)[:, None],
        nfft,
        axis=0,
    )
    return raw + conv[:n]


def _smooth_path(
    raw: Float[Array, "m d"], size: Int[Array, ""], h: Float[Array, ""], /
) -> Float[Array, "B d"]:
    """Smooth the path ``raw[:size]`` into a backbone.

    ``raw`` is padded past ``size`` by repeating its last vertex. Returns
    ``_N_BACKBONE`` vertices, evenly spaced in arc length. A path of one vertex
    gives a backbone of that vertex.
    """
    ar = jnp.arange(raw.shape[0])
    step = jnp.linalg.norm(raw[1:] - raw[:-1], axis=1)
    med = _median(step, ar[:-1] < size - 1)
    med = jnp.where(size > 1, med, 1.0)  # no steps to take a median of
    # Capped at the path's own length, so coincident vertices (step 0) do not
    # ask for an astronomically wide kernel. A wider kernel would still bend
    # the backbone a little more; at the cap it is already close to a chord.
    eps = jnp.finfo(raw.dtype).eps  # type: ignore[no-untyped-call]
    sigma = jnp.minimum(0.5 * h / jnp.maximum(med, eps), size)
    smooth = _smooth(raw, sigma)
    smooth = jnp.where((ar < size)[:, None], smooth, smooth[size - 1])

    seg = jnp.linalg.norm(smooth[1:] - smooth[:-1], axis=1)
    s = jnp.concat([jnp.zeros(1, seg.dtype), jnp.cumsum(seg)])
    u = jnp.linspace(0.0, 1.0, _N_BACKBONE, dtype=s.dtype) * s[-1]
    return jax.vmap(lambda c: jnp.interp(u, s, c), in_axes=1, out_axes=1)(smooth)


@jax.jit
def _project_onto(
    bb: Float[Array, "B d"], targets: Float[Array, "t d"], /
) -> tuple[Float[Array, " t"], Float[Array, " t"]]:
    """Each target's arc length along ``bb``, and its distance from it.

    The arc length to the nearest vertex plus the offset along the tangent
    there, so its gradient with respect to the target is that unit tangent. A
    backbone whose vertices all coincide gives every chord 0.
    """
    # Coincident vertices (a one-vertex path) would give a NaN gradient
    # through a norm, so take the root only where the segment is positive.
    sq = jnp.sum(jnp.square(bb[1:] - bb[:-1]), axis=1)
    seg = jnp.where(sq > 0, jnp.sqrt(jnp.where(sq > 0, sq, 1.0)), 0.0)
    u = jnp.concat([jnp.zeros(1, seg.dtype), jnp.cumsum(seg)])
    tangent: Array = jnp.gradient(bb, axis=0)  # type: ignore[assignment]  # one axis: one array
    # The State's backbone is a differentiable input to project. Where
    # vertices coincide the tangent is 0, with no direction to differentiate:
    # keep it 0 with a zero gradient (a norm, or dividing by a floor, gives NaN).
    tsq = jnp.sum(jnp.square(tangent), axis=1, keepdims=True)
    pos = tsq > 0
    tangent = jnp.where(pos, tangent / jnp.sqrt(jnp.where(pos, tsq, 1.0)), 0.0)
    near, dist = BucketKDTree().knn(bb, 1, queries=targets)
    near, dist = near[:, 0], dist[:, 0]
    chord = u[near] + jnp.sum((targets - bb[near]) * tangent[near], -1)
    return chord, dist


def _backbone(
    pts: Float[Array, "m d"],
    w: Float[Array, " m"],
    valid: Bool[Array, " m"],
    h: Float[Array, ""],
    graph: tuple[Float[Array, "m k"], Int[Array, "m k"]],
    /,
    *,
    core: float,
    trim: float,
) -> Float[Array, "B d"]:
    """Run steps 1-5 of the module docstring on ``pts``.

    ``valid`` marks the real samples. Padding gets the floor depth, so it never
    joins the dense core, however wide ``h`` is.
    """
    ar = jnp.arange(pts.shape[0])
    depth = _density(pts, w, h, valid)
    path, size = _ridge_path(depth, graph, core=core)
    d_path = depth[path]
    inside = (ar < size) & (d_path >= trim * _median(d_path, ar < size))
    first = jnp.argmax(inside)
    last = jnp.max(jnp.where(inside, ar, -1))
    raw = pts[path[jnp.minimum(first + ar, last)]]
    return _smooth_path(raw, last - first + 1, h)


def _estimate_bandwidth(
    pts: Float[Array, "n d"],
    w: Float[Array, " n"],
    valid: Bool[Array, " n"] | None = None,
    key: PRNGKeyArray | None = None,
    /,
    *,
    k: int,
    core: float,
    trim: float,
    max_iter: int = 10,
    rtol: float = 0.02,
) -> Float[Array, ""]:
    """Self-consistent bandwidth: the weighted RMS distance from the backbone.

    Starts wide, at a tenth of the data's extent, where the ridge is smooth but
    cuts bends, so the scatter about it overestimates the width; each round
    then shrinks towards the scatter about the ridge it defines. Starting
    narrow instead could lock onto noise or pixel structure. With every sample
    at one point (extent 0) any positive width orders them, and it returns 1.
    """
    pts, w = jnp.asarray(pts), jnp.asarray(w, pts.dtype)
    valid = jnp.ones(pts.shape[0], bool) if valid is None else valid
    # Zero-weight samples count as dropped (see _subsample): not in the extent.
    pos = valid & (w > 0)
    on = (pos | (valid & ~jnp.any(pos)))[:, None]
    hi = jnp.max(jnp.where(on, pts, -jnp.inf), axis=0)
    lo = jnp.min(jnp.where(on, pts, jnp.inf), axis=0)
    extent = jnp.max(hi - lo)
    sub, ws, sub_valid = _subsample(pts, w, _N_ESTIMATE, valid, key)
    ws = ws / jnp.max(ws)  # as in _density: extreme weights over/underflow
    # Floor at the typical gap between distinct samples; duplicates (gap 0)
    # would otherwise allow a zero bandwidth, which the density divides by.
    nn = _knn(sub, 1)[0][:, 0]
    distinct = sub_valid & (nn > 0)
    spacing = jnp.where(jnp.any(distinct), _median(nn, distinct), 1e-3 * extent)
    graph = _knn(sub, min(k, sub.shape[0] - 1))

    def body(c: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        h, _, it = c
        bb = _backbone(sub, ws, sub_valid, h, graph, core=core, trim=trim)
        _, dist = _project_onto(bb, sub)
        h_new = jnp.sqrt(jnp.sum(ws * dist**2) / jnp.sum(ws))
        return jnp.maximum(h_new, spacing), h, it + 1

    def cond(c: tuple[Array, Array, Array]) -> Array:
        h, prev, it = c
        converged = jnp.abs(h - prev) <= rtol * prev
        return (extent > 0) & ((it == 0) | ((it < max_iter) & ~converged))

    h0 = jnp.where(extent > 0, 0.1 * extent, 1.0)
    h, _, _ = jax.lax.while_loop(cond, body, (h0, h0, jnp.array(0)))
    return h
