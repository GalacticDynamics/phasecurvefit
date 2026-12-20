---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# Compile, batch and differentiate with JAX

This guide shows how to use the orderers, and the track fit, under `jit`, `vmap` and
`grad`.

## What traces

- {class}`~phasecurvefit.orderers.LocalFlowOrderer`,
  {class}`~phasecurvefit.orderers.MSTOrderer` and
  {class}`~phasecurvefit.orderers.SOMOrderer` work under `jit`, `vmap` and `grad`,
  on their own and chained ([](som.md)).
- So does the default pipeline, `pcf.order(pos, vel)` with no orderer.
- Calling any result to interpolate along it, `result(gamma)`, traces whichever
  orderer produced it ([](interpolate.md)).
- {meth}`~phasecurvefit.TrackPipeline.fit` and {meth}`~phasecurvefit.TrackPipeline.run`
  trace too, training included. A {class}`~phasecurvefit.FitState` keeps one pytree
  structure for its whole life, so it can go in and out of a compiled function. It
  holds a network, which holds functions as well as arrays, so compile with
  `equinox.filter_jit` rather than `jax.jit`:
  `equinox.filter_jit(lambda key, q, p: pipe.fit(key, q, p))`. Under `jit`, pass
  `num_epochs` to `run`, because its default reads the state's counters. A custom
  normalizer must be a JAX pytree to leave `jit` in the trained network;
  {class}`~phasecurvefit.nn.StandardScalerNormalizer` is one.
  {func}`~phasecurvefit.bootstrap` fits its resamples under `equinox.filter_vmap`,
  so its compile time does not grow with `n_samples`.

{class}`~phasecurvefit.orderers.RidgeOrderer` traces too. Under `grad` only the
projection onto its backbone is differentiable: the backbone is found from the data
with the gradient stopped, so the gradient of a sample's `chord` with respect to its
position is the unit tangent of the backbone there (zero where the backbone has
no length, as when every sample coincides). Under `jit`, `bandwidth` may be a
traced value: it must be a positive, finite scalar, which is checked only when it
is a concrete number.

Through `pcf.order` the chord of an {class}`~phasecurvefit.orderers.MSTOrderer` has a
gradient with respect to the positions, which reaches it through the backbone
vertices. Projecting a fixed state is different: `project` finds each tracer's nearest
backbone vertex, so its chord has no gradient in the positions given to `project`.
The gradient reaches the state's backbone instead.

The examples below use the local-flow walk.

## Compile with `jit`

```{code-cell} python
import jax
import jax.numpy as jnp
import phasecurvefit as pcf


@jax.jit
def order_stream(position, velocity):
    return pcf.order(
        position, velocity, pcf.orderers.LocalFlowOrderer(start_idx=0, metric_scale=1.0)
    )


position = {"x": jnp.array([0.0, 1.0, 2.0, 3.0])}
velocity = {"x": jnp.array([1.0, 1.1, 1.2, 1.3])}

# The first call compiles; later calls with the same shapes reuse it
result = order_stream(position, velocity)
assert result.indices.tolist() == [0, 1, 2, 3]
result.indices
```

`start_idx` is a static field of the orderer, so to pass it as an argument, mark it
static. Each new value then compiles again:

```{code-cell} python
from functools import partial


@partial(jax.jit, static_argnames="start_idx")
def order_from(position, velocity, start_idx):
    return pcf.order(
        position,
        velocity,
        pcf.orderers.LocalFlowOrderer(start_idx=start_idx, metric_scale=1.0),
    )


result = order_from(position, velocity, start_idx=0)
assert result.indices.tolist() == [0, 1, 2, 3]
result.indices
```

## Order many streams with `vmap`

Stack streams of the same length along a leading axis and map over it. The orderer
is static configuration, so close over it and map over the data:

```{code-cell} python
streams_pos = [
    {"x": jnp.array([0.0, 1.0, 2.0])},
    {"x": jnp.array([3.0, 4.0, 5.0])},
    {"x": jnp.array([6.0, 7.0, 8.0])},
]
streams_vel = [
    {"x": jnp.array([1.0, 1.1, 1.2])},
    {"x": jnp.array([1.3, 1.4, 1.5])},
    {"x": jnp.array([1.6, 1.7, 1.8])},
]

stacked_pos = {"x": jnp.stack([s["x"] for s in streams_pos])}
stacked_vel = {"x": jnp.stack([s["x"] for s in streams_vel])}

orderer = pcf.orderers.LocalFlowOrderer(start_idx=0, metric_scale=1.0)
batched_fn = jax.vmap(lambda q, p: pcf.order(q, p, orderer))
results = batched_fn(stacked_pos, stacked_vel)
first = pcf.order(streams_pos[0], streams_vel[0], orderer)
assert bool(jnp.all(results.indices[0] == first.indices))
print(f"Ordered {results.indices.shape[0]} streams")
```

Wrap the batched call in `jit` when you run it repeatedly:

```{code-cell} python
@jax.jit
def batch_order(stacked_pos, stacked_vel):
    return batched_fn(stacked_pos, stacked_vel)


results = batch_order(stacked_pos, stacked_vel)
assert results.indices.shape[0] == stacked_pos["x"].shape[0]
```

For streams of different lengths, map over a list with `jax.tree.map` instead:

```{code-cell} python
streams = [
    {"q": {"x": jnp.array([0.0, 1.0])}, "p": {"x": jnp.array([1.0, 1.1])}},
    {"q": {"x": jnp.array([3.0, 4.0, 5.0])}, "p": {"x": jnp.array([1.3, 1.4, 1.5])}},
]

results = jax.tree.map(
    lambda sd: pcf.order(
        sd["q"], sd["p"], pcf.orderers.LocalFlowOrderer(start_idx=0, metric_scale=1.0)
    ),
    streams,
    is_leaf=lambda x: isinstance(x, dict) and "q" in x,
)
assert [r.indices.tolist() for r in results] == [[0, 1], [0, 1, 2]]
```

## Differentiate with `grad`

The ordering itself is a list of integer indices, so its gradient with respect to
anything is zero. What you can differentiate is what is computed from the ordering
with real numbers, such as positions interpolated along it or the autoencoder's
outputs. Here the loss depends on the interpolated track, and the gradient reaches
the input positions with the ordering held fixed:

```{code-cell} python
orderer = pcf.orderers.LocalFlowOrderer(start_idx=0, metric_scale=1.0)


def loss_fn(pos):
    result = pcf.order(pos, velocity, orderer)
    track = result(jnp.linspace(0.0, 1.0, 5))
    return jnp.sum(track["x"] ** 2)


value, grads = jax.value_and_grad(loss_fn)(position)
assert bool(jnp.all(jnp.isfinite(grads["x"])))
assert bool(jnp.any(grads["x"] != 0.0))
print(f"Loss: {value}, d(loss)/dx: {grads['x']}")
```

## Choose the MST's neighbour search

The MST's nearest-neighbour search runs through its `neighbors` backend. By default
it uses SciPy's `cKDTree` on concrete inputs, which is fastest on CPU, and the
JAX-native {class}`~phasecurvefit.neighbors.BucketKDTree` on traced ones. SciPy
works only eagerly: it raises `TypeError` inside `jit`, `vmap` or `grad`, even on
arrays a jitted function captures. {mod}`phasecurvefit.neighbors` shows how to pin
one.

Tuning the kd-tree matters only for traced calls:

- For large `k` (32 or more), set `frontier` near `k`:
  `neighbors=pcf.neighbors.BucketKDTree(frontier=32)` measured 3–15% faster at
  `k=32`.
- In six or more dimensions the kd-tree is roughly 30–50× slower than SciPy.
  `BucketKDTree(leaf_size=32)` recovers about 1.45×; run eagerly with SciPy if you
  can.

## Debug

Turn compilation off to step through the code with ordinary Python tools:

```{code-cell} python
with jax.disable_jit():
    result = pcf.order(
        position, velocity, pcf.orderers.LocalFlowOrderer(start_idx=0, metric_scale=1.0)
    )
```

To run the same code on a GPU, see [](gpu.md).
