---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# Prepare your data

This guide shows how to pass positions and velocities to phasecurvefit.

## Use two dictionaries with the same keys

Positions and velocities are two plain Python dictionaries. Each maps a coordinate
name to a one-dimensional array with one entry per sample, and both dictionaries
use the same keys. Any number of coordinates works.

```{code-cell} python
import jax.numpy as jnp
import phasecurvefit as pcf

position = {
    "x": jnp.array([0.0, 1.0, 2.0]),
    "y": jnp.array([0.0, 0.5, 1.0]),
    "z": jnp.array([0.0, 0.1, 0.2]),
}
velocity = {
    "x": jnp.array([1.0, 1.0, 1.0]),
    "y": jnp.array([0.5, 0.5, 0.5]),
    "z": jnp.array([0.0, 0.0, 0.0]),
}

result = pcf.order(position, velocity, pcf.orderers.MSTOrderer())
```

These examples have only a few samples, so they pass
{class}`~phasecurvefit.orderers.MSTOrderer` as the orderer. With no orderer,
`pcf.order` runs the default pipeline, whose self-organizing map needs at least 15
samples, and raises a `ValueError` for fewer.

The keys must match: `pcf.order` raises a `ValueError` naming the keys that are
missing or extra. Dictionaries are JAX PyTrees, so `jax.tree.map` applies a function
to every coordinate at once, and the orderers work under `jit` and `vmap`
([](jax.md)).

## Convert NumPy or pandas data

Convert NumPy arrays to JAX arrays before ordering:

```{code-cell} python
import jax
import numpy as np

pos_numpy = {"x": np.array([0.0, 1.0, 2.0, 3.0])}
vel_numpy = {"x": np.array([1.0, 1.1, 1.2, 1.3])}

pos_jax = jax.tree.map(jnp.asarray, pos_numpy)
vel_jax = jax.tree.map(jnp.asarray, vel_numpy)
result = pcf.order(pos_jax, vel_jax, pcf.orderers.MSTOrderer())
```

For a pandas DataFrame `df`, build each dictionary from its columns, for example
`{k: jnp.asarray(df[k].to_numpy()) for k in ("x", "y", "z")}`.

## Missing velocities

The default pipeline accepts samples whose velocities are missing (NaN), and so does
an {class}`~phasecurvefit.orderers.MSTOrderer` with `nan_policy="omit"`. Such a
sample joins the ordering by position alone, at its nearest neighbour, and is
skipped when the ordering is oriented.

```{code-cell} python
vel_missing = {k: v.at[1].set(jnp.nan) for k, v in velocity.items()}
mst = pcf.orderers.MSTOrderer(nan_policy="omit")
result = pcf.order(position, vel_missing, mst)
print(int(result.n_visited))  # all 3 samples are ordered
```

## Weight your samples

A sample can stand for more than one star, or for the density at one pixel when your
data is an image. Pass one weight per sample as `weights`. The result keeps them,
and the autoencoder reads them from there:

```{code-cell} python
w = jnp.array([1.0, 2.0, 1.0])
result = pcf.order(position, velocity, pcf.orderers.MSTOrderer(), weights=w)
print(result.weights)  # [1. 2. 1.]
```

{class}`~phasecurvefit.TrackPipeline` and every orderer take `weights` too. A weight of 2 counts like
two copies of that sample:

- The self-organizing map fits the weighted density. The MST and the local-flow
  walk order by geometry alone, so any positive weights give the same order. In both,
  any positive weight counts fully, so if your weights are membership probabilities,
  apply a cutoff first and set the weights below it to 0.
- The autoencoder weights its ordering targets and its fit to the track, including
  the mixture likelihood when membership is on. A weight doesn't decide membership:
  a low-weight sample counts less in the track and is still a member.
- A sample with weight 0 is absent. No orderer visits it, so it comes out as `-1`
  in `indices`, it doesn't count in the track fit, and it is never a member of the
  fitted track. Its row stays in the arrays, so their shapes don't change, and its
  position and velocity may be NaN. To place weight-0 samples along a fitted track,
  project them with `params(state)` and no weights.
- If many samples are exactly the same distance apart, as on a pixel grid, a walk with
  `KDTree(k)` can give a slightly different order with weight 0 than if you delete
  those samples. The `k` it keeps among equal distances depends on which rows are
  there. A larger `k` or the default `BruteForce` strategy avoids this.

Weights must be finite and non-negative, with at least one positive.

To keep a sample in the ordering but out of the track fit, pass `exclude` to
{meth}`TrackPipeline.fit <phasecurvefit.TrackPipeline.fit>` instead: a boolean array,
`True` for each sample to leave out. Use it for the progenitor, which has a place along the stream but sits
off its smooth track. Use weight 0 for a sample that should not be there at all, such
as a masked pixel or a star you have rejected.

## Check the shapes

Every array in both dictionaries must have the same length:

```{code-cell} python
print(jax.tree.map(lambda a: a.shape, position))
```

To attach physical units, see [](units.md).
