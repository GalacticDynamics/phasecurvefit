---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# Chain orderers

This guide shows how to run orderers in sequence, so that each stage starts from the
previous stage's ordering.

## Chain with `|`

Join orderers with `|`. Each stage receives the previous stage's result as `prior`.
A stage that can use a prior ordering does, and one that cannot ignores it.

```{code-cell} python
import jax.numpy as jnp

import phasecurvefit as pcf

ang = jnp.linspace(0.0, jnp.pi, 60)
pos = {"x": 5.0 * jnp.cos(ang), "y": 5.0 * jnp.sin(ang)}
vel = {"x": -jnp.sin(ang), "y": jnp.cos(ang)}

chain = pcf.orderers.MSTOrderer(k=8, jump_cap=3.0) | pcf.orderers.LocalFlowOrderer()
result = pcf.order(pos, vel, chain)
assert int(result.n_visited) == 60
```

`|` builds a {class}`~phasecurvefit.orderers.ChainOrderer` and flattens it, so
`a | b | c` is one chain of three stages. The explicit form is the same:

```{code-cell} python
chain = pcf.orderers.ChainOrderer(
    pcf.orderers.MSTOrderer(k=8, jump_cap=3.0),
    pcf.orderers.LocalFlowOrderer(),
)
assert len(chain.stages) == 2
```

A chain is an orderer like any other, so it also runs step by step: `init` fits every
stage but the last and starts the last, `run` advances the last, and `project` orders
the samples through every stage. `pcf.order` is those three calls:

```{code-cell} python
chain = pcf.orderers.MSTOrderer(k=8, jump_cap=3.0) | pcf.orderers.SOMOrderer(
    n_prototypes=12
)
state = chain.init(None, pos, vel)
state, info = chain.run(state, pos, vel, chain.num_steps(60))
stepped = chain.project(state, pos, vel)
assert bool(jnp.all(stepped.indices == pcf.order(pos, vel, chain).indices))
```

## Tune the default pipeline

`pcf.order(pos, vel)` with no orderer runs an MST backbone refined by a
15-prototype {class}`~phasecurvefit.orderers.SOMOrderer`. To change either stage,
for example the number of prototypes, build the same chain yourself and pass it in:

```{code-cell} python
mst = pcf.orderers.MSTOrderer(
    jump_cap=float("inf"),
    velocity_factor=30.0,
    orient_by_velocity=True,
    on_disconnected="connect",
    nan_policy="omit",
)
chain = mst | pcf.orderers.SOMOrderer(n_prototypes=12, nan_policy="omit")
result = pcf.order(pos, vel, chain)
assert int(result.n_visited) == 60
assert result.gamma_range == (-1.0, 1.0)
```

The SOM needs at least 15 samples, so with fewer the default raises a `ValueError`.
Pass `pcf.orderers.MSTOrderer()` for data that small. The default runs under `jit`
and `vmap` too ([](jax.md)). Its MST stage uses different settings from
`MSTOrderer()`'s defaults so that it works on any data without tuning
([](../explanation/mst.md)). A gap in a stream wider than the neighbours reach does not lose either side:

```{code-cell} python
t = jnp.concat([jnp.linspace(0.0, 1.0, 60), jnp.linspace(1.2, 2.2, 60)])
gappy = {"x": t, "y": jnp.zeros(120)}
flow = {"x": jnp.ones(120), "y": jnp.zeros(120)}
assert int(pcf.order(gappy, flow).n_visited) == 120
```

To tune the MST stage, for example a finite `jump_cap`, velocity-aware edges, or
outlier clipping with `edge_clip_sigma`, build the chain yourself and pass it to
`pcf.order`:

```{code-cell} python
chain = pcf.orderers.MSTOrderer(k=8, jump_cap=2.0, edge_clip_sigma=3.0) | (
    pcf.orderers.SOMOrderer(n_prototypes=12)
)
result = pcf.order(pos, vel, chain)
assert int(result.n_visited) == 60
```

## Let the MST find the walk's start point

The local-flow walk has to start at an end of the curve. Chained after an
{class}`~phasecurvefit.orderers.MSTOrderer`, it starts from the first sample of the
MST ordering, which is an end. On a shuffled 400-point arc, the rank correlation
`|rho|` between the walk's order and the true order goes from about 0.6 walking from
index 0 to 1.00 walking from the MST's end:

```{code-cell} python
import jax
import matplotlib.pyplot as plt
import numpy as np

ang = jax.random.permutation(jax.random.key(0), jnp.linspace(0.0, jnp.pi, 400))
arc = {"x": 5.0 * jnp.cos(ang), "y": 5.0 * jnp.sin(ang)}
arc_vel = {"x": -jnp.sin(ang), "y": jnp.cos(ang)}

walk = pcf.orderers.LocalFlowOrderer(metric_scale=1.0)
runs = {
    "walk from index 0": walk,
    "MST | walk": pcf.orderers.MSTOrderer(k=8, jump_cap=3.0) | walk,
}

fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for ax, (name, orderer) in zip(axs, runs.items()):
    res = pcf.order(arc, arc_vel, orderer)
    rho = np.corrcoef(np.arange(400), np.asarray(ang)[res.ordering])[0, 1]
    q, _ = pcf.order_w(res)
    ax.plot(arc["x"], arc["y"], ".", c="0.75", ms=3)
    ax.plot(q["x"], q["y"], lw=1)
    ax.plot(q["x"][0], q["y"][0], "*", ms=12, label="start")
    ax.set(title=f"{name}: |rho| = {abs(rho):.2f}", aspect="equal")
axs[0].legend()

assert abs(rho) > 0.999  # the chained walk recovers the order
```

From index 0, a random point after shuffling, the walk runs to one end and then
jumps back to cover the rest. From the MST's end it runs from one end to the other.

An explicit `start_idx` always wins. The default, `start_idx=None`, means "take the
start from `prior`, or else use the first sample with a positive weight (index 0
without weights)".

## Keep rejections through a chain

Every stage is handed all of the positions and velocities; `prior` is extra context.
So a stage does not inherit an earlier stage's rejections unless it is written to.
A sample that the MST's `edge_clip_sigma` dropped is visited again by a following
{class}`~phasecurvefit.orderers.LocalFlowOrderer`, which reads only its start index
from `prior`.

{class}`~phasecurvefit.orderers.SOMOrderer` is different: it works on exactly the
samples the previous stage visited, so rejections stick through it. Check
`n_visited` on the final result when a rejection must stick.
