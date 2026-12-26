---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# Write a custom query strategy

This guide shows how to give the local-flow walk your own rule for choosing which
points it may step to. A query strategy decides which points the walk scores at each
step. The built-in {class}`~phasecurvefit.strats.BruteForce` scores every point, and
{class}`~phasecurvefit.strats.KDTree` scores only the `k` spatially nearest
([](kdtree.md)).

## Subclass `AbstractQueryStrategy`

A strategy subclasses {class}`~phasecurvefit.strats.AbstractQueryStrategy` and
implements two methods:

- `init(positions, /, *, metadata)` runs once before the walk. It returns whatever
  state the strategy needs, such as a precomputed neighbour list, or `None` if it
  needs none.
- `query(state, /, current_pos, current_vel, positions, velocities, metric_fn,
  metric_scale)` runs at every step. It returns a
  {class}`~phasecurvefit.strats.QueryResult` holding one distance per candidate. When
  `indices` is `None`, the distances are for all points, in order. Otherwise
  `distances[i]` is the distance to point `indices[i]`.

The walk steps to the unvisited candidate with the smallest distance.

## Example: always the smallest unvisited index

This strategy gives every point the same distance, so the walk's choice of the
smallest distance falls on the smallest unvisited index. It is a toy that shows the
interface. A useful strategy would compute its distances with `metric_fn`, as
{class}`~phasecurvefit.strats.BruteForce` does.

```{code-cell} python
import jax.numpy as jnp

import phasecurvefit as pcf


class SmallestIndexStrategy(pcf.strats.AbstractQueryStrategy):
    """Select the smallest unvisited index."""

    def init(self, positions, /, *, metadata):
        """No persistent state is needed."""
        return None

    def query(
        self,
        state,
        /,
        current_pos,
        current_vel,
        positions,
        velocities,
        metric_fn,
        metric_scale,
    ):
        """Return the same distance to every point."""
        n_points = len(next(iter(positions.values())))
        return pcf.strats.QueryResult(distances=jnp.ones(n_points), indices=None)
```

Pass an instance to the walk through {class}`~phasecurvefit.WalkConfig`:

```{code-cell} python
pos = {"x": jnp.array([0.0, 1.0, 2.0]), "y": jnp.array([0.0, 0.5, 1.0])}
vel = {"x": jnp.array([1.0, 1.0, 1.0]), "y": jnp.array([0.5, 0.5, 0.5])}

config = pcf.WalkConfig(strategy=SmallestIndexStrategy())
result = pcf.order(pos, vel, pcf.orderers.LocalFlowOrderer(config=config))
result.indices
```

The walk visits the points in index order, as the strategy asks.
