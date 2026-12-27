---
title:
  "phasecurvefit: Ordering Points and Fitting Tracks along Curves in Phase
  Space with JAX"
tags:
  - Python
  - JAX
  - astronomy
  - stellar streams
  - galactic dynamics
  - phase-space analysis
  - self-organizing maps
authors:
  - name: Nathaniel Starkman
    orcid: 0000-0003-3954-3291
    corresponding: true
    affiliation: "1, 2"
  - name: Jacob Nibauer
    orcid: 0000-0001-8042-5794
    affiliation: "3"
affiliations:
  - name:
      MIT Kavli Institute for Astrophysics and Space Research, Massachusetts
      Institute of Technology, Cambridge, MA 02139, USA
    index: 1
  - name:
      Department of Astronomy, Case Western Reserve University, Cleveland, OH
      44106, USA
    index: 2
  - name:
      Department of Astrophysical Sciences, Princeton University, 4 Ivy Ln,
      Princeton, NJ 08544, USA
    index: 3
date: 14 January 2026
bibliography: paper.bib
---

# Summary

Many datasets are samples along a curve in phase space whose order along the
curve is unknown. The best-known example is a stellar stream, the debris of a
disrupted satellite galaxy or star cluster, which traces a thin curve through
the six-dimensional phase space of positions and velocities [@Bonaca2025].
Before such a curve can be modelled, every sample needs an ordering coordinate
and the curve needs a smooth track. The same problem occurs wherever a coherent
flow is sampled by points, for example in filaments of turbulent fluids, plasmas
and the interstellar medium.

`phasecurvefit` is an open-source Python package built on JAX [@Jax2018] that
constructs these orderings and tracks. It uses velocities as well as positions,
so it can follow a curve where a position-only method fails, at crossings and
where the curve folds back on itself. It provides several ordering algorithms
behind one interface (a minimum spanning tree, a self-organizing map, a ridge
fit and the momentum-weighted local-flow walk of @Nibauer2022), a neural
autoencoder that assigns an ordering coordinate to samples the first stage
skipped and fits the track, and a mixture model that gives each sample a
membership probability when the data contain interlopers.

# Statement of Need

For most stream models, no property intrinsic to the stream gives its path or the
order along it without prior knowledge of the gravitational potential, so the
order must be inferred from the data. The inference is repeated many times,
over simulated streams, resampled data and hyperparameter choices, and its
output feeds gradient-based inference. The method therefore has to be fast and
differentiable.

The method of @Nibauer2022 orders stars by walking along the local phase-space
flow and trains an autoencoder to fill in the stars the walk misses. Its
reference implementation was not designed as a reusable library: it was slow, it
could not be differentiated, and its distance metric and neighbor search were
fixed. The self-organizing map of @Starkman2023 constructs a stream's path
without a start point, but was likewise not packaged with the other methods.
Users who wanted to compare or combine these approaches had to rewrite them.

`phasecurvefit` puts them in one library with:

1. **A common orderer interface.** `MSTOrderer`, `SOMOrderer`, `RidgeOrderer`
   and `LocalFlowOrderer` share one interface and can be chained, for example so
   a SOM refines the ordering an MST found. Each is static configuration that
   fits through an explicit state (`init`, `step`, `run`, `project`), so a fit
   can be inspected, resumed and applied to new data. The default,
   `pcf.order(pos, vel)`, is an MST backbone refined by a SOM. It needs no start
   point.
2. **Pluggable metrics and query strategies.** The local-flow walk scores each
   candidate step with a distance metric and considers candidates proposed by a
   query strategy (brute force or a KD-tree). The method of @Nibauer2022 is one
   configuration, `AlignedMomentumDistanceMetric`; custom metrics and strategies
   are supported.
3. **JAX transformations.** The orderers and the autoencoder work with `jit` and
   `vmap` and, where the algorithm is differentiable, `grad`, on CPU or GPU
   through XLA, and interoperate with Equinox [@Kidger2021].
4. **Coordinate-agnostic inputs.** Positions and velocities are JAX PyTrees, for
   example dictionaries of components, so any coordinate system works.
5. **Outlier handling.** The mixture-model membership of @Hogg2010 gives each
   sample a probability of belonging to the curve.
6. **Units.** Optional interoperability with `unxt` [@Starkman2025] accepts and
   returns quantities with physical units.
7. **Uncertainty.** `pcf.bootstrap` refits the track on resampled data,
   including per-sample weights and measurement errors, and returns the
   ensemble of tracks.
8. **Tests.** The package is tested with `pytest` [@Pytest2004], including the
   examples in its documentation.

# Package Design

An ordering is a result object holding the visited indices in order and an
ordering coordinate along the curve. A `TrackPipeline` combines an orderer, a
trainer for the autoencoder and a training plan, and fits a smooth track to
unordered data:

```python
import jax
import jax.numpy as jnp
import phasecurvefit as pcf

# pos, vel: dicts of arrays with the same keys, e.g. {"x": ..., "y": ...}
pipe = pcf.TrackPipeline()
state, info = pipe.fit(jax.random.key(0), pos, vel)
fit = pipe.result(state, pos, vel)  # ordering coordinate and membership
track = fit(jnp.linspace(*fit.track_range, 300))  # evaluate the track
```

The default pipeline orders with the MST and SOM, leaving out samples that its
mixture model assigns to the background. The autoencoder then trains in three
phases: an encoder that maps each sample to its ordering coordinate, a decoder
that maps the coordinate back to the track, and the two jointly. The first stage
is any orderer, so a different algorithm is chosen by passing one, such as
`pcf.TrackPipeline(pcf.orderers.LocalFlowOrderer())`. Guidance on choosing an
orderer and on checking that a result is right is in the documentation.

# Acknowledgements

N.S. is supported by the Brinson Prize Fellowship at MIT. J.N. is supported by a
National Science Foundation Graduate Research Fellowship, Grant No. DGE-2039656.
This work made extensive use of the `JAX` [@Jax2018], and `unxt` [@Starkman2025]
software packages.

# References
