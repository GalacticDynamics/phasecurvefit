# API Reference

Complete API documentation for phasecurvefit.

```{currentmodule} phasecurvefit
```

## Main Functions

`order` is the primary entry point. With no orderer it runs an MST backbone refined
by a SOM, which needs at least 15 tracers. `TrackPipeline` goes on to fit the
autoencoder, and `bootstrap` refits it on resamples for an uncertainty band.

```{autofunction} order
```

```{autoclass} TrackPipeline
:members: init, fit, run, step, restart, params, project, encode, result, track, replace
```

```{autoclass} FitState
```

```{autoclass} FitParams
```

```{autoclass} FitInfo
```

```{autofunction} bootstrap
```

```{autoclass} TrackEnsemble
:members: from_draws, from_params, offsets, band_radius
```

```{autoclass} TrackResult
:members:
:show-inheritance:
```

```{autoclass} Plan
:members: replace, counts
```

```{autoexception} AlreadyDoneError
```

```{autofunction} combine_results
```

## Orderers

Pluggable ordering stages, composable with `|`. See the
[Orderers guide](../how-to/choose-orderer.md).

```{currentmodule} phasecurvefit.orderers
```

```{autoclass} AbstractOrderer
:members: init, step, run, project, params, num_steps
:show-inheritance:
```

```{autoclass} LocalFlowOrderer
:show-inheritance:
```

```{autoclass} MSTOrderer
:show-inheritance:
```

```{autoclass} SOMOrderer
:show-inheritance:
```

```{autoclass} RidgeOrderer
:show-inheritance:
```

```{autoclass} ChainOrderer
:show-inheritance:
```

```{autoclass} OrderingResult
:members:
:special-members: __call__
:show-inheritance:
```

### States

What a fit learns, passed between `init`, `step`, `run` and `project`.

```{autoclass} MSTState
```

```{autoclass} SOMState
```

```{autoclass} RidgeState
```

```{autoclass} LocalFlowState
```

```{autoclass} ChainState
```

```{autoclass} Polyline
:members: stacked
```

```{autoclass} OrderInfo
```

```{currentmodule} phasecurvefit
```

## Walk Configuration

```{autoclass} WalkConfig
:members:
```

```{autoclass} StateMetadata
:members:
:no-inherited-members:
```

## Result Accessor

Helper function to extract ordered data from results.

```{autofunction} order_w
```

## Distance Metrics

Pluggable distance metrics for controlling how the algorithm selects the next point.
See the [Metrics Guide](../how-to/tune-metric.md) for usage examples.

```{currentmodule} phasecurvefit.metrics
```

```{autoclass} AbstractDistanceMetric
:members:
:show-inheritance:
```

```{autoclass} AlignedMomentumDistanceMetric
:members:
:show-inheritance:
```

```{autoclass} SpatialDistanceMetric
:members:
:show-inheritance:
```

```{autoclass} FullPhaseSpaceDistanceMetric
:members:
:show-inheritance:
```

```{currentmodule} phasecurvefit
```

## Query Strategies

Neighbour-query strategies for the walk, set via `WalkConfig(strategy=...)`.

```{currentmodule} phasecurvefit.strats
```

```{autoclass} AbstractQueryStrategy
:members:
:show-inheritance:
```

```{autoclass} BruteForce
:members:
:show-inheritance:
```

```{autoclass} KDTree
:members:
:show-inheritance:
```

```{autoclass} QueryResult
:members:
```

```{currentmodule} phasecurvefit
```

## Phase-Space Utilities

Low-level functions for phase-space operations. Available in the `phasecurvefit.w` submodule.

```{currentmodule} phasecurvefit.w
```

```{autofunction} euclidean_distance
```

```{autofunction} unit_direction
```

```{autofunction} unit_velocity
```

```{autofunction} velocity_norm
```

```{autofunction} cosine_similarity
```

```{autofunction} get_w_at
```

```{currentmodule} phasecurvefit
```

## Types

```{autoclass} WalkLocalFlowResult
:members:
:show-inheritance:
```

````{py:data} ScalarComponents
:annotation: : TypeAlias = dict[str, RLikeSz0]

Type alias for dictionaries mapping component names to scalar JAX arrays.

Used for single phase-space points. Keys are coordinate/component names
(e.g., "x", "y", "z"), values are 0-dimensional JAX arrays.

Example:

```python
import jax.numpy as jnp

position = {
    "x": jnp.array(1.0),
    "y": jnp.array(2.0),
}
```
````

````{py:data} VectorComponents
:annotation: : TypeAlias = dict[str, RLikeSzN]

Type alias for dictionaries mapping component names to 1D JAX arrays.

Used for arrays of phase-space points. Keys are coordinate/component names
(e.g., "x", "y", "z"), values are 1-dimensional JAX arrays of shape (N,).

Example:

```python
import jax.numpy as jnp

position = {
    "x": jnp.array([0.0, 1.0, 2.0]),
    "y": jnp.array([0.0, 1.0, 2.0]),
}
```
````

## Tracks

A fitted curve with a width, as a plain value. See the
[NumPyro guide](../how-to/numpyro.md).

```{eval-rst}
.. module:: phasecurvefit.tracks
   :no-index-entry:
```

```{autoclass} Frame
:members: from_normalizer, from_data, n_q, stack, unstack, sigma_to_model
```

```{autoclass} AbstractTrack
:members: mean, tangent, velocity, has_velocity, n_dims, log_sigma, log_density, track_range, with_width, with_width_scale, with_velocity_width
:special-members: __call__
```

```{autoclass} NNTrack
:members: from_params, coupling_log_prior
:show-inheritance:
```

```{autoclass} HSGPTrack
:show-inheritance:
```

```{autofunction} hsgp_start
```

```{autoclass} FunctionTrack
:show-inheritance:
```

```{autoclass} VelocityTie
:members: mean_and_sigma
```

## Streams in NumPyro

Needs the `numpyro` extra. See the [NumPyro guide](../how-to/numpyro.md).

```{eval-rst}
.. module:: phasecurvefit.numpyro
   :no-index-entry:
```

```{autofunction} stream
```

```{autoclass} StreamDist
:members: log_prob, posterior, membership, sample
:no-inherited-members:
```

```{autofunction} uniform_background
```

```{autofunction} bayes_module
```

```{autofunction} from_numpyro
```

```{currentmodule} phasecurvefit
```

## Autoencoder Module

Neural network for interpolating skipped tracers. See [Autoencoder Guide](../how-to/autoencoder.md) for details.

### Classes

```{autoclass} phasecurvefit.nn.PathAutoencoder
:members: encode, decode, decode_position, decode_phase_space, misalignment, velocity_width, predict
:show-inheritance:
```

```{autoclass} phasecurvefit.nn.OrderingNet
:members: __call__
:show-inheritance:
```

```{autoclass} phasecurvefit.nn.TrackNet
:members: __call__
:show-inheritance:
```

```{autoclass} phasecurvefit.nn.TrackTrainer
:members: init, prepare, run, step, encode, result
```

```{autoclass} phasecurvefit.nn.Plan
:no-index:
:members: replace, counts
```

```{autoclass} phasecurvefit.nn.TrainState
```

```{autoclass} phasecurvefit.nn.TrainParams
```

```{autoclass} phasecurvefit.nn.TrainData
```

```{autoclass} phasecurvefit.nn.TrainInfo
```

```{autoclass} phasecurvefit.nn.Projection
```

```{autoexception} phasecurvefit.nn.AlreadyDoneError
:no-index:
```

```{autoclass} phasecurvefit.nn.AbstractTrackNet
:show-inheritance:
```

```{autoclass} phasecurvefit.nn.FourierTrackNet
:members: __call__
:show-inheritance:
```

```{autoclass} phasecurvefit.nn.AbstractPhaseSpaceTrackNet
:members: velocity, phase_space
:show-inheritance:
```

```{autoclass} phasecurvefit.nn.PhaseSpaceTrackNet
:members: __call__, velocity
:show-inheritance:
```

```{autoclass} phasecurvefit.nn.SharedPhaseSpaceTrackNet
:members: __call__, velocity, phase_space
:show-inheritance:
```

```{autoclass} phasecurvefit.nn.AbstractCoupling
:members: kappa, neg_log_prior
:show-inheritance:
```

```{autoclass} phasecurvefit.nn.SoftTangentCoupling
:members: kappa
:show-inheritance:
```

```{autoclass} phasecurvefit.nn.LearnedTangentCoupling
:members: kappa, kappa_min, kappa_max
:show-inheritance:
```

```{autoclass} phasecurvefit.nn.VelocityWidthNet
:show-inheritance:
```

```{autoclass} phasecurvefit.nn.AbstractAutoencoder
:show-inheritance:
```

```{autoclass} phasecurvefit.nn.AbstractExternalDecoder
:show-inheritance:
```

```{autoclass} phasecurvefit.nn.EncoderExternalDecoder
:show-inheritance:
```

```{autoclass} phasecurvefit.nn.RunningMeanDecoder
:show-inheritance:
```

```{autoclass} phasecurvefit.nn.TrackResult
:no-index:
:members:
:show-inheritance:
```

```{autoclass} phasecurvefit.nn.OrderingTrainingConfig
:members:
```

```{autoclass} phasecurvefit.nn.AbstractNormalizer
:show-inheritance:
```

```{autoclass} phasecurvefit.nn.StandardScalerNormalizer
:show-inheritance:
```

### Training Functions

```{autofunction} phasecurvefit.nn.fill_ordering_gaps
```

```{autofunction} phasecurvefit.nn.train_ordering_net
```

```{autofunction} phasecurvefit.nn.encoder_loss
```

### Membership & Outlier Rejection

Mixture-model membership, after Hogg, Bovy & Lang (2010), §3. See
[](/explanation/outliers.md).

```{autoclass} phasecurvefit.nn.MixtureMembershipConfig
:members:
```

```{autoclass} phasecurvefit.nn.WidthNet
:members: __call__
:show-inheritance:
```

```{autofunction} phasecurvefit.nn.posterior_membership
```

```{autofunction} phasecurvefit.nn.mixture_membership_loss
```

```{autofunction} phasecurvefit.nn.membership_responsibility
```

```{autofunction} phasecurvefit.nn.sigma_ceiling
```

```{autofunction} phasecurvefit.nn.membership_rampup
```

```{autofunction} phasecurvefit.nn.uniform_background_density
```

## SOM Module

Self-Organizing Map ordering, after Starkman et al. (2023). See
[](/explanation/som.md).

{class}`~phasecurvefit.orderers.SOMOrderer` is listed under [Orderers](#orderers).

```{py:module} phasecurvefit.som
```

```{autoclass} phasecurvefit.som.SOM1D
:members: make, fit, backbone, chord, n_prototypes
:show-inheritance:
```

```{autofunction} phasecurvefit.som.init_prototypes
```

```{autofunction} phasecurvefit.som.fit
```

```{autofunction} phasecurvefit.som.densify
```

```{autofunction} phasecurvefit.som.chord
```

```{autofunction} phasecurvefit.som.bootstrap_weights
```

```{autofunction} phasecurvefit.som.bmu_distance
```

```{autoclass} phasecurvefit.som.FitResult
:members:
```

```{autoclass} phasecurvefit.som.SOMMixture
```

## Neighbour Backends

Exact k-nearest-neighbour backends for
{class}`~phasecurvefit.orderers.MSTOrderer` (`neighbors=`).

**Choosing a backend.** `SciPy` is **eager-only**: it raises `TypeError`
inside `jit`, `vmap` or `grad`, including on arrays a jitted function captures
rather than takes as arguments. Under those transforms use
`BucketKDTree` (or `BruteForce`/`JaxKD`). `MSTOrderer`'s default
(`neighbors=None`) makes that choice per call: `SciPy` for concrete inputs,
`BucketKDTree` when traced.

`BucketKDTree` and `BruteForce` wrap
[jaxknn](https://github.com/nstarman/jaxknn)'s `knn` and `brute_knn`. The
kd-tree buys traceability, not CPU speed. Compiled under `jit`, it is
slower than eager `SciPy`, and it compiles once per input shape. Measured on
an Apple M2 Pro (10 cores, under load, so treat these as rough):

| n | `jit` compile, first call | kNN (k=10): jit kd-tree / SciPy | `MSTOrderer` (k=10): jit kd-tree / SciPy |
|---|---|---|---|
| ~2,000 | ~8–9 s | ~3× slower | ~2× slower |
| 10,000–100,000 | ~11–13 s | ~6.5–8.5× slower | ~1.6–2.8× slower (20,000–100,000) |
| 1,000,000 | ~27 s | ~6× slower | — |

`SciPy` queries with every core (`workers=-1`); the kd-tree query is only
partly parallel. The table is for CPU.

```{py:module} phasecurvefit.neighbors
```

```{autoclass} phasecurvefit.neighbors.AbstractNeighborSearch
:members: knn
```

```{autoclass} phasecurvefit.neighbors.BucketKDTree
```

```{autoclass} phasecurvefit.neighbors.BruteForce
```

```{autoclass} phasecurvefit.neighbors.JaxKD
```

```{autoclass} phasecurvefit.neighbors.SciPy
```

## Index

- {ref}`genindex`
- {ref}`modindex`
- {ref}`search`
