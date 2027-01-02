# Options and defaults

Every option of the orderers and of autoencoder training, with its default. Pass
options as keywords. The [](api.md) has the full signatures, and the how-to guides
([](../how-to/index.md)) show how to choose values.

## Weights and errors

Every orderer takes the same three optional per-sample inputs, on `order()` and
on each of `init`, `step`, `run` and `project`.

| Input | Default | Meaning |
|---|---|---|
| `weights` | `None` | how many times each sample counts, as if it were that many identical copies: dimensionless, finite and non-negative. A sample with weight 0 is absent, so no orderer fits it and it comes out as `-1` in `indices`; its position and velocity may be NaN |
| `position_errors` | `None` | 1-sigma measurement error of each position component, per sample, in the positions' units |
| `velocity_errors` | `None` | the same for the velocities |

What each orderer does with positive weights:

- `SOMOrderer` and `RidgeOrderer` fit the weighted density, so a sample of
  weight 2 pulls like two.
- `LocalFlowOrderer` and `MSTOrderer` pick nearest neighbours, and a weight does
  not change which sample is nearest. Any positive weights give the same
  ordering as none.
- `ChainOrderer` passes the weights to every stage.

No orderer uses the errors yet. They are checked against the data and carried on
the result for {class}`~phasecurvefit.nn.TrackTrainer`. They are never turned
into weights.

## `LocalFlowOrderer`

{class}`~phasecurvefit.orderers.LocalFlowOrderer`: the local-flow walk
([](../how-to/local-flow-walk.md)).

| Option | Default | Meaning |
|---|---|---|
| `metric_scale` | `1.0` | the metric's scale: a length for the default metric, a time for `FullPhaseSpaceDistanceMetric`, ignored by `SpatialDistanceMetric` ([](../how-to/tune-metric.md)) |
| `config` | `WalkConfig()` | the distance metric and neighbour-query strategy, see below |
| `start_idx` | `None` | index of the first sample; `None` takes it from a previous chained stage, or else uses the first sample with a positive weight (0 without weights) |
| `direction` | `"forward"` | `"forward"` follows the velocities, `"backward"` goes against them, `"both"` walks each way from `start_idx` and joins the two |
| `max_dist` | `inf` | stop when the next step would be longer than this, in position |
| `terminate_indices` | `None` | a `frozenset` of indices at which the walk stops |
| `n_max` | `None` | the most samples the walk visits |
| `nan_policy` | `"raise"` | what to do with NaN inputs |

## `WalkConfig`

{class}`~phasecurvefit.WalkConfig`: the walk's metric and query strategy.

| Option | Default | Meaning |
|---|---|---|
| `metric` | `AlignedMomentumDistanceMetric()` | how candidate points are scored ([](../explanation/walk.md)) |
| `strategy` | `BruteForce()` | which candidates are scored: all of them, or the `k` nearest with `KDTree(k=...)` ([](../how-to/kdtree.md)) |

## `MSTOrderer`

{class}`~phasecurvefit.orderers.MSTOrderer`: the minimum-spanning-tree backbone
([](../how-to/choose-orderer.md)). The default pipeline uses `jump_cap=inf`,
`velocity_factor=30.0`, `orient_by_velocity=True`, `on_disconnected="connect"` and
`nan_policy="omit"` instead of the defaults below.

| Option | Default | Meaning |
|---|---|---|
| `k` | `16` | neighbours each sample links to |
| `jump_cap` | `3.0` | cut edges longer than this, in position (in the unit system's length unit for Quantities) |
| `velocity_weight` | `0.0` | weight of the velocity-alignment penalty added to edge lengths, in position |
| `velocity_factor` | `0.0` | the same penalty in units of the median neighbour distance |
| `sever_cos_threshold` | `None` | drop edges whose velocity cosine is below this |
| `orient_by_velocity` | `False` | flip the ordering so $\gamma$ increases along the mean velocity |
| `on_disconnected` | `"raise"` | for a disconnected graph: `"raise"`, `"warn"`, `"largest"` or `"connect"` |
| `edge_clip_sigma` | `None` | clip edges whose length is an outlier at this many sigma |
| `edge_clip_max_iters` | `5` | most rounds of edge clipping |
| `neighbors` | `None` | the nearest-neighbour backend; `None` picks SciPy for concrete inputs and `BucketKDTree` for traced ones ([](../how-to/jax.md)) |
| `nan_policy` | `"raise"` | what to do with NaN inputs |

## `RidgeOrderer`

{class}`~phasecurvefit.orderers.RidgeOrderer`: a backbone along the ridge of the
weighted sample density ([](../how-to/choose-orderer.md)). It does not use
velocities. With two or more samples its backbone has 512 vertices, evenly
spaced in arc length.

| Option | Default | Meaning |
|---|---|---|
| `bandwidth` | `None` | width of the Gaussian kernel for the density, in position, roughly the track's half-width (in the unit system's length unit for Quantities); `None` estimates it as the RMS distance of the samples from the ridge, iterating from a tenth of the data's extent |
| `k` | `8` | neighbours each sample links to in the graph the backbone runs on |
| `core` | `0.2` | density, as a fraction of its peak, above which a sample can be an end of the backbone |
| `trim` | `0.5` | cut the backbone where the density along it falls below this fraction of its median |

## `SOMOrderer`

{class}`~phasecurvefit.orderers.SOMOrderer`: the self-organizing map
([](../how-to/som.md)). The default pipeline uses `n_prototypes=15`.

| Option | Default | Meaning |
|---|---|---|
| `n_prototypes` | `25` | lattice points |
| `metric` | `None` | `None` follows the previous stage: phase space after a velocity-aware stage, position otherwise |
| `metric_scale` | `None` | `None` derives it from the data when the metric uses velocity |
| `n_epochs` | `10` | training epochs |
| `sigma_start` | `None` | starting neighbourhood width in lattice units; `None` uses `max(n_prototypes / 4, sigma_end)` on its own and `sigma_end` when chained |
| `sigma_end` | `0.7` | final neighbourhood width in lattice units |
| `densify_factor` | `5` | backbone samples per lattice segment |
| `orient_by_velocity` | `False` | flip the ordering so $\gamma$ increases along the mean velocity |
| `outlier_mixture` | `None` | a `phasecurvefit.som.SOMMixture` to reject outliers, see below |
| `nan_policy` | `"raise"` | `"raise"` or `"omit"` for NaN inputs |

### `SOMMixture`

{class}`~phasecurvefit.som.SOMMixture`: outlier rejection for the SOM, a curve
or background mixture ([](../how-to/som.md)).

| Option | Default | Meaning |
|---|---|---|
| `background_density` | `None` | density of the flat background, per unit position volume; `None` uses one over the volume of the positions' bounding box |
| `background_inflate` | `1.0` | scale each side of that bounding box by this; raise it when the data do not fill the field |

## `TrackPipeline`

{class}`~phasecurvefit.TrackPipeline`: order, then train an autoencoder, as one fit
([](../how-to/autoencoder.md)). The pipeline holds only configuration:

| Option | Default | Meaning |
|---|---|---|
| `orderer` | `None` | the ordering stage; `None` is an MST backbone refined by a 15-prototype SOM with a `SOMMixture`, which leaves out of the ordering samples it calls background ([](../explanation/autoencoder.md)); it needs at least 15 samples |
| `trainer` | `None` | a `TrackTrainer`; `None` uses its defaults |
| `plan` | `None` | a `Plan` of steps per stage; `None` is `Plan()` |

`init` and `fit` take the data and these options:

| Option | Default | Meaning |
|---|---|---|
| `key` | required | random key, split for the orderer and for the networks |
| `metadata` | `None` | a `StateMetadata` with the unit system of Quantity data; later calls read it from the state |
| `weights` | `None` | per-sample weights, passed to the orderer and on to training |
| `position_errors` | `None` | 1σ position error of each sample, a dict with the positions' keys; used in the joint phase of training (see [](../how-to/track-uncertainty.md)) |
| `velocity_errors` | `None` | 1σ velocity error of each sample, a dict with the velocities' keys; used by a phase-space decoder |
| `decoder` | `None` | the track net: `None` (a position-only `TrackNet`), a module such as a `PhaseSpaceTrackNet`, or a callable that returns one from `decoder(key=...)`, such as `functools.partial(FourierTrackNet, out_size=2)` |
| `from_params` | `None` | the `FitParams` of an earlier fit to start the networks from |
| `normalizer` | `"auto"` | `"auto"` fits it to the data or keeps the one of `from_params`, `"refit"` always fits it, or pass a normalizer |
| `exclude` | `None` | `fit` only: a boolean per sample, `True` to keep it out of the track fit |

`run(state, q, p, num_epochs=...)` takes `num_epochs`: `None` runs what the plan has
left, and a mapping such as `{"joint": 100}` runs that many more steps of each stage
it names. It takes `exclude` as `fit` does. `result` takes `track_ends` (see `TrackTrainer.result` below).

## `bootstrap`

{func}`~phasecurvefit.bootstrap`: a fit and fits to bootstrap resamples, for the
track's uncertainty ([](../how-to/track-uncertainty.md)). It takes a
`TrackPipeline` and runs `pipe.fit` on all the data and on each resample.

| Option | Default | Meaning |
|---|---|---|
| `key` | required | random key, split for the reference fit and for each member |
| `n_samples` | `20` | number of resamples; each costs one `pipe.fit` |
| `decoder` | `None` | as for `TrackPipeline.init`; a callable gives each member fresh weights |
| `weights` | `None` | per-sample weights, resampled with the samples |
| `position_errors`, `velocity_errors` | `None` | per-sample errors, resampled with their samples |
| `exclude` | `None` | a boolean per sample, `True` to keep it out of the track fits; resampled with the samples |
| `metadata` | `None` | a `StateMetadata` with the unit system of Quantity data |

{class}`~phasecurvefit.TrackEnsemble`, which it returns. `len(ensemble)` is the number of
members and `ensemble[i]` is one of them:

| Method | Option | Default | Meaning |
|---|---|---|---|
| `from_draws(make, draws)` | `reference` | required | the track that offsets are measured from, for draws from your own model |
| `offsets(gamma)` | `n_dense` | `1000` | points per member track searched for the nearest one |
| `band_radius(gamma, level)` | `level` | `0.68` | fraction of members inside the band |
| `band_radius(gamma, level)` | `n_dense` | `1000` | as for `offsets` |

## `stream`

{func}`phasecurvefit.numpyro.stream`: a stream in a NumPyro model
([](../how-to/numpyro.md)). It is called as `stream(name, track, w, ...)`. `w` holds the
stars as `track.frame.stack` returns them, or is `None` to draw stars instead.

| Option | Default | Meaning |
|---|---|---|
| `f` | required | prior probability that a star belongs to the stream |
| `bg` | required | NumPyro distribution of the stars that do not |
| `n` | `None` | number of stars to draw when `w` is `None` |
| `mask` | `None` | a boolean per star, `False` to leave it out; its row may be NaN |
| `weights` | `None` | counts: a star of weight 2 is two stars, and one of weight 0 is absent |
| `err`, `verr` | `None` | 1σ errors of each star's position and velocity, dicts like the data |
| `tie` | `None` | a `VelocityTie`, which ties the velocities to the tangent of a track that has no velocity curve |
| `n_grid` | `64` | number of $\gamma$ values the stream sums over |
| `plate_dim` | `None` | dimension of the plate over the stars; `None` takes the next free one |

## `TrackTrainer`

{class}`~phasecurvefit.nn.TrackTrainer`: autoencoder training
([](../how-to/autoencoder.md)). Phase 1 trains the encoder, phase 2 the decoder,
phase 3 both ([](../explanation/autoencoder.md)). Every option is static, and the
number of epochs is a `Plan`, below.

| Option | Default | Meaning |
|---|---|---|
| `optimizer` | the library's default Optax optimizer | Optax optimizer for all phases |
| `batch_size` | `100` | samples per batch |
| `member_threshold` | `0.5` | membership probability above which a sample counts as a member |
| `lambda_prob` | `1.0` | weight of the membership loss terms |
| `lambda_q` | `1.0` | weight of position reconstruction in phase 3; not used with `membership` |
| `lambda_p` | `(0.1, 0.5)` | `(start, stop)` of the velocity-alignment weight, ramped over phase 3 |
| `lambda_v` | `1.0` | weight of the velocity reconstruction error of a phase-space decoder, in phases 2 and 3; phase 3 does not use it if the decoder has a `VelocityWidthNet`; ignored by position-only decoders ([](../how-to/autoencoder.md)) |
| `weight_by_density` | `False` | weight samples by inverse density: `True`, or a mapping of keyword arguments passed to the density estimate; use with care |
| `target_window` | `0.05` | width in $\gamma$ of the running mean the decoder fits in phase 2 |
| `freeze_encoder` | `None` | freeze the encoder during phase 3; `None` freezes it when `membership` is set, and then its membership head still trains |
| `membership` | `None` | a `MixtureMembershipConfig` to turn on outlier rejection, see below |

`TrackTrainer.result` and `TrackPipeline.result` take `track_ends`: `"half_max"` (the
default) puts each end of `track_range` where the line density falls to half, and
`"mask"` puts it from the caps of a mask made by thickening a curve
([](../explanation/density-fields.md)).

## `Plan`

{class}`~phasecurvefit.Plan`: the number of epochs of each training phase. It sets
the length of every schedule of the training.

| Option | Default | Meaning |
|---|---|---|
| `order` | `None` | steps of a `TrackPipeline`'s orderer, whichever it is; `None` runs the orderer's own count (10 epochs for a SOM, 0 for an MST); `TrackTrainer` ignores it |
| `encoder` | `800` | phase 1 epochs |
| `decoder` | `100` | phase 2 epochs |
| `joint` | `200` | phase 3 epochs |

## `MixtureMembershipConfig`

{class}`~phasecurvefit.nn.MixtureMembershipConfig`: the foreground-plus-background
mixture model ([](../how-to/outliers.md)).

| Option | Default | Meaning |
|---|---|---|
| `sigma_init` | `0.1` | starting track half-width, in the normalised coordinates the networks see |
| `sigma_min` | `0.001` | floor on the width |
| `sigma_ceiling` | `(0.5, 0.1)` | `(start, stop)` of the width ceiling, shrunk geometrically over training; the trained width stays capped at the last ceiling the fit used (`stop` after a full joint phase when the joint plan is more than one epoch, `start` when the plan is one epoch or none) |
| `warmup_frac` | `0.3` | fraction of training spent ramping the membership term in |
| `background_density` | `None` | the background density $\rho_{\mathrm{bg}}$; `None` computes it from the extent of the training positions |
| `background_inflate` | `1.0` | inflation of that extent when `background_density` is `None`, and of the velocity extent when `velocity_background_density` is `None`; raise it if the stars do not fill the survey footprint |
| `width_size` | `32` | width of the network that predicts the track width |
| `depth` | `2` | depth of that network |
| `lambda_velocity` | `1.0` | weight of the velocity-alignment term, reweighted by membership; 0 turns it off |
| `velocity_membership` | `False` | for a phase-space decoder, put the velocity into the mixture: a velocity Gaussian in the foreground and a flat velocity density in the background |
| `velocity_background_density` | `None` | the flat velocity background density, split evenly over the axes; `None` derives it from the extent of the training velocities, times `background_inflate` |
