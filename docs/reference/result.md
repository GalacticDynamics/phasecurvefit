# The ordering result

Every orderer returns an {class}`~phasecurvefit.orderers.OrderingResult`. The
local-flow walk returns `WalkLocalFlowResult`, a subclass with the same fields.

## Fields

| Field | Contents |
|---|---|
| `positions` | the input positions, in input order (not reordered) |
| `velocities` | the input velocities, in input order |
| `indices` | sample indices in visit order, padded with `-1` for unvisited samples to a fixed length; never index with it directly |
| `gamma_range` | the range of $\gamma$ that calling the result accepts; `(-1.0, 1.0)` for the MST, the SOM and the default pipeline |
| `backbone` | an ordered polyline that calling the result interpolates along, or `None` for the walk, which interpolates between the visited samples |
| `backbone_size` | the number of valid leading vertices when `backbone` is padded to a fixed shape, as the MST does under `jit`; `None` when every vertex is valid |
| `chord` | arc length along the curve for each sample, in input order, with `nan` for unvisited samples; all built-in orderers set it, and `None` means an orderer did not |
| `position_errors` | the per-tracer 1σ position errors passed to `order()`, a dict with the positions' keys in the caller's units, or `None` when none were passed; no orderer uses them yet, and {meth}`~phasecurvefit.nn.TrackTrainer.prepare` reads them from here |
| `velocity_errors` | the per-tracer 1σ velocity errors passed to `order()`, a dict with the velocities' keys in the caller's units, or `None`; only a phase-space decoder uses them, and {meth}`~phasecurvefit.nn.TrackTrainer.prepare` reads them from here |
| `weights` | the per-sample weights passed to `order()`, in input order, or `None` when none were passed; {meth}`~phasecurvefit.nn.TrackTrainer.prepare` reads them from here |
| `velocity_aware` | whether the orderer's metric uses velocity |

In `indices`, the position in the array is the step along the ordering and the value
is the original sample index:

```text
indices = [3, 7, 1, 5, -1, -1]
#          ^ first is sample 3
#             ^ second is sample 7, and so on
#                      ^ two samples were not visited
```

## Accessors

| Accessor | Returns |
|---|---|
| `ordering` | the visited indices in order: `indices` without the `-1` padding |
| `visited` | a boolean mask over the samples, in input order |
| `n_visited`, `n_skipped` | how many samples were and were not visited |
| `all_visited` | whether every sample was visited |
| `skipped_indices` | the indices of the samples not visited |
| `ordered` | positions and velocities reordered along the ordering |
| `result(gamma)` | positions interpolated at $\gamma$ in `gamma_range` ([](../how-to/interpolate.md)) |

{func}`~phasecurvefit.order_w` also returns the positions and velocities in order.

## The autoencoder's result

{meth}`~phasecurvefit.nn.TrackTrainer.result` and
{meth}`~phasecurvefit.TrackPipeline.result` return a {class}`~phasecurvefit.TrackResult`. It has `positions`,
`velocities` and `gamma_range` as above, plus:

| Field | Contents |
|---|---|
| `indices` | the indices of the samples whose membership probability is at least `member_threshold`, leaving out those with weight 0, sorted by $\gamma$, padded with `-1` to one entry per sample so that its shape does not depend on the data; `indices[indices >= 0]` drops the padding outside `jit` |
| `gamma` | $\gamma$ for every sample; NaN for a sample of weight 0 whose position or velocity is not finite |
| `membership_prob` | the encoder's membership probability for every sample; NaN for a sample of weight 0 whose position or velocity is not finite |
| `model` | the trained network |
| `track_range` | the range of $\gamma$ the track covers, for drawing it. By default each end is where the weighted number of members per unit length along the track falls below half its value just inside; with `track_ends="mask"` each end is read from the cap of a mask. Inside `gamma_range`, which still accepts every sample's $\gamma$ |

Calling it, `result(gamma)`, evaluates the fitted track ([](../how-to/autoencoder.md)).

## The ensemble

{func}`~phasecurvefit.bootstrap` and
{meth}`TrackEnsemble.from_draws <phasecurvefit.TrackEnsemble.from_draws>` return a
{class}`~phasecurvefit.TrackEnsemble`.

| Accessor | Returns |
|---|---|
| `reference` | the track that offsets are measured from; for a bootstrap, the `TrackResult` of the fit to all the data |
| `len(ensemble)` | the number of members |
| `ensemble[i]` | member `i`, a track |
| `offsets(gamma)` | each member's offset vector from the reference, of shape `(members, len(gamma), dimensions)`; NaN where a member does not reach |
| `band_radius(gamma, level)` | the distance from the reference that holds that fraction of the members, which is the radius of the band; NaN where too few reach |

## A track as a value

{meth}`~phasecurvefit.TrackPipeline.track` returns an
{class}`~phasecurvefit.tracks.NNTrack`. The tracks you build yourself,
{class}`~phasecurvefit.tracks.HSGPTrack` and {class}`~phasecurvefit.tracks.FunctionTrack`,
have the same accessors.

| Accessor | Returns |
|---|---|
| `track(gamma)` | positions at $\gamma$, a dict in the units of the frame |
| `frame` | the {class}`~phasecurvefit.tracks.Frame` that maps the data to the array a model uses |
| `mean(gamma)` | the track at one $\gamma$ in the frame: the positions, then any velocities |
| `track_range` | the range of $\gamma$ the track covers |
