# What phasecurvefit does

Many datasets are samples along a curve in phase space whose order along the curve
is unknown. A stellar stream is the running example: you have each star's position
and velocity, but not where along the stream it sits. Before you can fit a model to
such a curve you need two things: an ordering coordinate for every sample, and a
smooth track through the samples.

phasecurvefit produces both. It takes positions and velocities as two dictionaries
with matching keys, one array per coordinate, in any number of dimensions:

- **An ordering.** {func}`~phasecurvefit.order` returns an
  {class}`~phasecurvefit.orderers.OrderingResult` holding the sample indices in order
  along the curve, and an ordering coordinate $\gamma$ that runs from one end of the
  curve to the other.
- **A smooth track.** An autoencoder learns $\gamma$ for every sample, including any
  the ordering left out, and a mean track $x(\gamma)$ that you can evaluate at any
  $\gamma$. {class}`~phasecurvefit.TrackPipeline` runs the ordering and the fit together.
- **Membership.** A stream-plus-background mixture model gives each sample a
  probability of belonging to the curve, for data with interlopers.
- **An uncertainty.** Refits to resampled data, or draws from a NumPyro model of your
  own, give a band around the track.

(pipeline-map)=

## From data to an answer

In this table `pipe` is a {class}`~phasecurvefit.TrackPipeline`, and `pnp` is {mod}`phasecurvefit.numpyro`.

| Call | Gives you | Go next |
|---|---|---|
| `pcf.order(q, p)` | an `OrderingResult`: the order of the samples, and positions along it at any $\gamma$ | [](../how-to/choose-orderer.md) |
| `state, info = pipe.fit(key, q, p)` | a `FitState`: the trained fit, without the data | [](../how-to/autoencoder.md) |
| `pipe.result(state, q, p)` | a `TrackResult`: the track, and $\gamma$ and membership for every sample | [](../reference/result.md) |
| `pcf.bootstrap(pipe, key, q, p)` | a `TrackEnsemble`: a band from refits | [](../tutorials/bootstrap_band.md) |
| `pipe.track(state)` | the track as a value, with its `frame` | [](../how-to/numpyro.md) |
| `pnp.stream(name, track, w, ...)` in a model of yours | the likelihood of the stars, and each star's membership probability | [](../tutorials/numpyro_stream.md) |
| `pcf.TrackEnsemble.from_draws(make_track, draws, reference=...)` | a `TrackEnsemble`: a band from draws | [](../tutorials/numpyro_stream.md) |

`pipe.fit` runs the ordering itself, so you call `pcf.order` only when the order is all
you want. Stop at `pipe.result` if a track is enough, and at `pcf.bootstrap` if you also
need its uncertainty. The last three rows are for a model of your own.

## The default pipeline

With no other arguments, `pcf.order(pos, vel)` runs two stages. A minimum spanning
tree of the nearest-neighbour graph gives a backbone whose longest path runs from one
end of the curve to the other, so no start point is needed. A one-dimensional
self-organizing map then averages over many samples along that backbone, which
smooths the ordering against local noise. The map needs at least 15 samples, so for fewer,
pass `pcf.orderers.MSTOrderer()` as the orderer. Both stages weigh position against
velocity: two nearby samples moving in different directions are kept apart, so where
a curve crosses itself the ordering usually crosses straight over. It can still take the
wrong branch, so plot the order to check it ([](../how-to/choose-orderer.md)). The
velocities also set the direction, so that $\gamma$ increases along the flow. On a curve that crosses
itself many times, a walk that follows the velocity does better. {class}`~phasecurvefit.TrackPipeline` adds the
autoencoder on top.

Other orderers can replace either stage. The local-flow walk follows the velocity
field from a start point, step by step, and is the better choice when a curve
crosses itself. [](is-it-right.md) matches your data to an orderer.

## Built on JAX

The orderers, distance metrics and neural networks are written in JAX and are
[Equinox](https://docs.kidger.site/equinox/) modules. The orderers work under `jit`,
`vmap` and `grad`, a whole fit works under `jit` and `vmap`, and everything runs on CPU
or GPU. [](../how-to/jax.md) lists the exceptions.
Inputs may carry physical units through [`unxt`](https://unxt.readthedocs.io).

## Read next

- [](is-it-right.md): which call suits your data.
- [](quickstart.md): a first ordering and track, step by step.
- [](../explanation/index.md): how each stage works.
