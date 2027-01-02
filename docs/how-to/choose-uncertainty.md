# Choose between a bootstrap and a NumPyro posterior

This guide helps you pick how to get the uncertainty of a track. Start with the
bootstrap. Move to a posterior when you can write down what you want to infer.

| If you | Use |
|---|---|
| want a band on the track and nothing else | {func}`~phasecurvefit.bootstrap` |
| have no likelihood or priors in mind | {func}`~phasecurvefit.bootstrap` |
| want the ordering's own uncertainty in the band | {func}`~phasecurvefit.bootstrap` |
| want a physical parameter, such as the pitch angle of a spiral | a NumPyro model with a {class}`~phasecurvefit.tracks.FunctionTrack` ([](function-track.md)) |
| can describe the background | a NumPyro model, with that background as `bg=` ([](numpyro.md)) |
| have a second stream, or other data that share parameters with this one | a NumPyro model that holds both |
| have the pixels of an image | neither band as it stands ([](../explanation/density-fields.md)) |

## Get the band

Both give a {class}`~phasecurvefit.TrackEnsemble`, so everything after this step is the
same.

For a bootstrap, pass the pipeline and the data. Each refit costs about as much as the
fit itself:

```python
import phasecurvefit as pcf


def band_from_refits(pipe, key, pos, vel):
    return pcf.bootstrap(pipe, key, pos, vel, n_samples=20)
```

For a posterior, pass the function that builds the track from one draw, the draws, and a
track to measure them from:

```python
def band_from_posterior(make_track, draws, reference):
    return pcf.TrackEnsemble.from_draws(make_track, draws, reference=reference)
```

## Use both

Fit the pipeline first in either case. Its $\gamma$ and its track are where a NumPyro model
should start. If you then have both bands, compare their `band_radius` along the track. Each
band is the scatter of its own estimate about its own track, so a narrower band is not a
better one by itself. [](../explanation/track-uncertainty.md#a-posterior-from-your-own-model)
compares what the two include.

## Know the limits

- A bootstrap refit is smoothed in the same way as the fit, so the band does not show the
  bias where a track bends sharply.
  [](../explanation/track-uncertainty.md#measured-calibration) gives its measured
  coverage (v0.4).
- A posterior is only as good as its model. To test yours, simulate data from the fitted
  model, refit, and count how often the band contains the track you simulated from.
