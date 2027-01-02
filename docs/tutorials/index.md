# Tutorials

New to phasecurvefit? Work through the first group in order. Each page takes the same
steps from simulated data to a result you can see. For whole analyses with the numbers
to check them against, see the [](../examples/index.md).

The notebooks need the `tutorials` extra, which adds `matplotlib` and `galax`
([](../start/install.md)). Continuous integration runs every notebook on each
change, so each one is checked to run with the current code.

## Learn the pipeline

- [](../start/quickstart.md): shuffled points become an ordering and a track.
  **Start here.**
- [](bootstrap_band.md): refit the pipeline to resampled data and draw a band around the
  track.
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticDynamics/phasecurvefit/blob/main/docs/tutorials/bootstrap_band.ipynb)
- [](numpyro_stream.md): write a model of the same stars in NumPyro and draw its band
  beside the first.
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticDynamics/phasecurvefit/blob/main/docs/tutorials/numpyro_stream.ipynb)

## Longer analyses

These pages each work through one kind of data in detail. Pick the one that matches
yours.

### A stream with velocities

- [](stream_autoencoder.md): order a simulated stellar stream from its progenitor,
  fit its mean track, and read the training loss.
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticDynamics/phasecurvefit/blob/main/docs/tutorials/stream_autoencoder.ipynb)
- [](stream_runningmean.md): a faster, training-free mean track for the same
  stream, and when it is accurate enough.
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticDynamics/phasecurvefit/blob/main/docs/tutorials/stream_runningmean.ipynb)
- [](phase_space_track.md): fit a track in position *and* velocity, with a learned
  coupling that shows where the velocity departs from the path, and why the loss
  weights matter.
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticDynamics/phasecurvefit/blob/main/docs/tutorials/phase_space_track.ipynb)

### No known start point

- [](stream_mst.md): order a stream with no progenitor or start index, and reject
  injected interlopers.
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticDynamics/phasecurvefit/blob/main/docs/tutorials/stream_mst.ipynb)
- [](epitrochoid_mst.md): why the MST needs velocities on a self-crossing curve,
  and a Fourier-feature decoder.
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticDynamics/phasecurvefit/blob/main/docs/tutorials/epitrochoid_mst.ipynb)

### A curve that crosses itself

- [](epitrochoid_autoencoder.md): order a curve that crosses itself, using
  velocities to stay on the right strand.
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticDynamics/phasecurvefit/blob/main/docs/tutorials/epitrochoid_autoencoder.ipynb)
- [](epitrochoid_runningmean.md): why a running mean cuts inside tight bends, and
  how the window size controls it.
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticDynamics/phasecurvefit/blob/main/docs/tutorials/epitrochoid_runningmean.ipynb)

### Contaminated data

- [](outlier_rejection.md): reject interlopers with a stream-plus-background mixture
  model, and see why the orderers alone can't.
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticDynamics/phasecurvefit/blob/main/docs/tutorials/outlier_rejection.ipynb)

### An image or density map

- [](density_fields.md): fit a track through an image of a wide, diffuse curve, with
  each pixel a sample weighted by its value.
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GalacticDynamics/phasecurvefit/blob/main/docs/tutorials/density_fields.ipynb)

```{toctree}
:maxdepth: 1
:hidden:

bootstrap_band
numpyro_stream
stream_autoencoder
stream_runningmean
phase_space_track
stream_mst
epitrochoid_mst
epitrochoid_autoencoder
epitrochoid_runningmean
outlier_rejection
density_fields
```
