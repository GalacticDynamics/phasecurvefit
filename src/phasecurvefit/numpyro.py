r"""Streams as NumPyro distributions, inside your own model.

Needs the ``phasecurvefit[numpyro]`` extra, and is not imported by
``import phasecurvefit``. The tracks are in `phasecurvefit.tracks`.

Your model sets the priors: it samples a track's parameters, builds the track from
them, and passes it to `stream`. Only `bayes_module` makes priors, on network weights.

Examples
--------
>>> import jax.numpy as jnp
>>> import numpyro
>>> import numpyro.distributions as dist
>>> import phasecurvefit.numpyro as pnp
>>> from phasecurvefit.tracks import Frame, FunctionTrack

>>> gamma = jnp.linspace(-1.0, 1.0, 50)
>>> line = lambda g, slope: {"x": g, "y": slope * g}
>>> frame = Frame.from_data(line(gamma, 0.5))
>>> w = frame.stack(line(gamma, 0.5))

>>> def model(w):
...     slope = numpyro.sample("slope", dist.Normal(0.0, 1.0))
...     track = FunctionTrack(lambda g: line(g, slope), frame).with_width(0.1)
...     pnp.stream("gd1", track, w, f=0.9, bg=pnp.uniform_background(w))

>>> trace = numpyro.handlers.trace(numpyro.handlers.seed(model, 0)).get_trace(w)
>>> list(trace)
['slope', 'gd1/stars', 'gd1/w', 'gd1/p_member', 'gd1/gamma_mean']

"""

__all__: tuple[str, ...] = (
    "StreamDist",
    "stream",
    "uniform_background",
    "bayes_module",
    "from_numpyro",
)

from ._src.optional_deps import OptDeps

if not OptDeps.NUMPYRO.installed:
    msg = "phasecurvefit.numpyro needs an extra: pip install 'phasecurvefit[numpyro]'."
    raise ImportError(msg)

from ._src.tracks.modules import bayes_module, from_numpyro
from ._src.tracks.stream import StreamDist, stream, uniform_background
