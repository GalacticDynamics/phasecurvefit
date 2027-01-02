# phasecurvefit: Construct Paths through Phase-Space Points

[![PyPI version](https://img.shields.io/pypi/v/phasecurvefit.svg)](https://pypi.org/project/phasecurvefit/)
[![Python versions](https://img.shields.io/pypi/pyversions/phasecurvefit.svg)](https://pypi.org/project/phasecurvefit/)
[![CI](https://github.com/GalacticDynamics/phasecurvefit/actions/workflows/ci.yml/badge.svg)](https://github.com/GalacticDynamics/phasecurvefit/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/GalacticDynamics/phasecurvefit/branch/main/graph/badge.svg)](https://codecov.io/gh/GalacticDynamics/phasecurvefit)
[![Docs](https://github.com/GalacticDynamics/phasecurvefit/actions/workflows/docs.yml/badge.svg)](https://galacticdynamics.github.io/phasecurvefit/)
[![CITATION.cff](https://github.com/GalacticDynamics/phasecurvefit/actions/workflows/cff-validator.yml/badge.svg)](https://github.com/GalacticDynamics/phasecurvefit/actions/workflows/cff-validator.yml)
[![pyOpenSci Peer-Reviewed](https://pyopensci.org/badges/peer-reviewed.svg)](https://github.com/pyOpenSci/software-submission/issues/285)

Construct paths through phase-Space points, supporting many different
algorithms.

## Why phasecurvefit?

Many datasets are samples along a curve in phase space whose order along the
curve is unknown. Before fitting a model to such a curve you need an ordering
coordinate for every sample and a smooth track through them. A position-only
nearest-neighbor or clustering method breaks down where curves cross or fold
back on themselves, so phasecurvefit uses velocities as well as positions. The
default pipeline finds the two ends of the curve itself, an autoencoder fills in
any samples the ordering left out, and a mixture model gives each sample a
membership probability for data with interlopers. Everything is built on JAX and
works with `jit`, `vmap` and `grad` on CPU or GPU, and physical units are
supported through `unxt`. phasecurvefit was built for stellar streams and
applies to any ordered phase-space data. The
[documentation](https://galacticdynamics.github.io/phasecurvefit/latest/start/what-it-does.html)
describes what it does and how to check the result.

## Installation

```bash
pip install "phasecurvefit[all]"
```

Or with uv:

```bash
uv add phasecurvefit --extra all
```

The `all` extra adds the optional `unxt` (physical units), `jaxkd` (KD-tree
query strategy) and `numpyro` (streams in NumPyro models) dependencies. The
[install page](https://galacticdynamics.github.io/phasecurvefit/latest/start/install.html)
lists every extra, and covers GPU installs and installing from source.

## Quick Start

```python
import jax.numpy as jnp
import jax.random as jr
import phasecurvefit as pcf

# Create phase-space observations as dictionaries (Cartesian coordinates)
pos = {
    "x": jnp.array([0.0, 1.0, 2.0, 3.0, 4.0]),
    "y": jnp.array([0.0, 0.5, 1.0, 1.5, 2.0]),
}
vel = {
    "x": jnp.array([1.0, 1.0, 1.0, 1.0, 1.0]),
    "y": jnp.array([0.5, 0.5, 0.5, 0.5, 0.5]),
}

# Step 1: Order the observations along a minimum spanning tree. (With no orderer,
# pcf.order refines the MST with a SOM, which needs at least 15 points.)
result = pcf.order(pos, vel, pcf.orderers.MSTOrderer())
print(result.indices)  # Initial ordering

# Step 2: Set up the training: loss weights in a TrackTrainer, epochs in a Plan
trainer = pcf.nn.TrackTrainer()
plan = pcf.nn.Plan(encoder=100, decoder=100, joint=50)

# Step 3: Build the autoencoder, train it, and read the fit
key = jr.key(0)
state = trainer.init(key, pos, vel, result, plan=plan)
data = trainer.prepare(pos, vel, result)
state, info = trainer.run(state, data)
result = trainer.result(state, pos, vel, result)

print(result.indices)  # Post-training ordering
```

For physical units, other orderers, metrics and query strategies, and the
autoencoder, see:

- [Quick start](https://galacticdynamics.github.io/phasecurvefit/latest/start/quickstart.html)
  and the
  [tutorials](https://galacticdynamics.github.io/phasecurvefit/latest/tutorials/index.html)
- [Choose an orderer](https://galacticdynamics.github.io/phasecurvefit/latest/how-to/choose-orderer.html)
- [Tune the distance metric](https://galacticdynamics.github.io/phasecurvefit/latest/how-to/tune-metric.html)
  and
  [write a custom metric](https://galacticdynamics.github.io/phasecurvefit/latest/how-to/custom-metric.html)
- [Restrict the walk with a KD-tree](https://galacticdynamics.github.io/phasecurvefit/latest/how-to/kdtree.html)
  and
  [write a custom query strategy](https://galacticdynamics.github.io/phasecurvefit/latest/how-to/custom-strategy.html)
- [Put an uncertainty band on the track](https://galacticdynamics.github.io/phasecurvefit/latest/tutorials/bootstrap_band.html)
- [Write a NumPyro stream model](https://galacticdynamics.github.io/phasecurvefit/latest/tutorials/numpyro_stream.html)
- [Use physical units](https://galacticdynamics.github.io/phasecurvefit/latest/how-to/units.html)
- [API reference](https://galacticdynamics.github.io/phasecurvefit/latest/reference/index.html)

## Contributing

Contributions are welcome. See the
[contributing guide](https://galacticdynamics.github.io/phasecurvefit/latest/contributing.html).
The repository ships a queryable code graph for contributors and AI assistants,
described in
[The code graph](https://galacticdynamics.github.io/phasecurvefit/latest/contributing.html#the-code-graph).

## Citation

If you use `phasecurvefit` in published work, please cite the package via its
DOI, together with the paper behind whichever component you used.

[![DOI](https://zenodo.org/badge/1134484136.svg)](https://doi.org/10.5281/zenodo.18714340)

<details>
  <summary>component papers</summary>

- **default pipeline / SOM ordering** (`pcf.order(pos, vel)`, `SOMOrderer`,
  `phasecurvefit.som`) — Starkman et al. (2023), MNRAS 522, 5022,
  [arXiv:2212.00949](https://arxiv.org/abs/2212.00949)
- **momentum-weighted ordering** (`LocalFlowOrderer`) **or the autoencoder**
  (`PathAutoencoder`, `TrackPipeline`) — Nibauer et al. (2022),
  [arXiv:2205.11767](https://arxiv.org/abs/2205.11767)
- **mixture-model membership / outlier rejection** — Hogg, Bovy & Lang (2010),
  [arXiv:1008.4686](https://arxiv.org/abs/1008.4686)

Machine-readable metadata for all of these is in
[`CITATION.cff`](https://github.com/GalacticDynamics/phasecurvefit/blob/main/CITATION.cff);
what to cite for which component, with BibTeX entries, is on the
[Citation page](https://galacticdynamics.github.io/phasecurvefit/latest/reference/citation.html).

</details>

## AI Usage Disclosure

Portions of this codebase (including tests and documentation) were refactored
and generated with the assistance of Language Models. Select algorithms are
implemented by AI against well-tested oracles. All AI contributions have been
and will continue to be reviewed and verified by the human maintainers.
