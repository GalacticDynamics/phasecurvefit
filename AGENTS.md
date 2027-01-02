# Project Overview

`phasecurvefit` is a JAX-native library for ordering phase-space observations
using a variety of tools.

- **Language**: Python 3.12+
- **JAX integration**: All core operations are JIT-compatible, differentiable,
  and work with `vmap`. Objects are PyTrees via Equinox.
- **Design goals**: Maximum performance, pluggable components (metrics,
  strategies), optional unit support via `unxt`

## Code graph

This repository has a committed graphify knowledge graph at
`graphify-out/graph.json`: every symbol, the links between them, the
architectural hubs, and which subsystem each symbol belongs to. It is built from
the source by tree-sitter, so it is as current as the last commit.

Querying it is cheaper and more accurate than grepping. The rules:

- For any question about this codebase, query the graph **before** your first
  grep, glob or source-file read:
  - `graphify query "<question>"` — a scoped subgraph for a plain-language
    question
  - `graphify explain "<symbol>"` — one symbol and its neighbours
  - `graphify path "<A>" "<B>"` — how two things connect
  - `graphify-out/GRAPH_REPORT.md` — hubs and subsystems, for broad architecture
    review only. It is not committed: `graphify update` writes it, so run that
    first in a fresh clone

  Read source files for the lines a query has already located, not to find them.

- Put this rule in every subagent prompt you write that explores the code. A
  subagent that greps from scratch undoes the point of the graph.
- After changing code, refresh it: `PYTHONHASHSEED=0 graphify update . --force`
  — tree-sitter only, no model call, no network. `--force` keeps your rebuild
  equal to the one the commit hook and CI produce; without it the rebuild is
  incremental and drifts.
- Ignore `built_at_commit` in the graph, and `GRAPH_REPORT.md`'s "built from
  commit … compare to check if the graph is stale". `update` does not rewrite
  that field, so it names an old commit for ever and is not a staleness signal.
  Do not rebuild on the strength of it.
- Use the pinned release, the one in `.pre-commit-config.yaml`, so your rebuild
  clusters the same way the hook does:
  `uvx --from graphifyy==0.9.125 graphify ...`.
- `graphify-out/graph.json` is generated. Do not read it directly, do not review
  it in a diff, and do not hand-resolve a conflict in it: rebuild it instead.
- A rebuild that rewrites the graph in this checkout is **expected** if the
  package has been installed or the tests have been run here: graphify's output
  depends on which files are on disk, and the generated
  `src/phasecurvefit/_version.py` is enough to move community numbering. Stage
  it and commit; it is not a bug and not a reason to skip the hook.
- Skip the graph only when the task is about the graph tooling itself being
  stale or wrong, or when asked to. An uncommitted or just-rebuilt graph file is
  normal and is not a reason to skip it.
- Contributor-facing details, including the one-time merge-driver setup, are in
  [docs/contributing.md](docs/contributing.md#the-code-graph).

## Main Components

### Ordering (`phasecurvefit.order`, `phasecurvefit.orderers`)

- `order(positions, velocities, orderer=None)`: Main entry point. Returns an
  `OrderingResult`. With no `orderer` it runs the default orderer
  (`_src/orderers/defaults.py`): an MST backbone refined by a 15-prototype SOM
  (`MSTOrderer(...) | SOMOrderer(...)`). It raises a `ValueError` for fewer than
  15 tracers; pass `MSTOrderer()` for small data.
- Orderers (`phasecurvefit.orderers`), all subclasses of `AbstractOrderer`:
  - `LocalFlowOrderer`: the local-flow walk (Nibauer et al. 2022); takes a
    `WalkConfig`, `metric_scale`, `start_idx`, `direction`, `max_dist`, etc.
  - `MSTOrderer`: velocity-aware minimum-spanning-tree backbone, with optional
    edge-length sigma-clipping (`edge_clip_sigma`) for outlier rejection.
  - `SOMOrderer`: 1-D Self-Organizing Map (Starkman et al. 2023); see also the
    `phasecurvefit.som` module.
  - `RidgeOrderer`: backbone along the ridge of the weighted sample density
    (Gaussian KDE + shortest path between the dense-core ends, trimmed and
    smoothed); built for density fields, ignores velocities
  - `ChainOrderer`: runs stages in sequence, threading each result into the next
    as `prior`. Built with `|`, e.g. `MSTOrderer(k=10) | LocalFlowOrderer()`.
- `TrackPipeline(orderer=None, trainer=None, plan=None)`: end to end — orders,
  then builds and trains a `PathAutoencoder`, as one State-based fit:
  `state, info = pipe.fit(key, q, p)`, then `pipe.result(state, q, p)` (a
  `TrackResult`), `pipe.project`, `pipe.run` (more epochs; checks the data
  hash), `pipe.restart`, `pipe.params` (`FitParams`, to save or start from). The
  default orderer adds a `SOMMixture`. `Plan.order` sets the orderer's steps.
- `bootstrap(pipe, key, q, p, n_samples=...)` refits the track on resampled data
  (one `filter_vmap` program) and returns a `TrackEnsemble` whose members are
  applied to all the data; `combine_results` merges results.
- `TrackEnsemble` is a reference track, a pytree of draws with a leading axis
  and a function `make` from one draw to a track (`offsets`, `band_radius`,
  `len(ens)`, `ens[i]`). `TrackEnsemble.from_draws(make, draws, reference=...)`
  builds it from any draws, such as a NumPyro posterior; `make` runs inside the
  `vmap`.
- `fit_track`, `bootstrap_track` and `default_pipeline` were **removed** in
  v0.5; `AutoencoderResult` is now `TrackResult`.
- `walk_local_flow` was **removed** in v0.4; use `order()` with
  `LocalFlowOrderer`.
- `WalkConfig(metric=..., strategy=...)` composes a distance metric and a query
  strategy.
- Phase-space data: Two dicts with matching keys, e.g.,
  `{"x": array, "y": array}` for positions and velocities.

### Tracks and NumPyro (`phasecurvefit.tracks`, `phasecurvefit.numpyro`)

- `phasecurvefit.tracks` (no NumPyro import): `Frame` (data ↔ model
  coordinates), `AbstractTrack` and its `NNTrack` (from `pipe.track(state)`),
  `HSGPTrack` (started from `hsgp_start`), `FunctionTrack`; `VelocityTie`
- `phasecurvefit.numpyro` (extra `numpyro`, never imported by
  `import phasecurvefit`): `StreamDist`, `stream`, `uniform_background`,
  `bayes_module`, `from_numpyro`. `StreamDist` wraps NumPyro's mixtures. Use
  NumPyro's own functions where it has them: `eqx_module` for weights as params,
  `init_to_mean` to start at trained weights
- The library sets no priors on track parameters, except on network weights in
  `bayes_module`. Track-level terms (coupling, your own) stay out of the
  per-star `log_prob`; the user's model adds them once

### Neighbor Search (`phasecurvefit.neighbors`)

Exact k-nearest-neighbor backends selectable per orderer (e.g. `MSTOrderer`):
`BucketKDTree` and `BruteForce` (JAX-native, traceable), `JaxKD` (optional
`jaxkd`), `SciPy` (`cKDTree`, eager-only, fastest on CPU), all subclasses of
`AbstractNeighborSearch`.

### Distance Metrics (`phasecurvefit.metrics`)

Pluggable metrics determine how the algorithm selects the next point:

- `AlignedMomentumDistanceMetric` (default): NN+p metric with velocity alignment
- `FullPhaseSpaceDistanceMetric`: True 6D Euclidean distance
- `SpatialDistanceMetric`: Position-only (standard nearest-neighbor)
- `AbstractDistanceMetric`: Base class for custom metrics

### Query Strategies (`phasecurvefit.strats`)

Strategies control how neighbors are found:

- `BruteForce()`: Default, computes distances to all points
- `KDTree(k=...)`: KD-tree prefiltering (requires `jaxkd`). `k` counts usable
  neighbors: the query point itself is excluded, and `k` is clamped to the
  number of points.

### Neural Networks (`phasecurvefit.nn`)

Networks for interpolating skipped tracers (Appendix A.2 of the paper) and
modelling the track. Training is built on `jaxmore.nn`.

- `PathAutoencoder` (`AbstractAutoencoder`): Maps phase-space → ordering
  parameter γ; decoders include `EncoderExternalDecoder` and
  `RunningMeanDecoder`
- `OrderingNet`, `TrackNet` / `FourierTrackNet`: ordering and track networks
  (`AbstractTrackNet`)
- `PhaseSpaceTrackNet` (`AbstractPhaseSpaceTrackNet`): decoder mapping γ → (q,
  v), i.e. a track with velocities; `SharedPhaseSpaceTrackNet` does the same
  with one trunk and two linear heads
- Tangent couplings (`AbstractCoupling`): `SoftTangentCoupling` (constant
  concentration) and `LearnedTangentCoupling` (fitted κ(γ)) are von Mises-Fisher
  priors on the angle between a track's velocity and its tangent, used with the
  phase-space decoders
- `TrackTrainer` (static loss weights, optimizer, batch size; hashable) trains
  the autoencoder: `init(key, q, p, ordering, plan=, decoder=)`,
  `prepare(q, p, ordering)` (data padded to `jaxknn.bucket(N)` rows),
  `run(state, data)` / `step`, `result(..., track_ends=)`. `train_ordering_net`
  with `OrderingTrainingConfig` trains an encoder alone
- Resumable training: `Plan` (`order` steps for the orderer, then epochs per
  phase, static), `TrainState` (model, optimizer states, `done` / `planned`,
  `phase_ends`, `log_bg_density`, `log_bg_velocity`, keys; one pytree structure
  for its whole life), driven by `TrackTrainer.run`. A phase run for n1 and then
  n2 epochs equals one run of n1 + n2: epoch keys are
  `fold_in(fold_in(key, phase), epoch)` and every schedule is a clipped function
  of the global epoch and the planned length
- `fill_ordering_gaps(result, autoencoder)`: Fill in skipped indices
- Membership / outlier rejection (Hogg, Bovy & Lang 2010, sec. 3):
  `MixtureMembershipConfig`, `posterior_membership`, `mixture_membership_loss`,
  etc.

### Unit Support (`unxt` integration)

When `unxt` is installed, `order` accepts `Quantity` values:

```python
import phasecurvefit as pcf
import unxt as u

pos = {"x": u.Q([0, 1, 2], "kpc"), "y": u.Q([0, 0.5, 1], "kpc")}
vel = {"x": u.Q([1, 1, 1], "km/s"), "y": u.Q([0.5, 0.5, 0.5], "km/s")}
orderer = pcf.orderers.LocalFlowOrderer(metric_scale=u.Q(1.0, "kpc"))
meta = pcf.StateMetadata(usys=u.unitsystems.galactic)
result = pcf.order(pos, vel, orderer, metadata=meta)
```

Quantity inputs require a unit system via `metadata=StateMetadata(usys=...)`;
without it the orderers raise. The orderers strip units at the API and put them
back on the result (see "Units in the orderers" below).

## Folder Structure

- `/src/phasecurvefit/`: Public API
  - `__init__.py`: Main exports (`order`, `TrackPipeline`, `bootstrap`,
    `TrackEnsemble`, `Plan`, `TrackResult`, `combine_results`, `WalkConfig`,
    `StateMetadata`, result types)
  - `orderers.py`: Orderer classes and `OrderingResult`
  - `som.py`: Self-Organizing Map
  - `neighbors.py`: Neighbor-search backends
  - `metrics.py`: Distance metric classes
  - `strats.py`: Query strategy classes
  - `nn.py`: Neural network module
  - `tracks.py`, `numpyro.py`: tracks as values, streams as NumPyro
    distributions
  - `w.py`: Phase-space utilities (distances, directions, similarities)
- `/src/phasecurvefit/_src/`: Private implementation
  - `orderers/`: `base.py` (`order()`, `AbstractOrderer`), `localflow.py`,
    `mst.py`, `som.py`, `ridge.py`, `chain.py`, `defaults.py`, `result.py`
    (`OrderingResult`)
  - `graph/`: Graph primitives for the MST orderer (Borůvka, edges, clipping,
    connection, pointer, tree)
  - `neighbors.py`: Neighbor-search backends
  - `algorithm.py`: Local-flow walk implementation, `StateMetadata`
  - `abstract_result.py`: Shared result base class
  - `som.py`: SOM implementation
  - `pipeline.py`: `TrackPipeline`, `FitState`, `FitParams`, `FitInfo`,
    `bootstrap`, `TrackEnsemble`
  - `nn/`: Neural networks, training, and membership (Equinox), including
    `track_net.py`, `phase_space_track_net.py`, and `coupling.py`
  - `tracks/`: `frame.py`, `track.py` (no NumPyro); `stream.py`, `modules.py`
    (NumPyro)
  - `metrics.py`: Metric base classes and implementations
  - `strategies.py`: Query strategy classes
  - `query_config.py`: `WalkConfig`
  - `phasespace.py`: Phase-space operations
- `/src/phasecurvefit/_interop/`: Optional dependency integrations
  - `interop_unxt.py`: `unxt` Quantity support: the orderers' unit-stripping
    dispatches, plus plum and Quax dispatches for the phase-space utilities
- `/docs/`: Diátaxis layout. `start/` (what it does, is it right, install,
  quickstart), `tutorials/` (lessons, executed notebooks), `examples/` (whole
  analyses, executed notebooks), `how-to/` ("Guides", one task per page),
  `explanation/` ("How it works"), `reference/` (API, options, result, citation;
  `reference/migration/` records API changes per version). Old `guides/*` URLs
  redirect via `redirects` in `docs/conf.py`
- `/tests/`: `unit/`, `integration/`, `smoke/`, `static/` (source-sweep checks),
  `benchmarks/`, and `usage/`

## Coding Style

### Module Structure: `__all__` Before Imports

**CRITICAL**: In all Python modules, `__all__` must be defined **before** any
imports (except `__future__` imports):

```python
"""Module docstring."""

__all__: tuple[str, ...] = (
    "PublicClass",
    "public_function",
)

from collections.abc import Mapping

# ... rest of imports
```

### Key Conventions

- Always use type hints (standard typing, `jaxtyping.Array`)
- `__all__` should be a tuple (not list) for immutability
- **NEVER use `from __future__ import annotations`** — causes issues with Plum
  dispatch and runtime type introspection
- Use `jax.tree.map` and `jax.tree.leaves` for operations on component dicts
- Phase-space notation: `q` for position, `p` for momentum/velocity, `w` for
  full phase-space point
- **Private functions (leading `_`) take their parameters as positional-only**
  (`/`), never as position-or-keyword. Options may still be keyword-only (after
  `*`). This keeps parameter names out of the call contract, so internal helpers
  can rename arguments freely, and matches how JAX and Plum call functions
  (positionally):

  ```python
  from jaxtyping import Array, Float


  def _unit_rows(x: Float[Array, "N D"], /) -> Float[Array, "N D"]:
      ...  # good


  def _unit_rows(x: Float[Array, "N D"]) -> Float[Array, "N D"]:
      ...  # bad
  ```

### Multiple Dispatch with Plum

This package uses `plum-dispatch` for multiple dispatch:

- Check all registered implementations via `function.methods`
- Dispatches exist for plain arrays and `unxt.Quantity` types
- When adding new dispatches, search for existing ones first

### Units in the orderers

Orderers strip units at the API, in one place, and work on bare arrays:

- Every public orderer call that takes data (`pcf.order`, `init`, `step`, `run`,
  `project`) passes it through `strip_units`. That converts Quantity positions
  and velocities into `metadata`'s unit system. `_with_usys` converts Quantity
  hyperparameters (`metric_scale`, `max_dist`, `bandwidth`) the same way, with
  `ustrip_scalar`.
- A State holds bare numbers in that unit system, never Quantities.
- `project` puts the units back with `attach_units`: positions and velocities as
  given, `backbone` per component, `chord` in the shared length unit.
- The private hooks (`_init`, `_step`, `_run`, `_project`) only see bare arrays.
  Do not strip or attach units inside them, and do not add a per-orderer
  Quantity dispatch. A new orderer gets unit support from the base class.
- Each of `strip_units`, `ustrip_scalar` and `attach_units` has a plain version
  in `_src/orderers/base.py` and a Quantity version in
  `_interop/interop_unxt.py`. A new result field that carries a unit needs a
  line in the Quantity `attach_units`.

Outside the orderers, Quantities still flow through: the phase-space utilities
(`w.py`) and `StandardScalerNormalizer` have plum Quantity dispatches, and
`interop_unxt.py` registers Quax rules for the JAX primitives they need (e.g.
`scatter_p`). Do not strip units there.

## Tooling

- **Package manager**: `uv` for dependency and environment management
- **Task runner**: `nox` for all development tasks
- **Linting**: `ruff` (check and format), configured in `pyproject.toml`
- **Type checking**: `mypy` with strict settings

Common commands:

```bash
uv run nox -s lint      # Run linters (pre-commit + ruff, mypy)
uv run nox -s mypy      # Type-check src/ and tests/ with mypy
uv run nox -s test      # Run pytest suite
uv run pytest           # Run tests directly (README, docs, src, tests)
uv run pre-commit run -a # Run all pre-commit hooks
```

## Testing

- Use `pytest` for all test suites
- Add unit tests for every new function or class
- Test JAX compatibility (`jit`, `vmap`, `grad`) where applicable
- Tests for Quantity support in `tests/unit/test_quantity_support.py`,
  `tests/unit/test_interop_unxt.py`, and `tests/unit/test_orderers_unxt.py`
- Tests run with beartype runtime type checking and warnings as errors
- Assertions should be atomic (no `assert a and b`, use separate asserts)

## Architecture Notes

### Result Structure

`OrderingResult` (returned by all orderers) contains:

- `indices`: Array of indices in order (`-1` for unvisited slots; never use
  these directly as indices)
- `positions`: Original (not reordered) position dict
- `velocities`: Original velocity dict
- `gamma_range`: Valid range of the ordering parameter for `__call__`
- `backbone`: Optional ordered polyline (e.g. from `MSTOrderer`); `__call__`
  interpolates along it, or along the visited observations if `None`

`WalkLocalFlowResult` (from `LocalFlowOrderer`) is a thin subclass.

## Final Notes

- Preserve JAX compatibility above all — functions must work with `jit`, `vmap`
- Use dict-based APIs for flexibility with different coordinate systems
- When extending metrics or strategies, follow existing patterns
- Documentation examples must be executable (tested via Sybil)
