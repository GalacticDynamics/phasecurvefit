"""Network weights as NumPyro sites, through ``numpyro.contrib.module``.

The site names are NumPyro's own. For a part ``decoder`` of a track registered as
``trk``:

- ``trk/decoder$params``: the param site that holds every weight;
- ``trk/decoder/q.mlp.layers[2].weight``: the sample site of one weight array, for a
  Bayesian module.
"""

__all__: tuple[str, ...] = (
    "bayes_module",
    "from_numpyro",
)

from collections.abc import Iterable, Mapping
from operator import attrgetter
from typing import Any, Literal

import equinox as eqx
import jax.tree_util as jtu
import numpyro.distributions as dist
from numpyro.contrib.module import random_eqx_module

from phasecurvefit._src.nn.coupling import AbstractCoupling
from phasecurvefit._src.nn.membership import WidthNet
from phasecurvefit._src.nn.phase_space_track_net import SharedPhaseSpaceTrackNet
from phasecurvefit._src.pipeline import FitParams
from phasecurvefit._src.tracks.track import AbstractTrack

_PARTS = ("decoder", "width")


def _weights(module: Any, /) -> dict[str, Any]:
    """Map NumPyro's name of each weight array to the array."""
    leaves = jtu.tree_leaves_with_path(eqx.filter(module, eqx.is_inexact_array))
    return {jtu.keystr(path)[1:]: leaf for path, leaf in leaves}


def _set_cap(module: Any, cap: Any, /) -> Any:
    """Set a width net's ``sigma_max``: a limit, which training never moves."""
    if not isinstance(module, WidthNet):
        return module
    return eqx.tree_at(lambda m: m.sigma_max, module, cap, is_leaf=lambda x: x is None)


def _with_weights(module: Any, new: Mapping[str, Any], /) -> Any:
    def swap(path: Any, leaf: Any, /) -> Any:
        return new.get(jtu.keystr(path)[1:], leaf)

    return jtu.tree_map_with_path(swap, module)


def _last_layers(module: Any, /) -> list[str]:
    """Names of the weights in the last layer of every MLP, leaving out a coupling's.

    The last layers of a shared decoder are its two heads, not the end of its trunk.
    """
    names = []
    if isinstance(module, SharedPhaseSpaceTrackNet):
        names = [k for k in _weights(module) if k.startswith(("q_head.", "v_head."))]
        module = eqx.tree_at(lambda m: m.trunk, module, None)

    def stop(x: Any, /) -> bool:
        return isinstance(x, eqx.nn.MLP | AbstractCoupling)

    for path, node in jtu.tree_leaves_with_path(module, is_leaf=stop):
        if isinstance(node, eqx.nn.MLP):
            head = f"{jtu.keystr(path)}.layers[{len(node.layers) - 1}]"[1:]
            names += [f"{head}.{k}" for k in _weights(node.layers[-1])]
    return names


def _part(track: AbstractTrack, part: str, /) -> Any:
    module = getattr(track, part, None)
    if module is None:
        msg = f"this {type(track).__name__} has no {part!r} to register."
        raise ValueError(msg)
    return module


def _swap_part(track: AbstractTrack, part: str, new: Any, /) -> Any:
    return eqx.tree_at(lambda t: getattr(t, part), track, new)


def _priors_at(
    module: eqx.Module, scale: float, keys: Iterable[str] | Literal["last"] | None, /
) -> dict[str, dist.Distribution]:
    """Return a normal prior on weights of ``module``, centred on their values.

    ``keys`` is as in `bayes_module`.
    """
    weights = _weights(_set_cap(module, None))
    names = (
        weights if keys is None else _last_layers(module) if keys == "last" else keys
    )
    names = list(names)
    if not names:
        msg = f"no MLP to take a last layer of; pass keys= from {sorted(weights)}."
        raise ValueError(msg)
    unknown = [k for k in names if k not in weights]
    if unknown:
        msg = f"no weights named {unknown}; the module has {sorted(weights)}."
        raise ValueError(msg)
    return {k: dist.Normal(weights[k], scale) for k in names}


def bayes_module(
    name: str,
    track: AbstractTrack,
    part: str = "decoder",
    *,
    scale: float = 0.05,
    keys: Iterable[str] | Literal["last"] | None = "last",
) -> Any:
    """Put priors on network weights of a track, centred on their trained values.

    Call it inside a model. Each weight array in ``keys`` is a sample site,
    ``{name}/{part}/{key}``. The other weights are in the param site
    ``{name}/{part}$params``: NUTS holds them fixed, and SVI optimises them.

    Inference does not start the sample sites at the trained weights by itself: guides
    and NUTS draw a start that ignores the prior. Pass ``numpyro.infer.init_to_mean``
    as the ``init_loc_fn`` of a guide or the ``init_strategy`` of NUTS, which starts
    every site at the mean of its prior, and so these at the trained weights.

    Parameters
    ----------
    name
        Prefix of the sites. Two tracks of one model need two names, or they share
        weights.
    track
        A track with networks, such as an `~phasecurvefit.tracks.NNTrack`.
    part
        The network: ``"decoder"`` or ``"width"``.
    scale
        Standard deviation of every prior.
    keys
        Names of the weight arrays, as in NumPyro's ``random_eqx_module``, such as
        ``"mlp.layers[2].weight"``. ``None`` takes all. ``"last"`` takes the last layer
        of every network but a coupling's: the position's, the velocity's (the two
        heads of a `~phasecurvefit.nn.SharedPhaseSpaceTrackNet`) and that of a fitted
        velocity width, ``v_width``.

    """
    net = _part(track, part)
    prior = _priors_at(net, scale, keys)
    new = random_eqx_module(f"{name}/{part}", _set_cap(net, None), prior=prior)
    return _swap_part(track, part, _set_cap(new, getattr(net, "sigma_max", None)))


def from_numpyro(
    values: Mapping[str, Any], /, *, base: FitParams, name: str
) -> FitParams:
    """Return ``base`` with network weights from one draw of a NumPyro model.

    Use it to put inferred weights back into a fit's parameters, to save them or to go
    on training from them.

    Parameters
    ----------
    values
        Values by site name: params, samples, or both together. Other sites are
        ignored. After SVI on a `bayes_module` the weights are in both, so pass
        ``result.params | guide.median(result.params)``. For many draws, map over
        them with ``eqx.filter_vmap``.
    base
        The fit the model's track came from.
    name
        The name given to `bayes_module`, or the part of an ``eqx_module`` name before
        ``/decoder`` or ``/width``.

    """
    model: Any = base.nn.model
    found = False
    for part in _PARTS:
        net, site = getattr(model, part), f"{name}/{part}"
        if net is None:
            continue
        if f"{site}$params" in values:
            new, found = values[f"{site}$params"], True
            net = eqx.combine(new, net)
        drawn = {
            k: values[f"{site}/{k}"] for k in _weights(net) if f"{site}/{k}" in values
        }
        found = found or bool(drawn)
        net = _with_weights(net, drawn)
        model = eqx.tree_at(attrgetter(part), model, net)
    if not found:
        msg = f"values has no weights under {name!r}; it has {sorted(values)}."
        raise ValueError(msg)
    return eqx.tree_at(lambda f: f.nn.model, base, model)
