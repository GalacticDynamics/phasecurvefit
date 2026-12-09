"""`Plan`: how many epochs each training phase is scheduled for."""

__all__: tuple[str, ...] = ("Plan",)

import dataclasses
import operator
from typing import Any

import equinox as eqx


def _as_count(n: Any, /) -> int:
    """Return ``n`` as a Python int; numpy integers pass, floats and bools do not."""
    if isinstance(n, bool):
        msg = f"an epoch count must be an int, got {n!r}."
        raise TypeError(msg)
    try:
        return operator.index(n)
    except TypeError:
        msg = f"an epoch count must be a non-negative int, got {n!r}."
        raise ValueError(msg) from None


class Plan(eqx.Module):
    r"""Epochs scheduled for each phase of autoencoder training.

    The counts are static: they set the length of every schedule (the velocity
    weight $\lambda_p$, the width ceiling, the membership and coupling ramps),
    and so are part of what a compiled training program is specialised to.

    Parameters
    ----------
    encoder, decoder, joint
        Epochs of phase 1 (the `OrderingNet`), phase 2 (the track net, with the
        encoder frozen) and phase 3 (encoder and decoder together).

    Examples
    --------
    >>> from phasecurvefit.nn import Plan
    >>> plan = Plan(encoder=800, decoder=100, joint=200)
    >>> plan.replace(joint=400)
    Plan(encoder=800, decoder=100, joint=400)

    """

    encoder: int = eqx.field(static=True, default=800, converter=_as_count)
    decoder: int = eqx.field(static=True, default=100, converter=_as_count)
    joint: int = eqx.field(static=True, default=200, converter=_as_count)

    def __check_init__(self) -> None:
        for name in ("encoder", "decoder", "joint"):
            n = getattr(self, name)
            if n < 0:
                msg = f"Plan.{name} must be a non-negative int, got {n!r}."
                raise ValueError(msg)

    def __repr__(self) -> str:
        return (
            f"Plan(encoder={self.encoder}, decoder={self.decoder}, joint={self.joint})"
        )

    def replace(self, **changes: Any) -> "Plan":
        """Return a copy with some counts changed."""
        return dataclasses.replace(self, **changes)

    @property
    def counts(self) -> tuple[int, int, int]:
        """Return the counts as ``(encoder, decoder, joint)``."""
        return (self.encoder, self.decoder, self.joint)
