"""`Plan`: how many epochs each training phase is scheduled for."""

__all__: tuple[str, ...] = ("Plan",)

import dataclasses
from typing import Any

import equinox as eqx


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

    encoder: int = eqx.field(static=True, default=800)
    decoder: int = eqx.field(static=True, default=100)
    joint: int = eqx.field(static=True, default=200)

    def __check_init__(self) -> None:
        for name in ("encoder", "decoder", "joint"):
            n = getattr(self, name)
            if not isinstance(n, int) or n < 0:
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
        """The counts in phase order: ``(encoder, decoder, joint)``."""
        return (self.encoder, self.decoder, self.joint)
