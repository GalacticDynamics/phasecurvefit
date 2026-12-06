"""`EqxScanTrainer.fit` gives `init` and `run` independent keys."""

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from jaxmore.nn import masked_mean

from phasecurvefit._src.nn.trainer import EqxScanTrainer, PhaseConfig, eqx_step


class _Recorder(EqxScanTrainer):
    """Records the keys that `fit` hands to `init` and to `run`."""

    seen: dict[str, Any]

    def init(self, *args: Any, key: Any, **kw: Any) -> Any:  # type: ignore[override]
        self.seen["init"] = key
        return super().init(*args, key=key, **kw)

    def run(self, *args: Any, key: Any, **kw: Any) -> Any:
        self.seen["run"] = key
        return super().run(*args, key=key, **kw)


def _loss(model, x, mask, *, key):
    del key
    return jnp.mean(jnp.sum((jax.vmap(model)(x) - x) ** 2, axis=1) * mask)


def test_init_and_run_get_different_keys():
    seen: dict[str, Any] = {}
    config = PhaseConfig(n_epochs=1, batch_size=4, show_pbar=False)
    trainer = _Recorder(
        make_step=eqx.Partial(eqx_step, loss_fn=_loss, optimizer=config.optimizer),
        loss_agg_fn=masked_mean,
    )
    object.__setattr__(trainer, "seen", seen)
    model = eqx.nn.Linear(2, 2, key=jr.key(0))
    key = jr.key(7)

    trainer.fit(
        model,
        (jnp.zeros((8, 2)),),
        jnp.ones(8, dtype=bool),
        config,
        key=key,
    )

    assert "init" in seen
    assert "run" in seen
    assert not jnp.array_equal(jr.key_data(seen["init"]), jr.key_data(seen["run"]))
    assert not jnp.array_equal(jr.key_data(seen["init"]), jr.key_data(key))
    assert not jnp.array_equal(jr.key_data(seen["run"]), jr.key_data(key))
