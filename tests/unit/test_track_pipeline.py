"""Tests for `TrackPipeline`, `FitState`, `FitParams` and the data hashes."""

import dataclasses
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phasecurvefit as pcf
from phasecurvefit._src.pipeline import tree_hash

KEY = jax.random.key(0)


def _arc_with_far_pair():
    """Build a half-circle arc of 80 tracers plus two interlopers past its tip.

    The interlopers (indices 80 and 81) sit beyond the tip at (-5, 0).
    """
    ang = jnp.linspace(0.0, jnp.pi, 80)
    far = jnp.asarray([[-9.0, 4.0], [-8.5, 6.0]])
    pos = {
        "x": jnp.concat([5 * jnp.cos(ang), far[:, 0]]),
        "y": jnp.concat([5 * jnp.sin(ang), far[:, 1]]),
    }
    vel = {
        "x": jnp.concat([-jnp.sin(ang), jnp.zeros(2)]),
        "y": jnp.concat([jnp.cos(ang), jnp.ones(2)]),
    }
    return pos, vel


def _orderer(n_prototypes, /):
    """Return the default orderer of `TrackPipeline` with fewer prototypes."""
    mst, som = pcf.TrackPipeline().orderer.stages
    return mst | dataclasses.replace(som, n_prototypes=n_prototypes)


def _same_tree(a, b):
    """Every array leaf of ``a`` equals the one of ``b``."""
    la = jax.tree.leaves(eqx.filter(a, eqx.is_array))
    lb = jax.tree.leaves(eqx.filter(b, eqx.is_array))
    return len(la) == len(lb) and all(
        bool(jnp.array_equal(x, y, equal_nan=True)) for x, y in zip(la, lb, strict=True)
    )


# --- construction ---------------------------------------------------------------------


class TestConstruction:
    """Building a TrackPipeline and its fields."""

    def test_defaults(self):
        """The default orderer is MST | SOM with outlier rejection."""
        pipe = pcf.TrackPipeline()
        stages = pipe.orderer.stages
        assert isinstance(stages[0], pcf.orderers.MSTOrderer)
        assert isinstance(stages[1], pcf.orderers.SOMOrderer)
        assert stages[1].n_prototypes == 15
        assert isinstance(stages[1].outlier_mixture, pcf.som.SOMMixture)
        assert pipe.plan == pcf.Plan()
        assert pipe.trainer == pcf.nn.TrackTrainer()

    def test_replace(self):
        """Replace."""
        pipe = pcf.TrackPipeline()
        plan = pcf.Plan(joint=5)
        assert pipe.replace(plan=plan).plan == plan
        assert pipe.replace(plan=plan).trainer is pipe.trainer

    def test_equal_pipelines_hash_equal(self):
        """Pipelines are static configuration, so equal ones share compiled code."""
        assert hash(pcf.TrackPipeline()) == hash(pcf.TrackPipeline())

    def test_plan_order_field(self):
        """``Plan.order`` defaults to None and is checked."""
        assert pcf.Plan().order is None
        assert pcf.Plan(order=3).order == 3
        assert pcf.Plan(order=3).counts == (800, 100, 200)
        with pytest.raises(ValueError, match=r"Plan\.order"):
            pcf.Plan(order=-1)


# --- fit, run, step -------------------------------------------------------------------


class TestFit:
    """fit, run and step."""

    def test_shapes_and_counters(self, fitted_pipeline):
        """Shapes and counters."""
        _, _, pipe, state, info = fitted_pipeline
        assert isinstance(state, pcf.FitState)
        assert isinstance(info, pcf.FitInfo)
        assert info.train.loss.shape == (6,)
        assert info.order.step.shape == (pipe.orderer.num_steps(40),)
        assert state.train.done.tolist() == [2, 2, 2]
        assert int(state.order_done) == pipe.orderer.num_steps(40)

    def test_losses_finite(self, fitted_pipeline):
        """Losses finite."""
        assert bool(jnp.all(jnp.isfinite(fitted_pipeline[4].train.loss)))

    def test_key_determines_the_fit(self, fitted_pipeline):
        """Key determines the fit."""
        q, p, pipe, state, _ = fitted_pipeline
        again, _ = pipe.fit(KEY, q, p)
        assert _same_tree(again.train.model, state.train.model)

    def test_fit_equals_run_in_pieces(self, fitted_pipeline):
        """Steps run in pieces end where one fit does."""
        q, p, pipe, state, info = fitted_pipeline
        s = pipe.init(KEY, q, p)
        s, a = pipe.run(s, q, p, num_epochs={"order": 4})
        s, b = pipe.step(s, q, p)
        s, c = pipe.run(s, q, p, num_epochs={"order": 5, "encoder": 1})
        s, d = pipe.run(s, q, p)
        assert int(a.order.step.shape[0] + b.order.step.shape[0]) == 5
        losses = jnp.concat([c.train.loss, d.train.loss])
        np.testing.assert_allclose(losses, info.train.loss, rtol=1e-5, atol=1e-6)
        assert int(s.order_hash) == int(state.order_hash)

    def test_plan_order_sets_the_orderer_steps(self, fast_pipeline, arc):
        """``Plan.order`` sets the number of orderer steps."""
        pos, vel, _ = arc(n=30)
        pipe = fast_pipeline(order=3, encoder=1, decoder=1, joint=1)
        state, info = pipe.fit(KEY, pos, vel)
        assert int(state.order_done) == 3
        assert info.order.step.shape == (3,)

    def test_run_on_a_finished_fit_raises(self, fitted_pipeline):
        """Run on a finished fit raises."""
        q, p, pipe, state, _ = fitted_pipeline
        with pytest.raises(pcf.AlreadyDoneError):
            pipe.run(state, q, p)
        with pytest.raises(pcf.AlreadyDoneError):
            pipe.step(state, q, p)

    def test_run_past_the_plan(self, fitted_pipeline):
        """Run past the plan."""
        q, p, pipe, state, _ = fitted_pipeline
        more, info = pipe.run(state, q, p, num_epochs={"joint": 2})
        assert more.train.done.tolist() == [2, 2, 4]
        assert info.train.phase.tolist() == [2, 2]
        assert info.order.step.shape == (0,)

    def test_unknown_stage_raises(self, fitted_pipeline):
        """Unknown stage raises."""
        q, p, pipe, state, _ = fitted_pipeline
        with pytest.raises(ValueError, match="unknown stages"):
            pipe.run(state, q, p, num_epochs={"walk": 1})

    def test_negative_count_raises(self, fitted_pipeline):
        """A negative epoch count raises."""
        q, p, pipe, state, _ = fitted_pipeline
        with pytest.raises(ValueError, match="must be non-negative"):
            pipe.run(state, q, p, num_epochs={"joint": -1})

    def test_run_without_counts_refuses_a_traced_state(self, fitted_pipeline):
        """``num_epochs=None`` reads the counters, so it refuses a traced state."""
        q, p, pipe, state, _ = fitted_pipeline
        with pytest.raises(TypeError, match="under jit pass num_epochs"):
            eqx.filter_jit(lambda s: pipe.run(s, q, p))(state)

    def test_orderer_cannot_step_after_the_networks_start(self, fitted_pipeline):
        """Orderer cannot step after the networks start."""
        q, p, pipe, state, _ = fitted_pipeline
        with pytest.raises(ValueError, match="orderer cannot step"):
            pipe.run(state, q, p, num_epochs={"order": 1})

    def test_interlopers_past_a_tip_are_left_out_of_the_ordering(self, fast_pipeline):
        """The default orderer's outlier mixture leaves the interlopers unordered."""
        pos, vel = _arc_with_far_pair()
        pipe = fast_pipeline(orderer=_orderer(10), encoder=1, decoder=1, joint=1)
        state, _ = pipe.fit(KEY, pos, vel)
        ordering = pipe.project(state, pos, vel)
        ordered = set(ordering.indices[ordering.indices >= 0].tolist())
        assert ordered.isdisjoint({80, 81})
        assert len(ordered) == 80

    @staticmethod
    def _fit_absent(fast_pipeline, xy):
        """Fit the arc with tracer 81 of weight 0 at ``xy``."""
        pos, vel = _arc_with_far_pair()
        pos = {k: v.at[81].set(c) for (k, v), c in zip(pos.items(), xy, strict=True)}
        w = jnp.ones(82).at[jnp.array([20, 81])].set(0.0)
        pipe = fast_pipeline(
            orderer=_orderer(10),
            encoder=2,
            decoder=2,
            joint=2,
            membership=pcf.nn.MixtureMembershipConfig(),
            member_threshold=0.0,  # the encoder calls every tracer a member
        )
        state, _ = pipe.fit(KEY, pos, vel, weights=w)
        return pipe, state, pos, vel, w

    def test_weight_zero_is_not_ordered(self, fast_pipeline):
        """A tracer of weight 0 is unvisited in the pipeline's ordering."""
        pipe, state, pos, vel, w = self._fit_absent(fast_pipeline, (-8.5, 6.0))
        ordering = pipe.project(state, pos, vel, weights=w)
        assert not np.isin([20, 81], ordering.indices).any()

    def test_weight_zero_is_not_a_member(self, fast_pipeline):
        """The encoder scores every tracer, but weight 0 is never a member."""
        pipe, state, pos, vel, w = self._fit_absent(fast_pipeline, (-8.5, 6.0))
        result = pipe.result(state, pos, vel, weights=w)
        assert not np.isin([20, 81], result.indices).any()

    def test_present_tracers_stay_members(self, fast_pipeline):
        """Leaving out weight 0 drops nothing else."""
        pipe, state, pos, vel, w = self._fit_absent(fast_pipeline, (-8.5, 6.0))
        result = pipe.result(state, pos, vel, weights=w)
        assert int(jnp.sum(result.indices >= 0)) == 80

    def test_weight_zero_position_does_not_reach_the_fit(self, fast_pipeline):
        """Where a tracer of weight 0 sits changes no trained parameter."""
        near = self._fit_absent(fast_pipeline, (-8.5, 6.0))[1]
        far = self._fit_absent(fast_pipeline, (900.0, -700.0))[1]
        for a, b in zip(
            jax.tree.leaves(eqx.filter(near.train.model, eqx.is_inexact_array)),
            jax.tree.leaves(eqx.filter(far.train.model, eqx.is_inexact_array)),
            strict=True,
        ):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)

    def test_weights_reach_the_ordering(self, fast_pipeline):
        """Weights reach the ordering."""
        pos, vel = _arc_with_far_pair()
        w = jnp.ones(82).at[:40].set(2.0)
        pipe = fast_pipeline(orderer=_orderer(10), encoder=1, decoder=1, joint=1)
        state, _ = pipe.fit(KEY, pos, vel, weights=w)
        ordering = pipe.project(state, pos, vel, weights=w)
        np.testing.assert_array_equal(ordering.weights, w)
        ordered = set(ordering.indices[ordering.indices >= 0].tolist())
        assert ordered.isdisjoint({80, 81})


# --- the data and order hashes --------------------------------------------------------


class TestHashes:
    """The data and orderer hashes that guard a resumed fit."""

    def test_tree_hash_is_order_sensitive(self):
        """Tree hash is order sensitive."""
        x = jnp.arange(5.0)
        assert int(tree_hash(x)) != int(tree_hash(x[::-1]))

    def test_tree_hash_counts_structure(self):
        """Tree hash counts structure."""
        x = jnp.ones(3)
        assert int(tree_hash((x, None))) != int(tree_hash((x, x)))

    def test_tree_hash_makes_nans_equal(self):
        """``tree_hash`` treats every NaN as the same value."""
        a = jnp.array([1.0, jnp.nan])
        payload = jax.lax.bitcast_convert_type(jnp.uint32(0x7FC00001), jnp.float32)
        b = jnp.array([1.0, 0.0]).at[1].set(payload)
        assert bool(jnp.isnan(b[1]))
        assert int(tree_hash(a)) == int(tree_hash(b))

    def test_tree_hash_is_stable_across_runs(self):
        """A checkpoint's hash must not depend on the process (no ``hash()``)."""
        assert int(tree_hash({"x": jnp.arange(3.0)})) == 2938215509

    def test_tree_hash_traces(self):
        """Tree hash traces."""
        x = jnp.arange(4.0)
        assert int(jax.jit(tree_hash)(x)) == int(tree_hash(x))

    @pytest.mark.parametrize(
        "change",
        ["reversed", "weights", "position_errors", "velocity_errors", "value"],
    )
    def test_run_on_other_data_raises(self, fitted_pipeline, change):
        """Run on other data raises."""
        q, p, pipe, state, _ = fitted_pipeline
        kw: dict[str, Any] = {}
        if change == "reversed":
            q = {k: v[::-1] for k, v in q.items()}
        elif change == "value":
            q = {**q, "x": q["x"].at[0].add(1e-3)}
        elif change == "weights":
            kw["weights"] = jnp.ones(40)
        else:
            kw[change] = {k: jnp.full(40, 0.1) for k in q}
        with pytest.raises(ValueError, match="data differ"):
            pipe.run(state, q, p, num_epochs={"joint": 1}, **kw)

    def test_allow_new_data(self, fitted_pipeline):
        """Allow new data."""
        q, p, pipe, state, _ = fitted_pipeline
        q2 = {k: v[::-1] for k, v in q.items()}
        p2 = {k: v[::-1] for k, v in p.items()}
        more, _ = pipe.run(state, q2, p2, num_epochs={"joint": 1}, allow_new_data=True)
        assert more.train.done.tolist() == [2, 2, 3]

    def test_run_on_other_data_raises_under_jit(self, fitted_pipeline):
        """Run on other data raises under jit."""
        q, p, pipe, state, _ = fitted_pipeline
        run = eqx.filter_jit(
            lambda s, q, p: pipe.run(s, q, p, num_epochs={"joint": 1})[0].train.done
        )
        assert run(state, q, p).tolist() == [2, 2, 3]
        q2 = {k: v[::-1] for k, v in q.items()}
        with pytest.raises(eqx.EquinoxRuntimeError, match="data differ"):
            run(state, q2, p)

    def test_order_hash_guards_the_networks(self, fitted_pipeline):
        """A network phase refuses an orderer state it was not trained on."""
        q, p, pipe, state, _ = fitted_pipeline
        other = eqx.tree_at(lambda s: s.order_hash, state, state.order_hash + 1)
        with pytest.raises(ValueError, match="orderer's state differs"):
            pipe.run(other, q, p, num_epochs={"joint": 1})


# --- restart --------------------------------------------------------------------------


class TestRestart:
    """Restarting a fit at a stage."""

    def test_at_joint_with_a_longer_plan(self, fitted_pipeline):
        """At joint with a longer plan."""
        q, p, pipe, state, _ = fitted_pipeline
        longer = pipe.replace(plan=pipe.plan.replace(joint=4))
        r = longer.restart(state, jax.random.key(1), at="joint")
        assert r.train.done.tolist() == [2, 2, 0]
        assert r.train.planned.tolist() == [2, 2, 4]
        r, info = longer.run(r, q, p)
        assert r.train.done.tolist() == [2, 2, 4]
        assert info.train.phase.tolist() == [2, 2, 2, 2]

    def test_at_decoder_keeps_the_encoder(self, fitted_pipeline):
        """At decoder keeps the encoder."""
        q, p, pipe, state, _ = fitted_pipeline
        r = pipe.restart(state, jax.random.key(1), at="decoder")
        assert r.train.done.tolist() == [2, 0, 0]
        assert _same_tree(r.train.model.encoder, state.train.phase_ends[0].encoder)
        r, _ = pipe.run(r, q, p)
        assert r.train.done.tolist() == [2, 2, 2]

    def test_is_reproducible(self, fitted_pipeline):
        """Is reproducible."""
        q, p, pipe, state, _ = fitted_pipeline
        a, _ = pipe.run(pipe.restart(state, jax.random.key(1), at="decoder"), q, p)
        b, _ = pipe.run(pipe.restart(state, jax.random.key(1), at="decoder"), q, p)
        assert _same_tree(a.train.model, b.train.model)

    def test_at_encoder_draws_a_new_encoder(self, fitted_pipeline):
        """At encoder draws a new encoder."""
        _, _, pipe, state, _ = fitted_pipeline
        r = pipe.restart(state, jax.random.key(1), at="encoder")
        assert r.train.done.tolist() == [0, 0, 0]
        assert not _same_tree(r.train.model.encoder, state.train.model.encoder)

    def test_at_order_orders_again(self, fitted_pipeline):
        """At order orders again from the start."""
        q, p, pipe, state, _ = fitted_pipeline
        r = pipe.restart(state, jax.random.key(1), at="order", q=q, p=p)
        assert int(r.order_done) == 0
        assert r.train.done.tolist() == [0, 0, 0]
        r, _ = pipe.run(r, q, p)
        assert int(r.order_done) == pipe.orderer.num_steps(40)
        assert r.train.done.tolist() == [2, 2, 2]

    def test_at_order_needs_the_data(self, fitted_pipeline):
        """At order needs the data."""
        _, _, pipe, state, _ = fitted_pipeline
        with pytest.raises(ValueError, match="needs q and p"):
            pipe.restart(state, jax.random.key(1), at="order")

    def test_at_order_checks_the_data(self, fitted_pipeline):
        """At order checks the data."""
        q, p, pipe, state, _ = fitted_pipeline
        q2 = {k: v[::-1] for k, v in q.items()}
        with pytest.raises(ValueError, match="data differ"):
            pipe.restart(state, jax.random.key(1), at="order", q=q2, p=p)

    def test_unknown_stage(self, fitted_pipeline):
        """Unknown stage."""
        _, _, pipe, state, _ = fitted_pipeline
        with pytest.raises(ValueError, match="at must be"):
            pipe.restart(state, jax.random.key(1), at="walk")

    def test_unfinished_earlier_phase_raises(self, fitted_pipeline):
        """Unfinished earlier phase raises."""
        q, p, pipe, _, _ = fitted_pipeline
        s = pipe.init(KEY, q, p)
        s, _ = pipe.run(s, q, p, num_epochs={"order": 10, "encoder": 2, "decoder": 1})
        with pytest.raises(ValueError, match="has not finished"):
            pipe.restart(s, jax.random.key(1), at="joint")

    def test_at_joint_after_no_decoder_epochs_keeps_the_encoder(
        self, fast_pipeline, arc
    ):
        """At joint after no decoder epochs keeps the encoder."""
        pos, vel, _ = arc(n=30)
        pipe = fast_pipeline(encoder=2, decoder=0, joint=1)
        state, _ = pipe.fit(KEY, pos, vel)
        r = pipe.restart(state, jax.random.key(1), at="joint")
        assert _same_tree(r.train.model.encoder, state.train.phase_ends[0].encoder)

    def test_at_order_with_a_plan_runs_its_orderer_steps(self, fitted_pipeline):
        """At order with a plan runs its orderer steps."""
        q, p, pipe, state, _ = fitted_pipeline
        r = pipe.restart(
            state,
            jax.random.key(1),
            at="order",
            plan=pipe.plan.replace(order=3),
            q=q,
            p=p,
        )
        r, info = pipe.run(r, q, p)
        assert info.order.step.shape == (3,)

    def test_orderer_cannot_step_after_the_networks_start_under_jit(
        self, fitted_pipeline
    ):
        """Orderer cannot step after the networks start under jit."""
        q, p, pipe, state, _ = fitted_pipeline
        run = eqx.filter_jit(
            lambda s: pipe.run(s, q, p, num_epochs={"order": 1})[0].order
        )
        with pytest.raises(eqx.EquinoxRuntimeError, match="orderer cannot step"):
            run(state)

    def test_a_new_plan_keeps_the_done_counts(self, fitted_pipeline):
        """A plan's order and earlier-phase counts do not reopen finished stages."""
        q, p, pipe, state, _ = fitted_pipeline
        plan = pcf.Plan(order=20, encoder=5, decoder=5, joint=3)
        r = pipe.restart(state, jax.random.key(1), at="joint", plan=plan)
        assert r.train.planned.tolist() == [2, 2, 3]
        r, _ = pipe.run(r, q, p)
        assert r.train.done.tolist() == [2, 2, 3]
        assert int(r.order_done) == int(state.order_done)

    def test_traces(self, fitted_pipeline):
        """Traces."""
        _, _, pipe, state, _ = fitted_pipeline
        r = eqx.filter_jit(lambda s, k: pipe.restart(s, k, at="joint"))(
            state, jax.random.key(1)
        )
        assert r.train.done.tolist() == [2, 2, 0]


# --- params, project, encode, result, transfer ----------------------------------------


class TestParams:
    """FitParams: saving, applying and starting from a fit."""

    def test_parts(self, fitted_pipeline):
        """Parts."""
        _, _, pipe, state, _ = fitted_pipeline
        full = pipe.params(state)
        nn_only = pipe.params(state, parts=("nn",))
        assert isinstance(full, pcf.FitParams)
        assert full.order is not None
        assert nn_only.order is None
        assert isinstance(nn_only.nn, pcf.nn.TrainParams)
        with pytest.raises(ValueError, match="parts"):
            pipe.params(state, parts=("order",))

    def test_result_from_params_equals_result_from_state(self, fitted_pipeline):
        """Result from params equals result from state."""
        q, p, pipe, state, _ = fitted_pipeline
        a = pipe.result(state, q, p)
        b = pipe.result(pipe.params(state, parts=("nn",)), q, p)
        assert isinstance(a, pcf.TrackResult)
        np.testing.assert_array_equal(a.gamma, b.gamma)
        np.testing.assert_array_equal(a.indices, b.indices)

    def test_project_and_encode_other_data(self, fitted_pipeline):
        """Project and encode other data."""
        q, p, pipe, state, _ = fitted_pipeline
        params = pipe.params(state)
        q2 = {k: v[:25] for k, v in q.items()}
        p2 = {k: v[:25] for k, v in p.items()}
        assert pipe.project(params, q2, p2).indices.shape == (25,)
        proj = pipe.encode(params, q2, p2)
        assert proj.gamma.shape == (25,)
        assert proj.prob.shape == (25,)
        assert pipe.result(params, q2, p2).gamma.shape == (25,)

    def test_project_with_the_state_needs_its_data(self, fitted_pipeline):
        """Project with the state needs its data."""
        q, p, pipe, state, _ = fitted_pipeline
        with pytest.raises(ValueError, match="fitted on"):
            pipe.project(state, {k: v[:25] for k, v in q.items()}, p)

    def test_project_without_an_orderer_raises(self, fitted_pipeline):
        """Project without an orderer raises."""
        q, p, pipe, state, _ = fitted_pipeline
        with pytest.raises(ValueError, match="hold no orderer"):
            pipe.project(pipe.params(state, parts=("nn",)), q, p)

    def test_result_track_ends(self, fitted_pipeline):
        """Result track ends."""
        q, p, pipe, state, _ = fitted_pipeline
        fit = pipe.result(state, q, p, track_ends="mask")
        assert fit.track_range is not None

    def test_from_params_copies_the_networks(self, fitted_pipeline):
        """From params copies the networks."""
        q, p, pipe, state, _ = fitted_pipeline
        params = pipe.params(state)
        s2 = pipe.init(jax.random.key(5), q, p, from_params=params)
        assert s2.train.done.tolist() == [0, 0, 0]
        assert _same_tree(s2.train.model, state.train.model)

    def test_from_params_refit_normalizer(self, fitted_pipeline):
        """From params refit normalizer."""
        q, p, pipe, state, _ = fitted_pipeline
        q2 = {k: 2.0 * v for k, v in q.items()}
        s2 = pipe.init(
            jax.random.key(5), q2, p, from_params=pipe.params(state), normalizer="refit"
        )
        assert _same_tree(s2.train.model.encoder, state.train.model.encoder)
        assert not _same_tree(s2.train.model.normalizer, state.train.model.normalizer)

    def test_checkpoint_round_trip(self, fitted_pipeline, tmp_path):
        """Checkpoint round trip."""
        q, p, pipe, state, _ = fitted_pipeline
        path = tmp_path / "state.eqx"
        eqx.tree_serialise_leaves(path, state)
        like = eqx.filter_eval_shape(pipe.init, KEY, q, p)
        back = eqx.tree_deserialise_leaves(path, like)
        more, _ = pipe.run(back, q, p, num_epochs={"joint": 1})
        assert more.train.done.tolist() == [2, 2, 3]


# --- jit, vmap, units -----------------------------------------------------------------


class TestTransforms:
    """jit, vmap and Quantity inputs."""

    def test_fit_traces_and_matches_eager(self, fitted_pipeline):
        """Fit traces and matches eager."""
        q, p, pipe, state, _ = fitted_pipeline
        jitted, _ = eqx.filter_jit(pipe.fit)(KEY, q, p)
        a = pipe.result(state, q, p)
        b = pipe.result(jitted, q, p)
        np.testing.assert_allclose(a.gamma, b.gamma, atol=1e-4)

    def test_fit_vmaps_over_keys(self, fitted_pipeline):
        """Fit vmaps over keys."""
        q, p, pipe, _, _ = fitted_pipeline
        states, info = eqx.filter_vmap(lambda k: pipe.fit(k, q, p))(
            jax.random.split(KEY, 2)
        )
        assert states.train.done.shape == (2, 3)
        assert info.train.loss.shape == (2, 6)

    def test_quantities(self, fast_pipeline, arc):
        """Quantities."""
        u = pytest.importorskip("unxt")
        pos, vel, _ = arc(n=30)
        q = {k: u.Q(v, "kpc") for k, v in pos.items()}
        p = {k: u.Q(v, "km/s") for k, v in vel.items()}
        meta = pcf.StateMetadata(usys=u.unitsystems.galactic)
        pipe = fast_pipeline(encoder=1, decoder=1, joint=1)
        state, _ = pipe.fit(KEY, q, p, metadata=meta)
        assert state.usys == u.unitsystems.galactic
        fit = pipe.result(state, q, p)
        assert isinstance(fit(jnp.array([0.0]))["x"], u.Q)
        more, _ = pipe.run(state, q, p, num_epochs={"joint": 1})
        assert more.train.done.tolist() == [1, 1, 2]
        params = pipe.params(state)
        assert params.usys == u.unitsystems.galactic
        s2 = pipe.init(KEY, q, p, from_params=params)  # metadata from the params
        assert s2.usys == u.unitsystems.galactic


def test_default_order_needs_15_tracers():
    q = {"x": jnp.arange(10.0)}
    p = {"x": jnp.ones(10)}
    with pytest.raises(ValueError, match="at least 15"):
        pcf.order(q, p)


# --- exclusion ------------------------------------------------------------------------


class TestExclude:
    """``exclude`` keeps tracers out of the track fit, through every entry point."""

    @staticmethod
    def _data():
        ang = jnp.linspace(0.0, jnp.pi, 40)
        q = {"x": 5.0 * jnp.cos(ang), "y": 5.0 * jnp.sin(ang)}
        p = {"x": -jnp.sin(ang), "y": jnp.cos(ang)}
        return q, p, jnp.arange(40) < 8

    @staticmethod
    def _pipe():
        return pcf.TrackPipeline(plan=pcf.Plan(encoder=2, decoder=2, joint=2))

    def test_fit_takes_exclude_and_it_changes_the_fit(self):
        """Fit passes exclude to training, and the decoder differs."""
        q, p, mask = self._data()
        pipe = self._pipe()
        plain, _ = pipe.fit(KEY, q, p)
        cut, info = pipe.fit(KEY, q, p, exclude=mask)
        assert bool(jnp.all(jnp.isfinite(info.train.loss)))
        assert not _same_tree(plain.train.model.decoder, cut.train.model.decoder)

    def test_run_and_step_take_exclude(self):
        """Run and step accept exclude."""
        q, p, mask = self._data()
        pipe = self._pipe()
        state = pipe.init(KEY, q, p)
        state, _ = pipe.step(state, q, p, exclude=mask)
        state, info = pipe.run(state, q, p, exclude=mask)
        assert bool(jnp.all(jnp.isfinite(info.train.loss)))

    def test_bootstrap_resamples_exclude_with_the_tracers(self):
        """Bootstrap resamples exclude with the tracers."""
        q, p, mask = self._data()
        ens = pcf.bootstrap(self._pipe(), KEY, q, p, n_samples=2, exclude=mask)
        assert len(ens.members) == 2

    def test_exclude_with_a_zero_weight(self):
        """Exclude keeps a tracer in the ordering, weight 0 removes it everywhere.

        Tracers 0 to 7 are excluded; 3 (also excluded) and 20 have weight 0.
        """
        q, p, mask = self._data()
        w = jnp.ones(40).at[jnp.array([3, 20])].set(0.0)
        # The threshold makes the encoder call every tracer a member.
        trainer = pcf.nn.TrackTrainer(member_threshold=0.0)
        pipe = self._pipe().replace(trainer=trainer)
        state, _ = pipe.fit(KEY, q, p, weights=w, exclude=mask)
        only_w, _ = pipe.fit(KEY, q, p, weights=w)
        present = sorted(set(range(40)) - {3, 20})
        for result in (
            pipe.project(state, q, p, weights=w),
            pipe.result(state, q, p, weights=w),
        ):
            idx = np.asarray(result.indices)
            assert sorted(idx[idx >= 0].tolist()) == present
        assert not _same_tree(only_w.train.model.decoder, state.train.model.decoder)


# --- non-finite rows of weight 0 ----------------------------------------------------


class TestAbsentRowsThroughThePipeline:
    """A row of weight 0 may be NaN, and bootstrap treats it as deleted."""

    PIPE = pcf.TrackPipeline(plan=pcf.Plan(encoder=2, decoder=2, joint=2))
    GONE = np.arange(40) % 4 == 1

    def _data(self, *, nan: bool):
        ang = jnp.linspace(0.0, jnp.pi, 40)
        q = {"x": 5.0 * jnp.cos(ang), "y": 5.0 * jnp.sin(ang)}
        p = {"x": -jnp.sin(ang), "y": jnp.cos(ang)}
        if nan:
            q, p = jax.tree.map(lambda v: jnp.where(self.GONE, jnp.nan, v), (q, p))
        return q, p, jnp.where(self.GONE, 0.0, 1.0)

    def test_nan_rows_fit_like_finite_ones(self):
        """The trained networks do not depend on what an absent row holds."""
        states = []
        for nan in (False, True):
            q, p, w = self._data(nan=nan)
            states.append(self.PIPE.fit(KEY, q, p, weights=w)[0])
        assert _same_tree(states[0].train.model, states[1].train.model)

    def test_run_accepts_nan_rows(self):
        """`run` recognises the data it was started on, NaN rows included."""
        q, p, w = self._data(nan=True)
        state = self.PIPE.init(KEY, q, p, weights=w)
        _, info = self.PIPE.run(state, q, p, weights=w)
        assert bool(jnp.all(jnp.isfinite(info.train.loss)))

    @pytest.mark.parametrize("membership", [None, pcf.nn.MixtureMembershipConfig()])
    def test_result(self, membership):
        """The result covers the present tracers, with a finite track range."""
        q, p, w = self._data(nan=True)
        trainer = pcf.nn.TrackTrainer(member_threshold=0.0, membership=membership)
        pipe = self.PIPE.replace(trainer=trainer)
        state, _ = pipe.fit(KEY, q, p, weights=w)
        res: Any = pipe.result(state, q, p, weights=w)
        idx = np.asarray(res.indices)
        assert sorted(idx[idx >= 0].tolist()) == np.flatnonzero(~self.GONE).tolist()
        assert bool(jnp.all(jnp.isfinite(jnp.stack(res.track_range))))
        np.testing.assert_array_equal(jnp.isnan(res.gamma), self.GONE)
        np.testing.assert_array_equal(res.positions["x"], q["x"])

    def test_result_gradient_is_finite(self):
        """A gradient through the present tracers' gamma is finite."""
        q, p, w = self._data(nan=True)
        state = self.PIPE.init(KEY, q, p, weights=w)
        params = self.PIPE.params(state)
        dyn, static = eqx.partition(params, eqx.is_inexact_array)

        def f(dyn):
            res: Any = self.PIPE.result(eqx.combine(dyn, static), q, p, weights=w)
            return jnp.sum(jnp.where(w > 0, res.gamma, 0.0)) + res.track_range[1]

        grads = jax.tree.leaves(jax.grad(f)(dyn))
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads)

    def test_bootstrap_draws_only_present(self):
        """A resample draws as many present tracers as there are, with their weights."""
        q, p, w = self._data(nan=True)
        w = jnp.where(w > 0, 6.0 + q["x"], 0.0)  # a weight says whose it is
        seen = []

        class Spy(pcf.TrackPipeline):
            def fit(self, key, q, p, /, **kw):
                jax.debug.callback(lambda *a: seen.append(a), q["x"], kw["weights"])
                return super().fit(key, q, p, **kw)

        ens = pcf.bootstrap(Spy(plan=self.PIPE.plan), KEY, q, p, n_samples=3, weights=w)
        jax.effects_barrier()
        assert len(ens.members) == 3
        draws = [(x, wt) for x, wt in seen if not np.any(np.isnan(x))]
        assert len(draws) == 3
        for x, wt in draws:
            on = wt > 0
            assert on.sum() == (w > 0).sum()
            np.testing.assert_allclose(wt[on], 6.0 + x[on], rtol=1e-6)

    def test_bootstrap_with_start_idx(self):
        """A `start_idx` on a present row is present in every resample."""
        q, p, w = self._data(nan=True)
        last = int(np.flatnonzero(w > 0)[-1])
        assert last >= int((w > 0).sum())
        pipe = self.PIPE.replace(
            orderer=pcf.orderers.LocalFlowOrderer(start_idx=last, direction="both")
        )
        ens = pcf.bootstrap(pipe, KEY, q, p, n_samples=2, weights=w)
        assert len(ens.members) == 2

    def test_bootstrap_positive_weights_unchanged(self):
        """Weights of 1 give the ensemble of no weights' resamples."""
        q, p, _ = self._data(nan=False)
        a = pcf.bootstrap(self.PIPE, KEY, q, p, n_samples=2, weights=jnp.ones(40))
        b = pcf.bootstrap(self.PIPE, KEY, q, p, n_samples=2)
        np.testing.assert_allclose(
            a.members[0].gamma, b.members[0].gamma, rtol=1e-3, atol=1e-3
        )
