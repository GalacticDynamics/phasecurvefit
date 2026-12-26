"""Tests for unxt (physical-units) support in the orderers.

Mirrors the local-flow walk's Quantity-in / Quantity-out UX. MST orders on
bare magnitudes, so unit handling is a simple strip-in / reattach-out.
"""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree as jt
import numpy as np
import pytest

import phasecurvefit as pcf
from phasecurvefit._src.algorithm import StateMetadata

pytest.importorskip("scipy")
u = pytest.importorskip("unxt")


def _arc_quantity(n=120):
    t = np.linspace(0.0, 1.0, n)
    x = 10.0 * t
    y = np.sin(3.0 * t)
    q = {"x": u.Q(jnp.asarray(x), "kpc"), "y": u.Q(jnp.asarray(y), "kpc")}
    p = {
        "x": u.Q(jnp.ones(n), "km/s"),
        "y": u.Q(jnp.asarray(3.0 * np.cos(3.0 * t)), "km/s"),
    }
    return q, p


class TestMSTUnxt:
    """Tests for MST unxt."""

    def test_quantity_matches_stripped_run(self):
        """Quantity matches stripped run."""
        q, p = _arc_quantity()
        usys = u.unitsystems.galactic
        o = pcf.orderers.MSTOrderer(k=8, jump_cap=2.0)
        res_q = pcf.order(q, p, o, metadata=StateMetadata(usys=usys))

        q_plain = {k: u.ustrip(usys, v) for k, v in q.items()}
        p_plain = {k: u.ustrip(usys, v) for k, v in p.items()}
        res_plain = pcf.order(q_plain, p_plain, o)

        assert jnp.array_equal(res_q.indices, res_plain.indices)

    def test_quantity_out(self):
        """Quantity out."""
        q, p = _arc_quantity()
        usys = u.unitsystems.galactic
        res = pcf.order(
            q,
            p,
            pcf.orderers.MSTOrderer(k=8, jump_cap=2.0),
            metadata=StateMetadata(usys=usys),
        )
        assert isinstance(res.positions["x"], u.AbstractQuantity)
        assert isinstance(res.velocities["x"], u.AbstractQuantity)
        assert res.backbone is not None
        assert isinstance(res.backbone["x"], u.AbstractQuantity)
        assert res.positions["x"].unit == u.unit("kpc")

    def test_missing_usys_errors(self):
        """Missing usys errors."""
        q, p = _arc_quantity()
        with pytest.raises((TypeError, RuntimeError), match="usys"):
            pcf.order(q, p, pcf.orderers.MSTOrderer(k=8, jump_cap=2.0))


class TestDefaultPipelineUnxt:
    """``order()``'s default (MST | SOM) takes Quantities like any orderer."""

    def test_quantity_matches_stripped_run_through_the_som_stage(self):
        """120 tracers, so the SOM stage runs; Quantity matches the plain run."""
        q, p = _arc_quantity()
        usys = u.unitsystems.galactic
        res_q = pcf.order(q, p, metadata=StateMetadata(usys=usys))

        q_plain = {k: u.ustrip(usys, v) for k, v in q.items()}
        p_plain = {k: u.ustrip(usys, v) for k, v in p.items()}
        res_plain = pcf.order(q_plain, p_plain)

        assert res_q.backbone_size is None  # the SOM stage ran
        assert isinstance(res_q.positions["x"], u.AbstractQuantity)
        assert jnp.array_equal(res_q.indices, res_plain.indices)

    def test_quantity_falls_back_to_the_mst_alone_below_n_prototypes(self):
        """5 < 15 tracers: the MST alone, still unit-aware."""
        q, p = _arc_quantity(n=5)
        res = pcf.order(q, p, metadata=StateMetadata(usys=u.unitsystems.galactic))
        assert res.backbone_size is not None  # the MST stage alone ran
        assert isinstance(res.positions["x"], u.AbstractQuantity)


class TestLocalFlowUnxt:
    """Tests for local flow unxt."""

    @staticmethod
    def _nan_line(policy):
        q = {"x": u.Q(jnp.array([0.0, 1.0, 2.0, 3.0, 4.0]), "kpc")}
        p = {"x": u.Q(jnp.array([1.0, 1.0, jnp.nan, 1.0, 1.0]), "km/s")}
        orderer = pcf.orderers.LocalFlowOrderer(
            metric_scale=u.Q(1.0, "kpc"), start_idx=0, nan_policy=policy
        )
        return orderer, q, p, StateMetadata(usys=u.unitsystems.galactic)

    def test_quantity_nan_raises_by_default(self):
        """The Quantity dispatch reaches the same check as the plain one."""
        orderer, q, p, meta = self._nan_line("raise")
        with pytest.raises(ValueError, match="nan_policy='omit'"):
            pcf.order(q, p, orderer, metadata=meta)

    def test_quantity_forwards_omit(self):
        """``nan_policy="omit"`` survives the Quantity dispatch."""
        orderer, q, p, meta = self._nan_line("omit")
        res = pcf.order(q, p, orderer, metadata=meta)
        assert jnp.array_equal(res.indices, jnp.arange(5))

    def test_localflow_quantity_delegates_to_walk(self):
        """Localflow quantity delegates to walk."""
        q = {"x": u.Q(jnp.array([0.0, 1.0, 2.0, 3.0, 4.0]), "kpc")}
        p = {"x": u.Q(jnp.array([1.0, 1.0, 1.0, 1.0, 1.0]), "km/s")}
        usys = u.unitsystems.galactic
        orderer = pcf.orderers.LocalFlowOrderer(
            metric_scale=u.Q(1.0, "kpc"), start_idx=0
        )
        res = pcf.order(q, p, orderer, metadata=StateMetadata(usys=usys))
        direct = pcf.order(
            q,
            p,
            pcf.orderers.LocalFlowOrderer(metric_scale=u.Q(1.0, "kpc")),
            metadata=pcf.StateMetadata(usys=usys),
        )
        assert jnp.array_equal(res.indices, direct.indices)
        assert isinstance(res.positions["x"], u.AbstractQuantity)


def test_quantity_localflow_takes_its_start_from_init():
    """The Quantity path must resolve ``start_idx`` like the plain one.

    Units are stripped in the base class and the walk runs on bare numbers, so
    an unresolved ``None`` would arrive as a start index rather than being
    taken from the prior.
    """
    q, p = _arc_quantity()
    usys = u.unitsystems.galactic
    md = StateMetadata(usys=usys)
    prior = pcf.order(
        q,
        p,
        pcf.orderers.MSTOrderer(k=8, jump_cap=5.0, on_disconnected="largest"),
        metadata=md,
    )
    chained = pcf.order(
        q,
        p,
        pcf.orderers.MSTOrderer(k=8, jump_cap=5.0, on_disconnected="largest")
        | pcf.orderers.LocalFlowOrderer(),
        metadata=md,
    )
    assert int(np.asarray(chained.ordering)[0]) == int(np.asarray(prior.ordering)[0])


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        (pcf.metrics.AlignedMomentumDistanceMetric(), True),
        (pcf.metrics.FullPhaseSpaceDistanceMetric(), True),
        (pcf.metrics.SpatialDistanceMetric(), False),
    ],
    ids=["aligned-momentum", "full-phase-space", "spatial"],
)
def test_quantity_localflow_reports_velocity_awareness(metric, expected):
    """The Quantity path must set ``velocity_aware`` like the plain one.

    Units are stripped before the walk runs, so the flag must survive that round
    trip or a later stage silently drops back to position-only on unit-ful
    input. The value follows the metric, not ``metric_scale``.
    """
    q, p = _arc_quantity()
    usys = u.unitsystems.galactic
    orderer = pcf.orderers.LocalFlowOrderer(config=pcf.WalkConfig(metric=metric))
    result = pcf.order(q, p, orderer, metadata=StateMetadata(usys=usys))
    assert result.velocity_aware is expected


def test_localflow_quantity_agrees_with_plain_field_by_field():
    """Every field of the result must agree between the plain and Quantity paths.

    #71: ``velocity_aware`` (#56), ``chord`` (#67) and the ``init``-derived
    start index (#70) each silently diverged here in turn, when the Quantity
    dispatch was a separate code path from the plain one. Comparing the whole
    result with ``eqx.tree_equal`` -- which checks static fields
    (``gamma_range``, ``velocity_aware``) as well as array leaves -- rather than
    naming a fixed set of fields, means a *future* field that goes missing from
    the Quantity path fails this test instead of shipping silently, which is the
    actual acceptance criterion in #71.
    """
    q, p = _arc_quantity()
    usys = u.unitsystems.galactic
    md = StateMetadata(usys=usys)
    q_plain = {k: u.ustrip(usys, v) for k, v in q.items()}
    p_plain = {k: u.ustrip(usys, v) for k, v in p.items()}

    prior = pcf.orderers.MSTOrderer(k=8, jump_cap=5.0, on_disconnected="largest")
    init_plain = pcf.order(q_plain, p_plain, prior)
    init_q = pcf.order(q, p, prior, metadata=md)
    # If MST's own Quantity dispatch ever diverged from its plain one, this
    # test's real target (LocalFlowOrderer's dispatches) would fail on a
    # difference it did not cause -- assert the shared premise explicitly so
    # a failure below can be trusted to be about #71's invariant.
    assert jnp.array_equal(init_plain.indices, init_q.indices)

    orderer = pcf.orderers.LocalFlowOrderer(
        config=pcf.WalkConfig(metric=pcf.metrics.FullPhaseSpaceDistanceMetric())
    )
    result_plain = pcf.order(q_plain, p_plain, orderer, prior=init_plain)
    result_q = pcf.order(q, p, orderer, metadata=md, prior=init_q)
    assert isinstance(result_q, pcf.orderers.OrderingResult)

    # Strip result_q's Quantity-valued fields back to plain arrays so both
    # results share one pytree structure -- only then can eqx.tree_equal walk
    # them leaf-by-leaf together.
    result_q_stripped = dataclasses.replace(
        result_q,
        positions={k: u.ustrip(usys, v) for k, v in result_q.positions.items()},
        velocities={k: u.ustrip(usys, v) for k, v in result_q.velocities.items()},
        chord=u.ustrip(usys, result_q.chord),
    )

    # tree_equal has no equal_nan option, and chord's own contract is nan for
    # unvisited observations, so a matching nan on both sides must not read
    # as a disagreement -- but nan_to_num alone would also let a genuine nan
    # on one side and a coincidentally-equal finite value (e.g. 0.0) on the
    # other silently pass. Checking the nan masks agree first, separately,
    # is what tells those two cases apart: only once every nan is known to be
    # in the same place on both sides is it safe to neutralise them and
    # compare the rest numerically.
    def _isnan(tree):
        is_float = eqx.is_inexact_array
        return jt.map(lambda x: jnp.isnan(x) if is_float(x) else False, tree)

    def _denan(tree):
        is_float = eqx.is_inexact_array
        return jt.map(lambda x: jnp.nan_to_num(x) if is_float(x) else x, tree)

    # Not under jit here, so these are concrete bools -- ``bool(...)`` is fine
    # (the ``is True`` idiom in eqx.tree_equal's own docs guards against a
    # tracer under jit, which does not apply outside one).
    assert bool(eqx.tree_equal(_isnan(result_plain), _isnan(result_q_stripped)))
    agree = eqx.tree_equal(
        _denan(result_plain), _denan(result_q_stripped), rtol=1e-5, atol=1e-8
    )
    assert bool(agree)


def test_chord_value_matches_the_stripped_pipeline():
    """The unit-ful chord must be the right *number*, not just the right label.

    Every other assertion here is on ``.unit``. A dispatch that relabelled
    instead of converting would return a chord 1000x too small while still
    tagged ``pc``, and pass all of them.
    """
    q, p = _arc_quantity()
    q = {k: u.uconvert("pc", v) for k, v in q.items()}
    # galactic's length is kpc, deliberately not the data's pc, so a dispatch
    # that ignored the unit system could not pass by coincidence.
    usys = u.unitsystems.galactic
    orderer = pcf.orderers.MSTOrderer(k=8, jump_cap=2.0)

    got = pcf.order(q, p, orderer, metadata=StateMetadata(usys=usys)).chord

    stripped = pcf.order(
        {k: u.ustrip(usys, v) for k, v in q.items()},
        {k: u.ustrip(usys, v) for k, v in p.items()},
        orderer,
    ).chord

    assert got.unit == u.unit("pc")
    np.testing.assert_allclose(
        np.asarray(u.ustrip("kpc", got)), np.asarray(stripped), rtol=1e-5, atol=1e-8
    )


@pytest.mark.parametrize(
    ("x_unit", "y_unit", "expected"),
    [("pc", "pc", "pc"), ("pc", "kpc", "kpc")],
    ids=["shared", "mixed"],
)
def test_chord_unit_falls_back_when_components_disagree(x_unit, y_unit, expected):
    """``chord`` must not take its unit from whichever component sorts first.

    It is one length for all components, so there is no component to take a
    unit from. With a shared position unit that unit is used -- ``pc`` here,
    which is not the unit system's, so the assertion cannot pass by
    coincidence. With mixed units there is no defensible choice among them, so
    it comes back in the unit system's length (``kpc`` for galactic).
    """
    q, p = _arc_quantity()
    q["x"] = u.uconvert(x_unit, q["x"])
    q["y"] = u.uconvert(y_unit, q["y"])
    result = pcf.order(
        q,
        p,
        pcf.orderers.MSTOrderer(k=8, jump_cap=2.0),
        metadata=StateMetadata(usys=u.unitsystems.galactic),
    )
    assert result.chord.unit == u.unit(expected)


@pytest.mark.parametrize(
    ("x_unit", "y_unit", "expected"),
    [("pc", "pc", "pc"), ("pc", "kpc", "kpc")],
    ids=["shared", "mixed"],
)
def test_chord_unit_falls_back_for_localflow_too(x_unit, y_unit, expected):
    """The same ``_chord_unit`` fallback must hold on the LocalFlowOrderer path.

    The walk builds its chord in its own code, not the code MSTOrderer and
    SOMOrderer share, so the fallback has to be exercised here separately: the
    MST-only coverage above would not catch a regression specific to this path.
    """
    q, p = _arc_quantity()
    q["x"] = u.uconvert(x_unit, q["x"])
    q["y"] = u.uconvert(y_unit, q["y"])
    orderer = pcf.orderers.LocalFlowOrderer(metric_scale=u.Q(1.0, "kpc"))
    result = pcf.order(
        q, p, orderer, metadata=StateMetadata(usys=u.unitsystems.galactic)
    )
    assert result.chord.unit == u.unit(expected)


def test_quantity_hyperparameter_with_plain_tracers_is_refused():
    """A Quantity ``metric_scale`` has no unit system to strip into on bare arrays."""
    q, p = _arc_quantity()
    usys = u.unitsystems.galactic
    q_plain = {k: u.ustrip(usys, v) for k, v in q.items()}
    p_plain = {k: u.ustrip(usys, v) for k, v in p.items()}
    orderer = pcf.orderers.SOMOrderer(n_prototypes=12, metric_scale=u.Q(50.0, "Myr"))
    with pytest.raises(TypeError, match="hyperparameter is a Quantity"):
        pcf.order(q_plain, p_plain, orderer)


def test_som_quantity_metric_scale_accepts_a_time_unit():
    """``SOMOrderer``'s ``metric_scale`` must be stripped like everything else.

    #85: ``FullPhaseSpaceDistanceMetric`` multiplies ``metric_scale`` by a
    velocity difference to get a position difference, so it is dimensionally
    a time -- the metric's own docstring says so. The Quantity dispatch
    stripped ``positions``/``velocities`` but forwarded ``self`` (and so
    ``self.metric_scale``) untouched into the plain, non-``quax`` SOM core:
    a genuine time Quantity there reached ``metric_scale * d_vel`` still
    unit-ful while ``d_vel`` was already a bare number, raising
    ``UnitConversionError: 'Myr2' and '' (dimensionless) are not
    convertible`` from inside the squared term.
    """
    q, p = _arc_quantity()
    usys = u.unitsystems.galactic
    result = pcf.order(
        q,
        p,
        pcf.orderers.SOMOrderer(
            n_prototypes=12,
            metric=pcf.metrics.FullPhaseSpaceDistanceMetric(),
            metric_scale=u.Q(50.0, "Myr"),
        ),
        metadata=StateMetadata(usys=usys),
    )
    assert int(result.n_visited) == 120

    # The Quantity path must agree with the stripped one, not just avoid
    # raising -- a dispatch that silently dropped metric_scale to 0 would
    # also pass the assertion above.
    q_plain = {k: u.ustrip(usys, v) for k, v in q.items()}
    p_plain = {k: u.ustrip(usys, v) for k, v in p.items()}
    stripped = pcf.order(
        q_plain,
        p_plain,
        pcf.orderers.SOMOrderer(
            n_prototypes=12,
            metric=pcf.metrics.FullPhaseSpaceDistanceMetric(),
            metric_scale=float(u.ustrip(usys, u.Q(50.0, "Myr"))),
        ),
    )
    assert jnp.array_equal(result.indices, stripped.indices)


def test_default_pipeline_quantity_without_x_key():
    """Quantity inputs keyed ``phi1``/``phi2`` order like ``x``/``y``."""
    q, p = _arc_quantity()
    meta = StateMetadata(usys=u.unitsystems.galactic)
    rename = {"x": "phi1", "y": "phi2"}
    q_phi = {rename[k]: v for k, v in q.items()}
    p_phi = {rename[k]: v for k, v in p.items()}
    expected = pcf.order(q, p, metadata=meta)
    result = pcf.order(q_phi, p_phi, metadata=meta)
    assert jnp.array_equal(result.indices, expected.indices)


def test_local_flow_quantity_without_x_key():
    """The local-flow walk accepts Quantity dicts without an ``"x"`` key."""
    q, p = _arc_quantity()
    meta = StateMetadata(usys=u.unitsystems.galactic)
    orderer = pcf.orderers.LocalFlowOrderer(metric_scale=u.Q(1.0, "kpc"))
    rename = {"x": "phi1", "y": "phi2"}
    q_phi = {rename[k]: v for k, v in q.items()}
    p_phi = {rename[k]: v for k, v in p.items()}
    expected = pcf.order(q, p, orderer, metadata=meta)
    result = pcf.order(q_phi, p_phi, orderer, metadata=meta)
    assert jnp.array_equal(result.indices, expected.indices)


# --- the State API with Quantities: init, step, run, project, params --------

_STATE_N = 40
_STATE_META = StateMetadata(usys=u.unitsystems.galactic)


def _arc_quantity_in(n=_STATE_N, *, unit="kpc"):
    t = np.linspace(0.0, 1.0, n)
    scale = {"kpc": 1.0, "pc": 1000.0}[unit]
    q = {
        "x": u.Q(jnp.asarray(10.0 * t * scale), unit),
        "y": u.Q(jnp.asarray(np.sin(3.0 * t) * scale), unit),
    }
    p = {
        "x": u.Q(jnp.ones(n), "km/s"),
        "y": u.Q(jnp.asarray(3.0 * np.cos(3.0 * t)), "km/s"),
    }
    return q, p


_STATE_MST = pcf.orderers.MSTOrderer(k=8, jump_cap=2.0)
_STATE_SOM = pcf.orderers.SOMOrderer(n_prototypes=10, n_epochs=6)
_STATE_ORDERERS = {
    "walk": pcf.orderers.LocalFlowOrderer(metric_scale=u.Q(1.0, "kpc")),
    "mst": _STATE_MST,
    "ridge": pcf.orderers.RidgeOrderer(bandwidth=u.Q(0.3, "kpc")),
    "som": _STATE_SOM,
    "mst|som": _STATE_MST | _STATE_SOM,
}


@pytest.fixture(params=list(_STATE_ORDERERS), ids=list(_STATE_ORDERERS))
def state_orderer(request):
    return _STATE_ORDERERS[request.param]


def _state_fit(orderer, q, p):
    state = orderer.init(None, q, p, metadata=_STATE_META)
    state, _ = orderer.run(
        state, q, p, orderer.num_steps(_STATE_N), metadata=_STATE_META
    )
    return state


def test_state_methods_match_order_with_quantities(state_orderer):
    """``init`` + ``run`` + ``project`` with Quantities equals ``pcf.order``."""
    q, p = _arc_quantity_in()
    want = pcf.order(q, p, state_orderer, metadata=_STATE_META)
    got = state_orderer.project(
        _state_fit(state_orderer, q, p), q, p, metadata=_STATE_META
    )
    assert got.indices.tolist() == want.indices.tolist()
    assert isinstance(got.chord, u.AbstractQuantity)
    assert got.chord.unit == want.chord.unit
    # An anchor independent of ``pcf.order``: the arc runs 0 to 10 kpc in x, so
    # its chord spans a little over 10 kpc.
    span = np.nanmax(u.ustrip("kpc", got.chord)) - np.nanmin(u.ustrip("kpc", got.chord))
    assert 9.5 < span < 12.0
    np.testing.assert_allclose(
        u.ustrip("kpc", got.chord), u.ustrip("kpc", want.chord), equal_nan=True
    )


def test_a_state_holds_bare_numbers_not_quantities(state_orderer):
    """The State is in ``metadata.usys`` as plain arrays, never a Quantity."""
    q, p = _arc_quantity_in()
    state = _state_fit(state_orderer, q, p)
    for leaf in jax.tree.leaves(state):
        assert not isinstance(leaf, u.AbstractQuantity)
        assert isinstance(leaf, (jax.Array, np.ndarray))


@pytest.mark.parametrize("name", ["walk", "som"])
def test_step_equals_run_of_one_with_quantities(name):
    orderer = _STATE_ORDERERS[name]
    q, p = _arc_quantity_in()
    state = orderer.init(None, q, p, metadata=_STATE_META)
    stepped, _ = orderer.step(state, q, p, metadata=_STATE_META)
    ran, _ = orderer.run(state, q, p, 1, metadata=_STATE_META)
    for a, b in zip(jax.tree.leaves(stepped), jax.tree.leaves(ran), strict=True):
        # ``step`` runs eagerly and ``run`` as one fused program, so they agree to
        # float precision, not bit for bit (they differ by ~1e-7 on Linux).
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6, equal_nan=True)


def test_params_projects_data_in_other_units(state_orderer):
    """A fit in kpc projects pc data: the chord comes back in pc, 1000x as large."""
    q, p = _arc_quantity_in()
    q_pc, p_pc = _arc_quantity_in(unit="pc")
    params = state_orderer.params(_state_fit(state_orderer, q, p))
    in_kpc = state_orderer.project(params, q, p, metadata=_STATE_META)
    in_pc = state_orderer.project(params, q_pc, p, metadata=_STATE_META)
    assert in_pc.indices.tolist() == in_kpc.indices.tolist()
    assert in_pc.chord.unit == u.unit("pc")
    np.testing.assert_allclose(
        u.ustrip("pc", in_pc.chord),
        1000.0 * u.ustrip("kpc", in_kpc.chord),
        rtol=1e-4,
        equal_nan=True,
    )


@pytest.mark.parametrize("method", ["init", "step", "run", "project"])
def test_state_methods_need_a_unit_system_for_quantities(method):
    orderer = _STATE_ORDERERS["mst"]
    q, p = _arc_quantity_in()
    state = orderer.init(None, q, p, metadata=_STATE_META)
    call = {
        "init": lambda: orderer.init(None, q, p),
        "step": lambda: orderer.step(state, q, p),
        "run": lambda: orderer.run(state, q, p, 1),
        "project": lambda: orderer.project(state, q, p),
    }[method]
    with pytest.raises(TypeError, match="usys"):
        call()
