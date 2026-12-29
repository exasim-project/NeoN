# SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
#
# SPDX-License-Identifier: MIT

import gc

import pytest
import neon
from neon import exp, imp


def test_dsl_scalar_operators(executor):
    # Setup
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 10, 1.0)
    phi = neon.ScalarVolumeField(exec, "phi", mesh)

    # 1. Test Temporal Operator Construction
    ddt_op = imp.ddt(phi)
    assert isinstance(ddt_op, neon.TemporalOperatorScalar)
    assert ddt_op.get_name() == "DdtOperator"

    # 2. Test Spatial Operator Construction
    source_op = imp.source(phi, phi)
    assert isinstance(source_op, neon.SpatialOperatorScalar)
    assert source_op.get_name() == "sourceTerm"

    # spataial + spatial -> expression
    eqn = source_op + source_op
    assert isinstance(eqn, neon.ExpressionScalar)
    assert eqn.size() == 2

    # spataial - spatial -> expression
    eqn = source_op - source_op
    assert isinstance(eqn, neon.ExpressionScalar)
    assert eqn.size() == 2

    # temporal + temporal -> expression
    eqn = ddt_op + ddt_op
    assert isinstance(eqn, neon.ExpressionScalar)
    assert eqn.size() == 2

    # temporal - temporal -> expression
    eqn = ddt_op - ddt_op
    assert isinstance(eqn, neon.ExpressionScalar)
    assert eqn.size() == 2

    # temporal + spatial -> expression
    eqn = ddt_op + source_op
    assert eqn.size() == 2

    # temporal - spatial -> expression
    eqn = ddt_op - source_op
    assert eqn.size() == 2

    # spatial + temporal -> expression
    eqn = source_op + ddt_op
    assert eqn.size() == 2

    # spatial - temporal -> expression
    eqn = source_op - ddt_op
    assert eqn.size() == 2

    eqn = eqn + ddt_op
    assert eqn.size() == 3

    eqn = ddt_op + ddt_op + source_op + source_op
    assert eqn.size() == 4

    scaled_eqn = 2.0 * eqn
    assert isinstance(scaled_eqn, neon.ExpressionScalar)
    assert scaled_eqn.size() == 4

    eqn1 = ddt_op + source_op
    eqn2 = source_op + source_op
    res_eqn = eqn1 + eqn2
    assert isinstance(res_eqn, neon.ExpressionScalar)
    assert res_eqn.size() == 4

    res_eqn = eqn1 - eqn2
    assert isinstance(res_eqn, neon.ExpressionScalar)
    assert res_eqn.size() == 4


def test_dsl_vector_operators(executor):
    # Setup
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 10, 1.0)
    phi = neon.VectorVolumeField(exec, "phi", mesh)
    coeff = neon.ScalarVolumeField(exec, "coeff", mesh)

    # Temporal Operator Construction
    ddt_op = imp.ddt(phi)
    assert isinstance(ddt_op, neon.TemporalOperatorVector)
    assert ddt_op.get_name() == "DdtOperator"

    # Spatial Operator Construction
    source_op = imp.source(coeff, phi)
    assert isinstance(source_op, neon.SpatialOperatorVector)
    assert source_op.get_name() == "sourceTerm"

    # spataial + spatial -> expression
    eqn = source_op + source_op
    assert isinstance(eqn, neon.ExpressionVector)
    assert eqn.size() == 2

    # spataial - spatial -> expression
    eqn = source_op - source_op
    assert isinstance(eqn, neon.ExpressionVector)
    assert eqn.size() == 2

    # temporal + temporal -> expression
    eqn = ddt_op + ddt_op
    assert isinstance(eqn, neon.ExpressionVector)
    assert eqn.size() == 2

    # temporal - temporal -> expression
    eqn = ddt_op - ddt_op
    assert isinstance(eqn, neon.ExpressionVector)
    assert eqn.size() == 2

    # temporal + spatial -> expression
    eqn = ddt_op + source_op
    assert eqn.size() == 2

    # temporal - spatial -> expression
    eqn = ddt_op - source_op
    assert eqn.size() == 2

    # spatial + temporal -> expression
    eqn = source_op + ddt_op
    assert eqn.size() == 2

    # spatial - temporal -> expression
    eqn = source_op - ddt_op
    assert eqn.size() == 2

    eqn = eqn + ddt_op
    assert eqn.size() == 3

    eqn = ddt_op + ddt_op + source_op + source_op
    assert eqn.size() == 4

    scaled_eqn = 2.0 * eqn
    assert isinstance(scaled_eqn, neon.ExpressionVector)
    assert scaled_eqn.size() == 4

    eqn1 = ddt_op + source_op
    eqn2 = source_op + source_op
    res_eqn = eqn1 + eqn2
    assert isinstance(res_eqn, neon.ExpressionVector)
    assert res_eqn.size() == 4

    res_eqn = eqn1 - eqn2
    assert isinstance(res_eqn, neon.ExpressionVector)
    assert res_eqn.size() == 4


def test_dsl_ddt_rho_scalar_overloads(executor):
    """imp.ddt(rho, phi) and exp.ddt(rho, phi) (scalar-scalar) construct correctly
    through the Python bindings.

    Both free functions already had C++-level coverage (test/finiteVolume/
    cellCentred/operator/ddtOperator.cpp), but that bypasses nanobind entirely and
    cannot catch registration, overload-resolution, or lifetime-policy regressions
    in the bindings themselves -- which is what this test is for.
    """
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 10, 1.0)
    rho = neon.ScalarVolumeField(exec, "rho", mesh)
    phi = neon.ScalarVolumeField(exec, "phi", mesh)
    U = neon.VectorVolumeField(exec, "U", mesh)

    # Construction: imp.ddt(rho, phi), both scalar.
    imp_op = imp.ddt(rho, phi)
    assert isinstance(imp_op, neon.TemporalOperatorScalar)
    assert imp_op.get_name() == "DdtOperator"

    # Construction: exp.ddt(rho, phi), both scalar.
    exp_op = exp.ddt(rho, phi)
    assert isinstance(exp_op, neon.TemporalOperatorScalar)
    assert exp_op.get_name() == "DdtOperator"

    # The two new operators compose like any other TemporalOperatorScalar.
    eqn = imp_op + exp_op
    assert isinstance(eqn, neon.ExpressionScalar)
    assert eqn.size() == 2

    eqn = imp_op - exp_op
    assert isinstance(eqn, neon.ExpressionScalar)
    assert eqn.size() == 2

    # Overload resolution: ddt(rho, U) (scalar-vector) is bound under the same
    # Python name ("ddt") as the new scalar-scalar overload; it must still resolve
    # to the vector operator rather than being shadowed by the new one.
    imp_vec_op = imp.ddt(rho, U)
    assert isinstance(imp_vec_op, neon.TemporalOperatorVector)

    # Lifetime: nb::keep_alive<0, 1>()/<0, 2>() on both bindings are meant to keep
    # rho and phi alive for as long as the operator built from them is. Dropping the
    # local Python names and forcing a collection exercises that policy.
    del rho, phi, U
    import gc

    gc.collect()
    assert imp_op.get_name() == "DdtOperator"
    assert exp_op.get_name() == "DdtOperator"
    assert imp_vec_op.get_name() == "DdtOperator"


def _cell_volumes(mesh):
    """The mesh cell volumes as a host NumPy array."""
    np = pytest.importorskip("numpy")
    return np.asarray(mesh.cell_volumes.copy_to_host())


def test_dsl_susp_scalar_sign_split(executor):
    """imp.susp assembles the SuSp sign split for a scalar field.

    coeff >= 0 -> implicit: diagonal += coeff*V, rhs untouched.
    coeff <  0 -> explicit: diagonal untouched, rhs -= coeff*V*phi (i.e. += |coeff|*V*phi).

    Both branches share the same operator name and Python type, so only the assembled
    system distinguishes them (and distinguishes imp.susp from imp.source).
    """
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 10, 1.0)
    vol = _cell_volumes(mesh)

    phi = neon.ScalarVolumeField(exec, "phi", mesh)
    neon.fill(phi.internal_vector(), 10.0)
    coeff = neon.ScalarVolumeField(exec, "coeff", mesh)

    # Positive coefficient: behaves like imp.source (Sp).
    neon.fill(coeff.internal_vector(), 2.0)
    op = imp.susp(coeff, phi)
    assert isinstance(op, neon.SpatialOperatorScalar)
    values, rhs = neon.assemble_spatial(op + op, mesh)
    # Two identical terms, so the total diagonal is 2 * (2 * V).
    assert np.isclose(np.sum(values), 2.0 * np.sum(2.0 * vol))
    assert np.allclose(rhs, 0.0)

    # Negative coefficient: nothing implicit, everything on the rhs.
    neon.fill(coeff.internal_vector(), -3.0)
    values, rhs = neon.assemble_spatial(imp.susp(coeff, phi) + imp.susp(coeff, phi), mesh)
    assert np.allclose(values, 0.0)
    assert np.allclose(rhs, 2.0 * 3.0 * vol * 10.0)

    # Contrast: imp.source is unconditionally implicit, so a negative coefficient lands
    # on the diagonal instead. This is what an incorrectly bound imp.susp would silently do.
    values, rhs = neon.assemble_spatial(imp.source(coeff, phi) + imp.source(coeff, phi), mesh)
    assert np.isclose(np.sum(values), 2.0 * np.sum(-3.0 * vol))
    assert np.allclose(rhs, 0.0)


def test_dsl_susp_vector_sign_split(executor):
    """imp.susp resolves and assembles for a Vec3 field (the <Vec3> overload)."""
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 10, 1.0)
    vol = _cell_volumes(mesh)

    phi = neon.VectorVolumeField(exec, "U", mesh)
    neon.fill(phi.internal_vector(), neon.Vec3(10.0, 20.0, 30.0))
    coeff = neon.ScalarVolumeField(exec, "coeff", mesh)

    neon.fill(coeff.internal_vector(), 2.0)
    op = imp.susp(coeff, phi)
    assert isinstance(op, neon.SpatialOperatorVector)
    values, rhs = neon.assemble_spatial(op + op, mesh)
    assert np.isclose(sum(v[0] for v in values), np.sum(2.0 * 2.0 * vol))
    assert all(r[0] == 0.0 and r[1] == 0.0 and r[2] == 0.0 for r in rhs)

    neon.fill(coeff.internal_vector(), -3.0)
    values, rhs = neon.assemble_spatial(imp.susp(coeff, phi) + imp.susp(coeff, phi), mesh)
    assert all(v[0] == 0.0 and v[1] == 0.0 and v[2] == 0.0 for v in values)
    assert np.allclose([r[0] for r in rhs], 2.0 * 3.0 * vol * 10.0)
    assert np.allclose([r[1] for r in rhs], 2.0 * 3.0 * vol * 20.0)
    assert np.allclose([r[2] for r in rhs], 2.0 * 3.0 * vol * 30.0)


def test_dsl_susp_scaling_is_linear(executor):
    """The expression scaling acts on the split SuSp term, not on its coefficient.

    Expression subtraction sets an operator's scaling to -1. If SuSp split the already
    scaled product, a negative scaling would move a positive coefficient off the diagonal
    and onto the rhs instead of negating the diagonal entry — so `susp - susp` would not
    cancel and `2*susp - susp` would not equal `susp`.
    """
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 10, 1.0)
    vol = _cell_volumes(mesh)

    phi = neon.ScalarVolumeField(exec, "phi", mesh)
    neon.fill(phi.internal_vector(), 10.0)
    coeff = neon.ScalarVolumeField(exec, "coeff", mesh)

    for c in (2.0, -3.0):
        neon.fill(coeff.internal_vector(), c)

        # susp - susp assembles nothing, for either sign of the coefficient.
        values, rhs = neon.assemble_spatial(
            imp.susp(coeff, phi) - imp.susp(coeff, phi), mesh
        )
        assert np.allclose(values, 0.0)
        assert np.allclose(rhs, 0.0)

        # 2*susp - susp is exactly susp.
        scaled, scaled_rhs = neon.assemble_spatial(
            2.0 * imp.susp(coeff, phi) - imp.susp(coeff, phi), mesh
        )
        plain, plain_rhs = neon.assemble_spatial(
            imp.susp(coeff, phi) + 0.0 * imp.susp(coeff, phi), mesh
        )
        assert np.allclose(scaled, plain)
        assert np.allclose(scaled_rhs, plain_rhs)

        # And the single term still lands where the sign says it should.
        if c > 0:
            assert np.isclose(np.sum(plain), np.sum(c * vol))
            assert np.allclose(plain_rhs, 0.0)
        else:
            assert np.allclose(plain, 0.0)
            assert np.allclose(plain_rhs, -c * vol * 10.0)



def _steady_schemes(laplacian_scheme):
    """fvSchemes for a steady solve with the given laplacian(gamma,T) scheme."""
    time_integration = neon.Dictionary()
    time_integration.insert_string("type", "steadyState")
    laplacian_schemes = neon.Dictionary()
    laplacian_schemes.insert_token_list("laplacian(gamma,T)", neon.TokenList(laplacian_scheme))
    schemes = neon.Dictionary()
    schemes.insert_dict("timeIntegration", time_integration)
    schemes.insert_dict("laplacianSchemes", laplacian_schemes)
    return schemes


def _cg_solver():
    """fvSolution for the Ginkgo CG solver."""
    criteria = neon.Dictionary()
    criteria.insert_int("iteration", 100)
    criteria.insert_double("relative_residual_norm", 1e-12)
    solution = neon.Dictionary()
    solution.insert_string("solver", "Ginkgo")
    solution.insert_string("type", "solver::Cg")
    solution.insert_dict("criteria", criteria)
    return solution


@pytest.mark.skipif(not neon.__has_ginkgo__, reason="requires Ginkgo")
def test_solve_laplacian_with_fixed_value_bcs(executor):
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 10)
    # the mesh frees its cell centres after the first solve, so copy them here
    x = np.asarray(mesh.cell_centers.copy_to_host())[:, 0].copy()

    bcs = []
    for patch, value in enumerate([0.0, 1.0]):
        d = neon.Dictionary()
        d.insert_string("type", "fixedValue")
        d.insert_double("fixedValue", value)
        bcs.append(neon.ScalarVolumeBoundary(mesh, d, patch))
    T = neon.ScalarVolumeField(exec, "T", mesh, bcs)
    neon.fill(T.internal_vector(), 0.0)
    T.correct_boundary_conditions()

    gamma = neon.ScalarSurfaceField(exec, "gamma", mesh)
    neon.fill(gamma.internal_vector(), 1.0)
    neon.fill(gamma.boundary_data_value(), 1.0)

    # a single operator has to be added to an expression to be solved
    eqn = neon.ExpressionScalar(exec) + imp.laplacian(gamma, T)
    schemes = _steady_schemes(["Gauss", "linear", "uncorrected"])
    stats = neon.solve(eqn, T, 0.0, 1.0, schemes, _cg_solver())

    assert isinstance(stats, neon.SolverStats)
    assert stats.entries[0].num_iter > 0
    # T'' = 0 with T(0) = 0 and T(1) = 1 gives T = x, which is reproduced exactly
    assert np.allclose(np.asarray(T.internal_vector().copy_to_host()), x)


def _uniform(cls, exec, mesh, value):
    field = cls(exec, "f", mesh)
    neon.fill(field.internal_vector(), value)
    neon.fill(field.boundary_data_value(), value)
    return field


def test_imp_sp_is_imp_source():
    """``imp.sp`` is the fvm::Sp name for ``imp.source``."""
    assert imp.sp is imp.source


def test_exp_reconstruct_is_reconstruct():
    assert exp.reconstruct is neon.reconstruct


@pytest.mark.skipif(not neon.__has_ginkgo__, reason="requires Ginkgo")
def test_exp_div_of_a_vector_field_solves_like_its_components(executor):
    """Sp(2, U) + exp.div(phi, U) == 0 gives in each component what the scalar form gives."""
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_2d_uniform_mesh(exec, 3, 2)
    phi = neon.ScalarSurfaceField(exec, "phi", mesh)
    phi.internal_vector()[:] = np.arange(1.0, 1.0 + phi.size())
    phi.boundary_data_value()[:] = np.arange(3.0, 3.0 + phi.boundary_data_value().size())
    coeff = _uniform(neon.ScalarVolumeField, exec, mesh, 2.0)

    def solve(cls, expression, internal, boundary):
        f = cls(exec, "f", mesh)
        f.internal_vector()[:] = internal
        f.boundary_data_value()[:] = boundary
        schemes = _steady_schemes(["Gauss", "linear", "uncorrected"])
        div_schemes = neon.Dictionary()
        div_schemes.insert_token_list("div(phi,f)", neon.TokenList(["Gauss", "linear"]))
        schemes.insert_dict("divSchemes", div_schemes)
        eqn = expression(exec) + imp.sp(coeff, f) + exp.div(phi, f)
        neon.solve(eqn, f, 0.0, 1.0, schemes, _cg_solver())
        return np.asarray(f.internal_vector().copy_to_host())

    internal = np.arange(18.0).reshape(6, 3) ** 1.5
    boundary = np.arange(30.0).reshape(10, 3) ** 1.2
    result = solve(neon.VectorVolumeField, neon.ExpressionVector, internal, boundary)

    for i in range(3):
        component = solve(
            neon.ScalarVolumeField,
            neon.ExpressionScalar,
            internal[:, i].copy(),
            boundary[:, i].copy(),
        )
        assert np.abs(component).max() > 1.0
        np.testing.assert_allclose(result[:, i], component, rtol=1e-12)


FIELD_SOURCE_CASES = {
    "scalar": (neon.ScalarVolumeField, 2.0),
    "vec3": (neon.VectorVolumeField, neon.Vec3(1.0, 2.0, 3.0)),
}


def _solve_source_balance(exec, mesh, cls, value, build):
    """Solve ``build(Sp(3, phi), source) == 0`` steadily and return phi's cell values."""
    np = pytest.importorskip("numpy")
    phi = _uniform(cls, exec, mesh, value)
    coeff = _uniform(neon.ScalarVolumeField, exec, mesh, 3.0)
    source = _uniform(cls, exec, mesh, value)
    eqn = build(neon.ExpressionScalar(exec) + imp.sp(coeff, phi), source)
    neon.solve(eqn, phi, 0.0, 1.0, _steady_schemes(["Gauss", "linear", "uncorrected"]), _cg_solver())
    return np.asarray(phi.internal_vector().copy_to_host())


# 3*phi - 6 = 0 (or 3*phi + 6 = 0) in every cell.
FIELD_SOURCE_FORMS = {
    "sub_field": (lambda eqn, f: eqn - f, 2.0),
    "sub_exp_source": (lambda eqn, f: eqn - exp.source(f), 2.0),
    "add_field": (lambda eqn, f: eqn + f, -2.0),
    "add_exp_source": (lambda eqn, f: eqn + exp.source(f), -2.0),
}


# 3*phi - 6 = 0 again, with a minus sign on an operator or on an expression.
NEGATED_FORMS = {
    "operator": (lambda eqn, f: eqn + -exp.source(f), 2.0),
    "expression": (lambda eqn, f: -(-eqn + exp.source(f)), 2.0),
    "twice": (lambda eqn, f: eqn - -exp.source(f), -2.0),
}


@pytest.mark.skipif(not neon.__has_ginkgo__, reason="requires Ginkgo")
@pytest.mark.parametrize("build, expected", NEGATED_FORMS.values(), ids=NEGATED_FORMS)
def test_unary_minus_changes_the_sign_of_a_term(executor, build, expected):
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_2d_uniform_mesh(exec, 2, 2)

    values = _solve_source_balance(exec, mesh, neon.ScalarVolumeField, 6.0, build)

    np.testing.assert_allclose(values, expected, rtol=1e-10)


@pytest.mark.parametrize("cls", [neon.ScalarVolumeField, neon.VectorVolumeField])
def test_unary_minus_negates_the_assembled_matrix(executor, cls):
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_2d_uniform_mesh(exec, 3, 2)
    phi = cls(exec, "phi", mesh)
    coeff = _uniform(neon.ScalarVolumeField, exec, mesh, 3.0)
    expr_cls = neon.ExpressionScalar if cls is neon.ScalarVolumeField else neon.ExpressionVector

    def matrix(term):
        values, _ = neon.assemble_spatial(expr_cls(exec) + term, mesh)
        return np.array([v if isinstance(v, float) else [v[0], v[1], v[2]] for v in values])

    term = imp.sp(coeff, phi)
    assert np.abs(matrix(term)).max() > 0.0
    np.testing.assert_allclose(matrix(-term), -matrix(term), rtol=1e-12)
    np.testing.assert_allclose(matrix(-(term + term)), -2.0 * matrix(term), rtol=1e-12)


def test_unary_minus_keeps_the_type(executor):
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)
    T = neon.ScalarVolumeField(exec, "T", mesh)
    U = neon.VectorVolumeField(exec, "U", mesh)
    for term in (imp.ddt(T), imp.ddt(U), exp.grad(T), exp.source(T), imp.ddt(T) + exp.source(T)):
        assert type(-term) is type(term)


@pytest.mark.skipif(not neon.__has_ginkgo__, reason="requires Ginkgo")
@pytest.mark.parametrize("build, expected", FIELD_SOURCE_FORMS.values(), ids=FIELD_SOURCE_FORMS)
def test_volume_field_in_an_equation_is_an_explicit_source(executor, build, expected):
    """``eqn - field`` solves exactly as ``eqn - exp.source(field)``; ``+`` likewise."""
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4, 1.0)

    values = _solve_source_balance(exec, mesh, neon.ScalarVolumeField, 6.0, build)

    np.testing.assert_allclose(values, expected, rtol=1e-10)


@pytest.mark.skipif(not neon.__has_ginkgo__, reason="requires Ginkgo")
@pytest.mark.parametrize("cls", [neon.ScalarVolumeField, neon.VectorVolumeField])
def test_solve_takes_an_equation(executor, cls):
    """Sp(coeff, phi) == source gives phi = source / coeff, the same as lhs - rhs."""
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_2d_uniform_mesh(exec, 3, 2)
    coeff = neon.ScalarVolumeField(exec, "coeff", mesh, 4.0)
    source = cls(exec, "source", mesh)
    shape = (6,) if cls is neon.ScalarVolumeField else (6, 3)
    values = np.arange(1.0, 1.0 + np.prod(shape)).reshape(shape)
    source.internal_vector()[:] = values

    phi = cls(exec, "phi", mesh)
    eqn = imp.sp(coeff, phi) == exp.source(source)
    schemes = _steady_schemes(["Gauss", "linear", "uncorrected"])
    stats = neon.solve(eqn, phi, t=0.0, dt=1.0, fv_schemes=schemes, fv_solution=_cg_solver())

    assert isinstance(stats, neon.SolverStats)
    result = np.asarray(phi.internal_vector().copy_to_host())
    np.testing.assert_allclose(result, values / 4.0, rtol=1e-10)


EQUATION_TYPES = {
    "scalar": (neon.ScalarVolumeField, neon.EquationScalar, neon.ExpressionScalar),
    "vec3": (neon.VectorVolumeField, neon.EquationVector, neon.ExpressionVector),
}


@pytest.mark.parametrize("cls, eqn_cls, expr_cls", EQUATION_TYPES.values(), ids=EQUATION_TYPES)
def test_equal_makes_an_equation_of_any_two_terms(executor, cls, eqn_cls, expr_cls):
    name, exec = executor
    mesh = neon.create_2d_uniform_mesh(exec, 3, 2)
    phi = cls(exec, "phi", mesh)
    terms = {"spatial": exp.source(phi), "temporal": imp.ddt(phi)}
    terms["expression"] = terms["temporal"] + terms["spatial"]
    sizes = {"spatial": 1, "temporal": 1, "expression": 2}

    for left, lhs in terms.items():
        for right, rhs in terms.items():
            eqn = lhs == rhs
            assert isinstance(eqn, eqn_cls)
            assert isinstance(eqn.lhs(), expr_cls)
            assert eqn.lhs().size() == sizes[left]
            assert eqn.rhs().size() == sizes[right]
            assert eqn.expression().size() == sizes[left] + sizes[right]


def test_equation_is_lhs_minus_rhs(executor):
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_2d_uniform_mesh(exec, 3, 2)
    phi = neon.ScalarVolumeField(exec, "phi", mesh)
    a = imp.sp(neon.ScalarVolumeField(exec, "a", mesh, 5.0), phi)
    b = imp.sp(neon.ScalarVolumeField(exec, "b", mesh, 2.0), phi)

    eqn = a == b

    diagonal = np.sum(neon.assemble_spatial(eqn.expression(), mesh)[0])
    volume = mesh.cell_volumes.sum()
    assert diagonal == pytest.approx(3.0 * volume, rel=1e-12)
    # the sides stay available on their own
    assert np.sum(neon.assemble_spatial(eqn.lhs(), mesh)[0]) == pytest.approx(5.0 * volume, rel=1e-12)
    assert np.sum(neon.assemble_spatial(eqn.rhs(), mesh)[0]) == pytest.approx(2.0 * volume, rel=1e-12)


def test_equation_keeps_its_fields_alive(executor):
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_2d_uniform_mesh(exec, 3, 2)

    def make(part):
        phi = neon.ScalarVolumeField(exec, "phi", mesh, 1.0)
        coeff = neon.ScalarVolumeField(exec, "coeff", mesh, 2.0)
        eqn = imp.sp(coeff, phi) == imp.sp(coeff, phi)
        return getattr(eqn, part)()

    parts = {part: make(part) for part in ("lhs", "rhs", "expression")}
    gc.collect()

    volume = mesh.cell_volumes.sum()
    for part, expected in {"lhs": 2.0, "rhs": 2.0, "expression": 0.0}.items():
        diagonal = np.sum(neon.assemble_spatial(parts[part], mesh)[0])
        assert diagonal == pytest.approx(expected * volume, rel=1e-12, abs=1e-12)


def test_equal_with_a_wrong_operand_raises(executor):
    """Python would return False if the operator did not know the operand."""
    name, exec = executor
    other_exec = neon.CPUExecutor() if name == "serial" else neon.SerialExecutor()
    mesh = neon.create_1d_uniform_mesh(exec, 4)
    term = exp.source(neon.ScalarVolumeField(exec, "T", mesh))
    for wrong in (0.0, None, exp.source(neon.VectorVolumeField(exec, "U", mesh))):
        with pytest.raises(TypeError):
            term == wrong
    other = neon.ScalarVolumeField(other_exec, "T", neon.create_1d_uniform_mesh(other_exec, 4))
    with pytest.raises(ValueError, match="same executor"):
        term == exp.source(other)


def test_an_equation_has_no_truth_value(executor):
    name, exec = executor
    phi = neon.ScalarVolumeField(exec, "phi", neon.create_1d_uniform_mesh(exec, 4))
    a, b = exp.source(phi), exp.source(phi)
    with pytest.raises(TypeError, match="no truth value"):
        bool(a == b)
    with pytest.raises(TypeError, match="no truth value"):
        a != b
    with pytest.raises(TypeError, match="no truth value"):
        b in [a]


def test_terms_are_hashed_by_identity(executor):
    name, exec = executor
    phi = neon.ScalarVolumeField(exec, "phi", neon.create_1d_uniform_mesh(exec, 4))
    a, b, t = exp.source(phi), exp.source(phi), imp.ddt(phi)
    names = {a: "a", b: "b", t: "t", a + b: "sum"}
    assert len(names) == 4
    assert names[a] == "a"
    assert names[b] == "b"
    assert t in names


@pytest.mark.parametrize("cls, value", FIELD_SOURCE_CASES.values(), ids=FIELD_SOURCE_CASES)
def test_operators_minus_volume_field_are_expressions(executor, cls, value):
    """Spatial operators and expressions take a same-type volume field as a source term."""
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4, 1.0)
    phi = _uniform(cls, exec, mesh, value)
    coeff = _uniform(neon.ScalarVolumeField, exec, mesh, 3.0)
    source = _uniform(cls, exec, mesh, value)

    assert (imp.sp(coeff, phi) - source).size() == 2
    assert (imp.sp(coeff, phi) + source).size() == 2
    assert ((imp.sp(coeff, phi) + imp.sp(coeff, phi)) - source).size() == 3


@pytest.mark.parametrize("cls, value", FIELD_SOURCE_CASES.values(), ids=FIELD_SOURCE_CASES)
def test_temporal_operator_minus_volume_field_is_an_expression(executor, cls, value):
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4, 1.0)
    phi = _uniform(cls, exec, mesh, value)
    source = _uniform(cls, exec, mesh, value)

    eqn = imp.ddt(phi) - source

    assert eqn.size() == 2


FIELD_SOURCE_OPS = {
    "add": lambda eqn, f: eqn + f,
    "sub": lambda eqn, f: eqn - f,
}


@pytest.mark.parametrize("build", FIELD_SOURCE_OPS.values(), ids=FIELD_SOURCE_OPS)
def test_field_source_of_another_mesh_raises_at_assembly(executor, build):
    """A source field with fewer cells than the solved mesh would be read out of bounds."""
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4, 1.0)
    smaller_mesh = neon.create_1d_uniform_mesh(exec, 2, 1.0)
    phi = _uniform(neon.ScalarVolumeField, exec, mesh, 1.0)
    coeff = _uniform(neon.ScalarVolumeField, exec, mesh, 3.0)
    source = _uniform(neon.ScalarVolumeField, exec, smaller_mesh, 1.0)

    eqn = build(imp.sp(coeff, phi), source)

    with pytest.raises(ValueError, match="one value per cell"):
        neon.solve(
            eqn, phi, 0.0, 1.0, _steady_schemes(["Gauss", "linear", "uncorrected"]), _cg_solver()
        )


@pytest.mark.parametrize("build", FIELD_SOURCE_OPS.values(), ids=FIELD_SOURCE_OPS)
def test_field_source_on_another_executor_raises(executor, build):
    name, exec = executor
    other_exec = neon.CPUExecutor() if name == "serial" else neon.SerialExecutor()
    mesh = neon.create_1d_uniform_mesh(exec, 4, 1.0)
    other_mesh = neon.create_1d_uniform_mesh(other_exec, 4, 1.0)
    phi = _uniform(neon.ScalarVolumeField, exec, mesh, 1.0)
    coeff = _uniform(neon.ScalarVolumeField, exec, mesh, 3.0)
    source = _uniform(neon.ScalarVolumeField, other_exec, other_mesh, 1.0)

    for lhs in (imp.sp(coeff, phi), imp.ddt(phi), neon.ExpressionScalar(exec) + imp.sp(coeff, phi)):
        with pytest.raises(ValueError, match="same executor"):
            build(lhs, source)


def _interpolation_schemes(entries):
    schemes = neon.Dictionary()
    interpolation = neon.Dictionary()
    for key, tokens in entries.items():
        interpolation.insert_token_list(key, neon.TokenList(tokens))
    schemes.insert_dict("interpolationSchemes", interpolation)
    return schemes


def test_exp_interpolate_matches_the_linear_surface_interpolation(executor):
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4, 1.0)
    field = neon.ScalarVolumeField(exec, "rAU", mesh)
    neon.fill(field.internal_vector(), 1.0)
    neon.fill(field.boundary_data_value(), 1.0)
    expected = neon.SurfaceInterpolationScalar(exec, mesh, neon.TokenList(["linear"])).interpolate(field)

    by_default = exp.interpolate(field, _interpolation_schemes({"default": ["linear"]}))
    by_name = exp.interpolate(field, _interpolation_schemes({"interpolate(rAU)": ["linear"]}))
    by_scheme = exp.interpolate(field, neon.TokenList(["linear"]))

    for result in (by_default, by_name, by_scheme):
        assert result.name == expected.name
        np.testing.assert_allclose(
            np.asarray(result.internal_vector().copy_to_host()),
            np.asarray(expected.internal_vector().copy_to_host()),
        )


def test_exp_interpolate_without_a_scheme_raises_value_error(executor):
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4, 1.0)
    field = neon.ScalarVolumeField(exec, "rAU", mesh)

    with pytest.raises(ValueError, match="interpolate\\(rAU\\)"):
        exp.interpolate(field, _interpolation_schemes({"interpolate(other)": ["linear"]}))


@pytest.mark.parametrize("scheme", ["upwind", "linearUpwind", "linearUpwindV", "limitedLinear", "vanLeer"])
def test_exp_interpolate_with_a_flux_scheme_raises_value_error(executor, scheme):
    """These schemes need a face flux; without one NeoN would exit the process."""
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4, 1.0)
    field = neon.ScalarVolumeField(exec, "rAU", mesh)

    with pytest.raises(ValueError, match="face flux"):
        exp.interpolate(field, neon.TokenList([scheme]))
    with pytest.raises(ValueError, match="face flux"):
        exp.interpolate(field, _interpolation_schemes({"default": [scheme]}))


@pytest.mark.parametrize("scheme", [["linera"], []])
def test_exp_interpolate_with_an_unknown_scheme_raises_value_error(executor, scheme):
    """The interpolation factory would exit the process on an unknown name."""
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4, 1.0)
    field = neon.ScalarVolumeField(exec, "rAU", mesh)

    with pytest.raises(ValueError, match="scheme"):
        exp.interpolate(field, neon.TokenList(scheme))
    with pytest.raises(ValueError, match="scheme"):
        exp.interpolate(field, _interpolation_schemes({"default": scheme}))
