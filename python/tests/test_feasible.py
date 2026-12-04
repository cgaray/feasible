import math
import pytest

import feasible


def test_lp_expression_api():
    m = feasible.Model("maximize")
    x = m.add_var(lb=0.0, obj=10.0, name="x")
    y = m.add_var(lb=0.0, obj=6.0, name="y")
    z = m.add_var(lb=0.0, obj=4.0, name="z")
    p = m.add_constr(x + y + z <= 100.0, name="p")
    m.add_constr(10.0 * x + 4.0 * y + 5.0 * z <= 600.0)
    m.add_constr(2.0 * x + 2.0 * y + 6.0 * z <= 300.0)

    res = m.solve()
    assert res.is_optimal
    assert res.status == "optimal"
    assert res.objective == pytest.approx(2200.0 / 3.0, rel=1e-9)
    assert res.value(x.index) == pytest.approx(100.0 / 3.0, rel=1e-9)
    assert res.value(y.index) == pytest.approx(200.0 / 3.0, rel=1e-9)
    assert res.value(z.index) == pytest.approx(0.0, abs=1e-9)
    assert res.dual(p.index) == pytest.approx(10.0 / 3.0, rel=1e-9)
    assert res.certified_bound is not None
    assert res.certified_bound >= res.objective - 1e-6


def test_mip_knapsack():
    m = feasible.Model("maximize")
    weights = [2.0, 3.0, 4.0, 5.0]
    values = [3.0, 4.0, 5.0, 8.0]
    xs = [m.add_bin_var(obj=v, name=f"x{i}") for i, v in enumerate(values)]
    m.add_constr(sum(w * x for w, x in zip(weights, xs)) <= 5.0)
    res = m.solve(mip_gap=0.0)
    assert res.is_optimal
    assert res.objective == pytest.approx(8.0, abs=1e-9)
    assert [round(res.value(x.index)) for x in xs] == [0, 0, 0, 1]


def test_methods_and_warm_start():
    m = feasible.Model("minimize")
    x = m.add_var(lb=0.0, obj=2.0)
    y = m.add_var(lb=0.0, obj=3.0)
    m.add_constr(x + y >= 4.0)
    m.add_constr(2.0 * x + y >= 5.0)

    for method in ("auto", "primal", "barrier", "pdlp"):
        res = m.solve(method=method)
        assert res.is_optimal
        assert res.objective == pytest.approx(8.0, abs=1e-6)

    base = m.solve(presolve=False)
    assert base.basis is not None
    m.set_obj(x, 2.5)
    warm = m.solve(warm_start=base.basis, presolve=False)
    assert warm.is_optimal
    assert warm.objective == pytest.approx(10.0, abs=1e-6)


def test_infeasible_and_iis():
    m = feasible.Model("minimize")
    x = m.add_var(lb=0.0, ub=10.0, obj=1.0)
    y = m.add_var(lb=0.0, ub=10.0, obj=1.0)
    c0 = m.add_constr(x + y <= 5.0)
    c1 = m.add_constr(x + 2.0 * y >= 12.0)
    m.add_constr(x - y <= 100.0)

    res = m.solve()
    assert res.status == "infeasible"
    assert not res.is_optimal
    assert res.objective is None

    iis = m.compute_iis()
    assert iis is not None
    assert iis.minimal
    assert c0.index in iis.constrs
    assert c1.index in iis.constrs


def test_lp_and_mps_roundtrip():
    lp_text = """
    Maximize
      obj: 3 x + 2 y
    Subject To
      c1: x + y <= 4
      c2: 2 x + y <= 5
    Bounds
      x >= 0
      y >= 0
    End
    """
    m = feasible.Model.from_lp(lp_text)
    res = m.solve()
    assert res.is_optimal
    assert res.objective == pytest.approx(9.0, abs=1e-9)

    mps = m.to_mps()
    m2 = feasible.Model.from_mps(mps)
    res2 = m2.solve()
    assert res2.is_optimal
    assert res2.objective == pytest.approx(9.0, abs=1e-9)


def test_solve_lp_and_csc():
    res = feasible.solve_lp(
        c=[-10.0, -6.0, -4.0],
        A_ub=[[1.0, 1.0, 1.0], [10.0, 4.0, 5.0], [2.0, 2.0, 6.0]],
        b_ub=[100.0, 600.0, 300.0],
        bounds=(0.0, None),
    )
    assert res.is_optimal
    assert res.objective == pytest.approx(-2200.0 / 3.0, rel=1e-9)


def test_scipy_sparse_if_installed():
    np = pytest.importorskip("numpy")
    sp = pytest.importorskip("scipy.sparse")
    A = sp.csc_matrix([[1.0, 1.0, 1.0], [10.0, 4.0, 5.0], [2.0, 2.0, 6.0]])
    c = np.array([10.0, 6.0, 4.0])
    m = feasible.Model.from_scipy(
        "maximize",
        c,
        A,
        row_lb=[-math.inf, -math.inf, -math.inf],
        row_ub=[100.0, 600.0, 300.0],
    )
    res = m.solve()
    assert res.is_optimal
    assert res.objective == pytest.approx(2200.0 / 3.0, rel=1e-9)

    # 2x2 ndarray bounds in solve_lp and bool guard on constraints
    res2 = feasible.solve_lp(
        c=[-3.0, -2.0],
        A_ub=np.array([[1.0, 1.0], [2.0, 1.0]]),
        b_ub=np.array([4.0, 5.0]),
        bounds=np.array([[0.0, 10.0], [0.0, 10.0]]),
    )
    assert res2.is_optimal
    assert res2.objective == pytest.approx(-9.0, abs=1e-9)

    m2 = feasible.Model("minimize")
    x = m2.add_var(lb=0.0, obj=1.0)
    with pytest.raises(TypeError):
        bool(x <= 1.0)


def test_convex_qp_and_scipy_hessian():
    # min 0.5*(x^2 + y^2) s.t. x + y = 2  =>  x = y = 1, obj = 1
    m = feasible.Model("minimize")
    x = m.add_var(lb=-math.inf, ub=math.inf, obj=0.0)
    y = m.add_var(lb=-math.inf, ub=math.inf, obj=0.0)
    m.add_quad_term(x, x, 0.5)
    m.add_quad_term(y, y, 0.5)
    m.add_constr(x + y == 2.0)
    assert m.has_quadratic
    res = m.solve()
    assert res.is_optimal
    assert res.objective == pytest.approx(1.0, abs=1e-6)
    assert res.value(x.index) == pytest.approx(1.0, abs=1e-6)
    assert res.value(y.index) == pytest.approx(1.0, abs=1e-6)

    # Non-convex QP rejected cleanly
    nc = feasible.Model("minimize")
    u = nc.add_var(lb=0.0, ub=5.0)
    v = nc.add_var(lb=0.0, ub=5.0)
    nc.add_hessian_entry(u, u, 1.0)
    nc.add_hessian_entry(v, v, 1.0)
    nc.add_hessian_entry(u, v, 2.0)
    with pytest.raises(RuntimeError):
        nc.solve()

    # SciPy sparse Hessian Q
    sp = pytest.importorskip("scipy.sparse")
    Q = sp.csc_matrix([[2.0, 1.0], [1.0, 4.0]])
    A = sp.csc_matrix([[1.0, 1.0]])
    mq = feasible.Model.from_scipy(
        "minimize",
        c=[-4.0, -2.0],
        A=A,
        row_lb=[1.0],
        row_ub=[4.0],
        lb=[0.0, 0.0],
        ub=[10.0, 10.0],
        Q=Q,
    )
    res_q = mq.solve()
    assert res_q.is_optimal
    assert res_q.objective < 0.0


def test_handle_accessors_and_validation():
    m = feasible.Model("maximize")
    x = m.add_var(lb=0.0, obj=5.0)
    y = m.add_var(lb=0.0, obj=4.0)
    c1 = m.add_constr(6.0 * x + 4.0 * y <= 24.0)
    c2 = m.add_constr(x + 2.0 * y <= 6.0)
    res = m.solve()
    assert res.is_optimal
    assert res.value(x) == pytest.approx(3.0, abs=1e-7)
    assert res.value(y) == pytest.approx(1.5, abs=1e-7)
    assert res.dual(c1) is not None
    assert res.dual(c2) is not None
    assert res.reduced_cost(x) == pytest.approx(0.0, abs=1e-7)

    with pytest.raises(ValueError):
        m.solve(time_limit=1e30)
    with pytest.raises(ValueError):
        m.solve(objective_cutoff=float("nan"))
    with pytest.raises(ValueError):
        feasible.solve_lp([1.0, 2.0], A_ub=[[1.0, 2.0, 3.0]], b_ub=[5.0])


def test_hashable_handles_real_numbers_and_zero_constr_mip():
    from fractions import Fraction

    m = feasible.Model("minimize")
    x = m.add_bin_var(obj=2.0, name="x")
    y = m.add_bin_var(obj=-3.0, name="y")
    # Var/Constr handles are hashable (usable as dict keys and set members)
    weights = {x: Fraction(1, 2), y: Fraction(3, 2)}
    expr = feasible.quicksum(w * v for v, w in weights.items())
    assert len(set(weights.keys())) == 2
    assert expr is not None

    # 0-constraint MIP returns None for duals and reduced_costs (not [])
    res = m.solve()
    assert res.is_optimal
    assert res.objective == pytest.approx(-3.0, abs=1e-9)
    assert res.duals is None
    assert res.reduced_costs is None

    # Invalid mip_start length raises ValueError
    with pytest.raises(ValueError):
        m.solve(mip_start=[0.0])


def test_scipy_triangular_and_asymmetric_hessian():
    sp = pytest.importorskip("scipy.sparse")
    A = sp.csc_matrix([[1.0, 1.0]])
    Q_sym = sp.csc_matrix([[2.0, 1.0], [1.0, 4.0]])
    Q_tril = sp.tril(Q_sym, format="csc")

    m_sym = feasible.Model.from_scipy("minimize", [-4.0, -2.0], A, [1.0], [4.0], [0.0, 0.0], [10.0, 10.0], Q=Q_sym)
    m_tril = feasible.Model.from_scipy("minimize", [-4.0, -2.0], A, [1.0], [4.0], [0.0, 0.0], [10.0, 10.0], Q=Q_tril)
    assert m_tril.solve().objective == pytest.approx(m_sym.solve().objective, abs=1e-6)

    Q_asym = sp.csc_matrix([[2.0, 1.0], [3.0, 4.0]])
    with pytest.raises(ValueError):
        feasible.Model.from_scipy("minimize", [-4.0, -2.0], A, [1.0], [4.0], [0.0, 0.0], [10.0, 10.0], Q=Q_asym)


def test_indicators_sos_qcp_socp():
    # 1. Big-M-free indicator on an unbounded continuous variable:
    #    min x + 10*(1 - z)  s.t.  z == 1 => x >= 7,  x >= 0,  z in {0, 1}  => z=1, x=7, obj=7
    m_ind = feasible.Model("minimize")
    x = m_ind.add_var(lb=0.0, ub=math.inf, obj=1.0, name="x")
    z = m_ind.add_bin_var(obj=-10.0, name="z")
    m_ind.set_obj_offset(10.0)
    m_ind.add_indicator(z, 1, x >= 7.0)
    assert m_ind.num_indicators == 1
    r_ind = m_ind.solve()
    assert r_ind.is_optimal
    assert r_ind.objective == pytest.approx(7.0, abs=1e-6)
    assert r_ind.value(x) == pytest.approx(7.0, abs=1e-6)

    # 2. SOS1: max 3*x0 + 5*x1 + 4*x2  s.t.  x0+x1+x2 <= 2, 0 <= x_i <= 2, SOS1(x0, x1, x2) => obj=10
    m_sos = feasible.Model("maximize")
    v0 = m_sos.add_var(lb=0.0, ub=2.0, obj=3.0)
    v1 = m_sos.add_var(lb=0.0, ub=2.0, obj=5.0)
    v2 = m_sos.add_var(lb=0.0, ub=2.0, obj=4.0)
    m_sos.add_constr(v0 + v1 + v2 <= 2.0)
    m_sos.add_sos1([v0, v1, v2])
    assert m_sos.num_sos == 1
    r_sos = m_sos.solve()
    assert r_sos.is_optimal
    assert r_sos.objective == pytest.approx(10.0, abs=1e-6)

    # 3. Convex QCP: max x + y  s.t.  x^2 + y^2 <= 2, x, y >= 0  => x = y = 1, obj = 2
    m_qcp = feasible.Model("maximize")
    qx = m_qcp.add_var(lb=0.0, obj=1.0)
    qy = m_qcp.add_var(lb=0.0, obj=1.0)
    m_qcp.add_quad_constr([(qx, qx, 1.0), (qy, qy, 1.0)], ub=2.0)
    assert m_qcp.num_quad_constrs == 1
    r_qcp = m_qcp.solve()
    assert r_qcp.is_optimal
    assert r_qcp.objective == pytest.approx(2.0, abs=1e-4)

    # 4. SOCP: min t  s.t.  ||(x, y)||_2 <= t, x >= 3, y >= 4  => t = 5
    m_soc = feasible.Model("minimize")
    sx = m_soc.add_var(lb=3.0, obj=0.0)
    sy = m_soc.add_var(lb=4.0, obj=0.0)
    st = m_soc.add_var(lb=0.0, obj=1.0)
    m_soc.add_soc_constr([sx, sy], st)
    r_soc = m_soc.solve()
    assert r_soc.is_optimal
    assert r_soc.objective == pytest.approx(5.0, abs=1e-4)


def test_sensitivity_pool_exact_and_vipr():
    from fractions import Fraction

    # 1. LP basis sensitivity: max 3x + 2y  s.t.  x + y <= 4, 2x + y <= 6, x, y >= 0
    m = feasible.Model("maximize")
    x = m.add_var(lb=0.0, obj=3.0, name="x")
    y = m.add_var(lb=0.0, obj=2.0, name="y")
    c1 = m.add_constr(x + y <= 4.0, name="c1")
    c2 = m.add_constr(2.0 * x + y <= 6.0, name="c2")
    res = m.solve(presolve=False)
    sens = m.sensitivity(res)
    assert sens.var_obj_range(x) == pytest.approx((2.0, 4.0), abs=1e-6)
    assert sens.constr_rhs_range(c1) == pytest.approx((3.0, 6.0), abs=1e-6)
    assert sens.constr_rhs_range(c2) == pytest.approx((4.0, 8.0), abs=1e-6)

    # 2. MIP solution pool: all 3 binary solutions to x + y <= 1
    mp = feasible.Model("maximize")
    b0 = mp.add_bin_var(obj=1.0)
    b1 = mp.add_bin_var(obj=1.0)
    mp.add_constr(b0 + b1 <= 1.0)
    rp = mp.solve(pool_limit=4)
    assert rp.is_optimal
    assert rp.pool is not None and len(rp.pool) == 3

    # 3. Exact rational LP & exact MIP
    me = feasible.Model("maximize")
    ex = me.add_var(lb=0.0, obj=1.0)
    me.add_constr(3.0 * ex <= 1.0)
    re = me.solve_exact()
    assert re.is_optimal
    assert Fraction(re.objective_exact) == Fraction(1, 3)
    assert Fraction(re.value_exact(ex)) == Fraction(1, 3)

    mm = feasible.Model("maximize")
    x_int = mm.add_int_var(lb=0.0, ub=10.0, obj=3.0, name="x_int")
    y_int = mm.add_int_var(lb=0.0, ub=10.0, obj=2.0, name="y_int")
    mm.add_constr(2.0 * x_int + 3.0 * y_int <= 7.0, name="cap")
    rm = mm.solve_exact()
    assert rm.is_optimal
    assert Fraction(rm.objective_exact) == Fraction(9, 1)

    # 4. VIPR certificate emission + pure-Rust verification
    cert_res, vipr_text = mm.write_certificate()
    assert cert_res.is_optimal
    assert vipr_text is not None and "VER " in vipr_text
    ver = feasible.verify_vipr(vipr_text)
    assert not ver.infeasible
    assert ver.derivations > 0
    assert Fraction(ver.best_objective) == Fraction(9, 1)


