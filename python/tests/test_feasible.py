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
