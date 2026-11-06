"""A small production-planning MIP in PuLP, solved with feasible.

    python example.py            (with `feasible` on the PATH)
"""

import pulp

from feasible_pulp import FEASIBLE

# Produce three products on two machines over a week; each product that is
# made at all needs a setup (a fixed cost); demand must be met, late units
# are allowed but penalized.
products = ["bolts", "nuts", "washers"]
profit = {"bolts": 12, "nuts": 9, "washers": 4}
setup = {"bolts": 300, "nuts": 200, "washers": 100}
demand = {"bolts": 60, "nuts": 80, "washers": 120}
hours = {("bolts", "A"): 0.5, ("bolts", "B"): 0.8, ("nuts", "A"): 0.4, ("nuts", "B"): 0.3, ("washers", "A"): 0.1, ("washers", "B"): 0.2}
capacity = {"A": 40, "B": 35}

prob = pulp.LpProblem("production", pulp.LpMaximize)
make = pulp.LpVariable.dicts("make", hours.keys(), lowBound=0, cat="Integer")
used = pulp.LpVariable.dicts("used", products, cat="Binary")
late = pulp.LpVariable.dicts("late", products, lowBound=0)

prob += pulp.lpSum(profit[p] * make[p, m] for p, m in hours) - pulp.lpSum(setup[p] * used[p] for p in products) - 5 * pulp.lpSum(late.values())
for m in capacity:
    prob += pulp.lpSum(hours[p, mm] * make[p, mm] for p, mm in hours if mm == m) <= capacity[m], f"hours_{m}"
for p in products:
    made = pulp.lpSum(make[p, m] for m in capacity)
    prob += made + late[p] >= demand[p], f"demand_{p}"
    prob += made <= 200 * used[p], f"setup_{p}"

prob.solve(FEASIBLE(msg=False, timeLimit=10))
print(pulp.LpStatus[prob.status], pulp.value(prob.objective))
for (p, m), v in make.items():
    if v.value():
        print(f"  {p:8} on {m}: {v.value():g}")
