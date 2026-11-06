# feasible for PuLP

`feasible_pulp.py` lets [PuLP](https://coin-or.github.io/pulp/) use the `feasible` solver:

```python
from feasible_pulp import FEASIBLE
prob.solve(FEASIBLE(timeLimit=60))
```

Copy the file next to your code; it needs only PuLP and the `feasible` command on the `PATH`. See `example.py`, and the [Python chapter](../../book/src/python.md) of the book for the options.

To run PuLP's solver test suite against it:

```sh
python -c "
import unittest, pulp.tests.test_pulp as t
from feasible_pulp import FEASIBLE
class FeasibleTest(t.BaseSolverTest.PuLPTest):
    solveInst = FEASIBLE
unittest.TextTestRunner().run(unittest.TestLoader().loadTestsFromTestCase(FeasibleTest))
"
```

(77 of 80 pass; the others test PuLP's built-in solver registry, or expect the error that a model with two variables of the same name gives, in the form only built-in solvers produce.)
