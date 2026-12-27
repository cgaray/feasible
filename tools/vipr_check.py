#!/usr/bin/env python3
"""Independent checker for VIPR 1.0 certificates of MILP results.

    python3 tools/vipr_check.py CERTIFICATE.vipr

Implements the certificate format of Cheung, Gleixner and Steffy,
"Verifying Integer Programming Results" (IPCO 2017; specification
cert_spec_v1_0.md of the VIPR project) in exact rational arithmetic, with no
code shared with the solver that wrote the certificate. Checks:

- every listed solution satisfies all constraints and integrality exactly,
  and the best one attains the claimed objective bound;
- every derived constraint follows from its reason (asm, lin, rnd, uns,
  sol) with the stated assumption sets;
- the last derived constraint proves the claim (infeasibility: an absurdity
  `0 >= beta > 0`; range: OBJ >= lb, or OBJ <= ub when maximizing) with no
  assumptions left.

Exit status 0 if the certificate is valid, 1 otherwise.
"""

import sys
from fractions import Fraction


class Invalid(Exception):
    pass


# The largest power of ten accepted in a decimal token, as in src/exact/vipr_check.rs.
# Fraction would otherwise build 10**exponent for any exponent in the file.
MAX_POW10 = 1_000_000


def rat(tok):
    if tok.lower() in ("inf", "+inf", "-inf", "nan", "+nan", "-nan"):
        raise Invalid(f"non-finite rational {tok}")
    try:
        mantissa, e, exponent = tok.lower().partition("e")
        if e:
            places = len(mantissa.partition(".")[2])
            if abs(int(exponent) - places) > MAX_POW10:
                raise Invalid(f"exponent out of range in {tok}")
        return Fraction(tok)
    except (ValueError, ZeroDivisionError) as e:
        raise Invalid(f"invalid rational {tok}") from e


def rtp_bound(tok):
    if tok in ("inf", "+inf"):
        return float("inf")
    if tok == "-inf":
        return float("-inf")
    return rat(tok)


class Tokens:
    """Whitespace-separated tokens, read lazily (certificates can be large);
    lines starting with % are comments."""

    def __init__(self, lines):
        self.gen = (t for line in lines if not line.lstrip().startswith("%") for t in line.split())

    def next(self):
        t = next(self.gen, None)
        if t is None:
            raise Invalid("unexpected end of certificate")
        return t

    def int(self):
        return int(self.next())

    def expect(self, word):
        t = self.next()
        if t != word:
            raise Invalid(f"expected {word}, found {t}")


# A constraint: (sense in 'E','L','G', rhs Fraction, coefs dict idx->Fraction)
def read_constraint(tk, obj, n):
    name = tk.next()
    sense = tk.next()
    if sense not in ("E", "L", "G"):
        raise Invalid(f"{name}: bad sense {sense}")
    rhs = rat(tk.next())
    t = tk.next()
    if t == "OBJ":
        coefs = dict(obj)
    else:
        coefs = {}
        for _ in range(int(t)):
            i = tk.int()
            if not (0 <= i < n):
                raise Invalid(f"{name}: variable index {i} out of range 0..{n}")
            c = rat(tk.next())
            if c != 0:
                coefs[i] = coefs.get(i, 0) + c
        coefs = {i: c for i, c in coefs.items() if c != 0}
    return name, sense, rhs, coefs


def is_absurd(sense, rhs, coefs):
    """0 >= rhs > 0, 0 <= rhs < 0, or 0 = rhs != 0."""
    if coefs:
        return False
    return (sense == "G" and rhs > 0) or (sense == "L" and rhs < 0) or (sense == "E" and rhs != 0)


def dominates(c1, c2):
    """Constraint c1 = (sense, rhs, coefs) implies c2 (same left-hand side,
    rhs at least as strong), or c1 is an absurdity."""
    s1, b1, a1 = c1
    s2, b2, a2 = c2
    if is_absurd(s1, b1, a1):
        return True
    if a1 != a2:
        return False
    if s2 == "G":
        return s1 in ("G", "E") and b1 >= b2
    if s2 == "L":
        return s1 in ("L", "E") and b1 <= b2
    return s1 == "E" and b1 == b2


def combine(cons, pairs):
    """Linear combination sum lambda_i C_i with the VIPR sign rule; returns
    (sense, rhs, coefs)."""
    coefs = {}
    rhs = Fraction(0)
    signs = set()
    for i, lam in pairs:
        if lam == 0:
            continue
        sense, b, a, _ = cons[i]
        s = {"G": 1, "L": -1, "E": 0}[sense]
        if s != 0:
            signs.add(1 if lam * s > 0 else -1)
        for j, c in a.items():
            coefs[j] = coefs.get(j, 0) + lam * c
        rhs += lam * b
    if len(signs) > 1:
        raise Invalid("multipliers violate the sign rule (mixed directions)")
    coefs = {j: c for j, c in coefs.items() if c != 0}
    sense = "E" if not signs else ("G" if 1 in signs else "L")
    return sense, rhs, coefs


def check(lines):
    tk = Tokens(lines)
    tk.expect("VER")
    ver = tk.next()
    if not ver.startswith("1."):
        raise Invalid(f"unsupported version {ver}")
    tk.expect("VAR")
    n = tk.int()
    if n < 0:
        raise Invalid(f"negative variable count {n}")
    names = [tk.next() for _ in range(n)]
    tk.expect("INT")
    ints = set()
    for _ in range(tk.int()):
        i = tk.int()
        if not (0 <= i < n):
            raise Invalid(f"INT variable index {i} out of range 0..{n}")
        ints.add(i)
    tk.expect("OBJ")
    sense = tk.next()
    if sense not in ("min", "max"):
        raise Invalid(f"bad objective sense {sense}")
    obj = {}
    for _ in range(tk.int()):
        i = tk.int()
        if not (0 <= i < n):
            raise Invalid(f"OBJ variable index {i} out of range 0..{n}")
        c = rat(tk.next())
        if c != 0:
            obj[i] = obj.get(i, 0) + c
    tk.expect("CON")
    m = tk.int()
    tk.int()  # number of bound constraints (informative)
    # constraint list entries: (sense, rhs, coefs, assumptions)
    cons = []
    for _ in range(m):
        _, s, b, a = read_constraint(tk, obj, n)
        cons.append((s, b, a, frozenset()))
    tk.expect("RTP")
    kind = tk.next()
    if kind == "infeas":
        claim = ("infeas",)
    elif kind == "range":
        lb = rtp_bound(tk.next())
        ub = rtp_bound(tk.next())
        if lb == float("inf") or ub == float("-inf") or lb > ub:
            raise Invalid(f"invalid RTP range {lb} {ub}")
        claim = ("range", lb, ub)
    else:
        raise Invalid(f"bad RTP {kind}")
    tk.expect("SOL")
    sols = []
    for _ in range(tk.int()):
        tk.next()  # name
        x = {}
        for _ in range(tk.int()):
            i = tk.int()
            if not (0 <= i < n):
                raise Invalid(f"SOL variable index {i} out of range 0..{n}")
            x[i] = rat(tk.next())
        sols.append(x)

    # solutions: feasibility, integrality, objective
    def objval(x):
        return sum(c * x.get(j, 0) for j, c in obj.items())

    best = None
    for x in sols:
        for j in ints:
            if x.get(j, 0).denominator != 1:
                raise Invalid(f"solution: {names[j]} = {x.get(j, 0)} is not integral")
        for k, (s, b, a, _) in enumerate(cons):
            act = sum(c * x.get(j, 0) for j, c in a.items())
            if (s == "E" and act != b) or (s == "L" and act > b) or (s == "G" and act < b):
                raise Invalid(f"solution violates constraint {k}")
        v = objval(x)
        if best is None or (v < best if sense == "min" else v > best):
            best = v
    if claim[0] == "infeas" and sols:
        raise Invalid("infeasibility claimed but solutions are listed")
    if claim[0] == "range":
        lb, ub = claim[1], claim[2]
        bound = ub if sense == "min" else lb
        if bound not in (float("inf"), float("-inf")):
            if best is None:
                raise Invalid("a finite primal bound needs a solution")
            if (sense == "min" and best > bound) or (sense == "max" and best < bound):
                raise Invalid(f"best solution {best} does not attain the claimed bound {bound}")

    tk.expect("DER")
    d = tk.int()
    # derived constraints are dropped after their last use (as stated by
    # the certificate; a later reference to a dropped one is an error)
    drop_at = {}
    for k in range(d):
        idx = m + k
        name, s, b, a = read_constraint(tk, obj, n)
        stated = (s, b, a)
        tk.expect("{")
        reason = tk.next()
        if reason == "asm":
            asm = frozenset([idx])
        elif reason in ("lin", "rnd"):
            p = tk.int()
            pairs = []
            used = set()
            for _ in range(p):
                i = tk.int()
                lam = rat(tk.next())
                if i < 0 or i >= idx or i in used:
                    raise Invalid(f"{name}: bad reference {i}")
                if cons[i] is None:
                    raise Invalid(f"{name}: reference {i} was already discarded")
                used.add(i)
                pairs.append((i, lam))
            cs, cb, ca = combine(cons, pairs)
            asm = frozenset().union(*(cons[i][3] for i, _ in pairs)) if pairs else frozenset()
            if reason == "rnd":
                if cs == "E":
                    raise Invalid(f"{name}: rnd of an equality")
                for j, c in ca.items():
                    if j not in ints or c.denominator != 1:
                        raise Invalid(f"{name}: rnd needs integer coefficients on integer variables")
                cb = Fraction(-((-cb.numerator) // cb.denominator)) if cs == "G" else Fraction(cb.numerator // cb.denominator)
            if not dominates((cs, cb, ca), stated):
                raise Invalid(f"{name}: the combination does not imply the stated constraint")
        elif reason == "uns":
            i1, l1, i2, l2 = tk.int(), tk.int(), tk.int(), tk.int()
            for i in (i1, l1, i2, l2):
                if i < 0 or i >= idx or cons[i] is None:
                    raise Invalid(f"{name}: bad reference {i}")
            for i in (i1, i2):
                if not dominates(cons[i][:3], stated):
                    raise Invalid(f"{name}: constraint {i} does not imply the stated one")
            # l1, l2: a x <= beta and a x >= beta + 1 with integer data
            (s1, b1, a1, _), (s2, b2, a2, _) = cons[l1], cons[l2]
            if s1 == "G" and s2 == "L":
                (s1, b1, a1), (s2, b2, a2) = (s2, b2, a2), (s1, b1, a1)
            if not (s1 == "L" and s2 == "G" and a1 == a2 and b1.denominator == 1 and b2 == b1 + 1):
                raise Invalid(f"{name}: {l1} and {l2} are not a disjunction a x <= b | a x >= b + 1")
            for j, c in a1.items():
                if j not in ints or c.denominator != 1:
                    raise Invalid(f"{name}: disjunction on non-integer data")
            asm = (cons[i1][3] - {l1}) | (cons[i2][3] - {l2})
        elif reason == "sol":
            # OBJ <= (min) / >= (max) the value of a listed solution
            if a != obj or best is None:
                raise Invalid(f"{name}: sol needs an objective constraint and a solution")
            if not ((sense == "min" and s == "L" and b >= best) or (sense == "max" and s == "G" and b <= best)):
                raise Invalid(f"{name}: not implied by the solutions")
            asm = frozenset()
        else:
            raise Invalid(f"{name}: unknown reason {reason}")
        tk.expect("}")
        last = tk.int()
        cons.append((s, b, a, asm))
        if k < d - 1:
            if last < 0:
                cons[idx] = None
            elif last <= idx:
                raise Invalid(f"{name}: last use {last} precedes the constraint")
            else:
                drop_at.setdefault(last, []).append(idx)
        for i in drop_at.pop(idx, ()):
            cons[i] = None

    need_proof = (
        claim[0] == "infeas"
        or (sense == "min" and claim[1] != float("-inf"))
        or (sense == "max" and claim[2] != float("inf"))
    )
    if need_proof:
        if d == 0:
            raise Invalid("no derivations")
        if cons[-1] is None:
            raise Invalid("the final constraint was dropped")
        s, b, a, asm = cons[-1]
        if asm:
            raise Invalid(f"the final constraint still depends on assumptions {sorted(asm)}")
        if claim[0] == "infeas":
            if not is_absurd(s, b, a):
                raise Invalid("the final constraint is not an absurdity")
        else:
            lb, ub = claim[1], claim[2]
            if sense == "min" and lb != float("-inf") and not dominates((s, b, a), ("G", lb, obj)):
                raise Invalid("the final constraint does not prove OBJ >= lb")
            if sense == "max" and ub != float("inf") and not dominates((s, b, a), ("L", ub, obj)):
                raise Invalid("the final constraint does not prove OBJ <= ub")
    return claim, best, d


def main():
    if len(sys.argv) != 2:
        print(__doc__.strip().splitlines()[2])
        return 2
    try:
        with open(sys.argv[1]) as f:
            claim, best, d = check(f)
    except (Invalid, ValueError, ZeroDivisionError) as e:
        print(f"INVALID: {e}")
        return 1
    if claim[0] == "infeas":
        print(f"VALID: infeasible ({d} derivations)")
    else:
        print(f"VALID: objective in [{claim[1]}, {claim[2]}], best solution {best} ({d} derivations)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
