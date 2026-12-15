#!/usr/bin/env python3
"""Download the benchmark instances into bench/data/ and (re)write bench/instances.csv.

Usage (from the repo root):
    python3 -I bench/fetch.py              # fetch everything (all sets)
    python3 -I bench/fetch.py --lp         # Netlib LP only            (run.py --set lp)
    python3 -I bench/fetch.py --lp-large   # Kennington + MIPLIB LP relaxations (--set lp-large)
    python3 -I bench/fetch.py --lp-infeasible  # Netlib infeasible LPs  (--set lp-infeasible)
    python3 -I bench/fetch.py --qp         # Maros-Meszaros convex QPs (--set qp)
    python3 -I bench/fetch.py --qp-large   # Large Maros-Meszaros QPs  (--set qp-large)
    python3 -I bench/fetch.py --mip        # MIPLIB subset only        (--set mip)
    python3 -I bench/fetch.py --mip-holdout  # held-out MIPLIB sample (--set mip-holdout)
    python3 -I bench/fetch.py --force      # re-download even if present
    python3 -I bench/fetch.py --update-checksums   # rewrite bench/sha256sums.txt

Sources
  * Netlib LP:  https://www.netlib.org/lp/data/<name>   (compressed "emps" format)
                https://www.netlib.org/lp/data/readme   (optimal values)
    The emps files are decoded by the pure-Python decoder below, which is a
    line-by-line transliteration of netlib's emps.c (read only as a format
    reference; nothing downloaded is compiled or executed).  It verifies the
    per-line checksums embedded in the files and produces exactly the text
    `emps -b` would (blanks inside names replaced by '_'), so the output is
    valid as both fixed and free MPS.
  * Netlib infeasible LPs: https://www.netlib.org/lp/infeas/<name>
                 (emps files, decoded the same way; the 29 programs J. W. Chinneck
                 collected, all infeasible, so known_opt is "infeasible").  Named
                 <name>-infeas, since GREENBEA here is the original infeasible
                 version of Netlib's GREENBEA.
  * Kennington LPs: https://www.netlib.org/lp/data/kennington/<name>.gz
                 (gzipped emps files, decoded the same way; optima from the
                 readme there, computed by ALPO, 8 significant digits)
  * MIPLIB 2017: https://miplib.zib.de/WebData/instances/<name>.mps.gz
                 https://miplib.zib.de/downloads/miplib2017-v31.solu (optima)
  * LP relaxations of larger MIPLIB 2017 benchmark instances: the .mps.gz is
    rewritten with integrality dropped (MARKER lines removed; BV -> [0,1],
    UI/LI -> UP/LO).  There are no published optima for these, so the
    reference values below were computed with HiGHS 1.15.1 (IPM+crossover and
    dual simplex agreeing to <= 1e-9 relative); opt_source says so.

instances.csv has a "group" column: netlib | netlib-infeas | kennington | miplib-relax |
miplib | miplib-holdout.
run.py maps netlib -> --set lp, kennington + miplib-relax -> --set lp-large,
netlib-infeas -> --set lp-infeasible.

Downloaded files are treated as untrusted data: they only live under
bench/data/ and are only ever parsed, never executed.

Python 3 stdlib only.
"""

import argparse
import csv
import gzip
import hashlib
import http.client
import os
import re
import sys
import time
import urllib.request

BENCH = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BENCH, "data")
INSTANCES_CSV = os.path.join(BENCH, "instances.csv")
CHECKSUMS = os.path.join(BENCH, "sha256sums.txt")

NETLIB_BASE = "https://www.netlib.org/lp/data/"
KENNINGTON_BASE = "https://www.netlib.org/lp/data/kennington/"
NETLIB_INFEAS_BASE = "https://www.netlib.org/lp/infeas/"
MIPLIB_BASE = "https://miplib.zib.de/WebData/instances/"
MIPLIB_SOLU = "https://miplib.zib.de/downloads/miplib2017-v31.solu"
MAROS_MESZAROS_BASE = "https://raw.githubusercontent.com/ralna/maros-meszaros/master/"

# Every problem file in netlib lp/data.  Not included: qap8/12/15, stocfor3 and
# truss, which netlib only distributes as generator source code, and the
# separate "kennington" directory.
NETLIB_PROBLEMS = """
25fv47 80bau3b adlittle afiro agg agg2 agg3 bandm beaconfd blend bnl1 bnl2
boeing1 boeing2 bore3d brandy capri cycle czprob d2q06c d6cube degen2 degen3
dfl001 e226 etamacro fffff800 finnis fit1d fit1p fit2d fit2p forplan ganges
gfrd-pnc greenbea greenbeb grow15 grow22 grow7 israel kb2 lotfi maros
maros-r7 modszk1 nesm perold pilot pilot.ja pilot.we pilot4 pilot87 pilotnov
recipe sc105 sc205 sc50a sc50b scagr25 scagr7 scfxm1 scfxm2 scfxm3 scorpion
scrs8 scsd1 scsd6 scsd8 sctap1 sctap2 sctap3 seba share1b share2b shell
ship04l ship04s ship08l ship08s ship12l ship12s sierra stair standata
standgub standmps stocfor1 stocfor2 tuff vtp.base wood1p woodw
""".split()

# Corrections to the netlib readme values where MINOS 5.3 (the only value the
# readme gives) is off by more than ~1e-7 relative.  Values are the exact
# optima from T. Koch, "The final NETLIB-LP results", Oper. Res. Letters 32
# (2004) 138-142, rounded to 11 significant digits; GLPK 5.0 and HiGHS 1.15
# both reproduce them to ~1e-12.
NETLIB_OVERRIDES = {
    "D2Q06C": 1.2278421081e+05,    # readme (MINOS) 1.2278423615E+05
    "FINNIS": 1.7279106559e+05,    # readme (MINOS) 1.7279096547E+05
    "PILOT87": 3.0171034733e+02,   # readme (MINOS) 3.0171072827E+02 (rel err 1.3e-6)
}

# All 16 problems in netlib lp/data/kennington.
NETLIB_INFEAS_PROBLEMS = """
bgdbg1 bgetam bgindy bgprtr box1 ceria3d chemcom cplex1 cplex2 ex72a ex73a
forest6 galenet gosh gran greenbea itest2 itest6 klein1 klein2 klein3 mondou2
pang pilot4i qual reactor refinery vol1 woodinfe
""".split()

KENNINGTON_PROBLEMS = """
cre-a cre-b cre-c cre-d ken-07 ken-11 ken-13 ken-18
osa-07 osa-14 osa-30 osa-60 pds-02 pds-06 pds-10 pds-20
""".split()

# MIPLIB 2017 benchmark instances whose LP relaxation is used as a larger LP
# test (instance name "<name>-relax").  Value = reference LP optimum computed
# with HiGHS 1.15.1 on the relaxed file (see module docstring).
MIPLIB_RELAX_REF = {
    "nw04": 16310.6666667,
    "rail507": 172.145566677,
    "atlanta-ip": 81.2431988375,
    "map10": -602.176180619,
    "ex9": 81.0,
    "dano3_3": 576.231620275,
    "neos-5049753-cuanza": 464.0,
    "neos-631710": 188.25,
    "triptim1": 22.8680875,
    "irish-electricity": 2546254.56332,
    "ex10": 100.0,
    "s250r10": -0.172677041906,
    "buildingenergy": 33246.2150589,
}
RELAX_REF_SOURCE = "highs-1.15.1-lp(ipm+simplex agree)"

# MIPLIB 2017 subset: instances tagged "easy" with a proven optimum (=opt= in
# the solu file), small (<= ~60k nonzeros), and solved by HiGHS 1.15 in well
# under 60 s on one machine (screened 2026-11).  Mix of classic MIPLIB 3/2003
# models and members of the MIPLIB 2017 benchmark set.
MIPLIB_INSTANCES = """
flugpl gr4x6 gt2 khb05250 fiber dcmulti p0201 blend2 sp150x300d misc07
pg neos-911970 neos17 enlight_hard rout aflow30a n5-3 beasleyC3 binkar10_1
air05
""".split()

# Held-out MIP set: never used for tuning or for screening by any solver.
# Selection rule, fixed before any results were seen (2026-11-04): from the
# 240 instances of the MIPLIB 2017 benchmark set (benchmark-v2.test), drop
# MIPLIB_INSTANCES and the MIPLIB_RELAX_REF sources, shuffle the remaining
# 218 names (sorted) with random.Random(2026).shuffle, and take the first 30
# whose .mps.gz is at most 4 MB (two larger ones were skipped). Many are hard:
# expect neither solver to finish all of them in a short time limit.
MIPLIB_HOLDOUT = """
markshare2 markshare_4_0 rocI-4-11 neos-4532248-waihi academictimetablesmall
unitcal_7 mzzv42z sing44 blp-ar98 csched007 sp98ar eil33-2 rmatr100-p10
neos-4763324-toguru satellites2-40 fhnw-binpack4-48 swath3 gen-ip054
neos859080 momentum1 cbs-cta gen-ip002 fast0507 neos-3046615-murg
neos-5107597-kakapo sorrell3 cod105 bnatt500 radiationm18-12-05
neos-3381206-awhea
""".split()

# Maros-Meszaros convex QP subset (55 classic small-to-medium instances from
# ralna/maros-meszaros, spanning HS, CVXQP, DUAL/PRIMAL, Brunel/Netlib-QP,
# and structured optimal-control/PDE families).  Reference optima are
# cross-verified against HiGHS 1.16.0 (48/55 agree to <= 1e-6) and exact KKT
# optimality (primal/dual feasibility + zero duality gap) on the remaining 7
# where HiGHS hits TL/error/MPS-parse-warning/early-ASM.
MAROS_MESZAROS_REF = {
    "HS21": -99.96,
    "HS35": 0.11111111111,
    "HS35MOD": 0.25,
    "HS51": 0.0,
    "HS52": 5.3266475645,
    "HS53": 4.0930232558,
    "HS76": -4.6818181818,
    "HS118": 664.82045,
    "HS268": 0.0,
    "GENHS28": 0.92717369377,
    "LOTSCHD": 2398.4158914,
    "TAME": 0.0,
    "ZECEVIC2": -4.125,
    "QPTEST": 4.371875,
    "CVXQP1_S": 11590.718119,
    "CVXQP2_S": 8120.9404773,
    "CVXQP3_S": 11943.432202,
    "CVXQP1_M": 1087511.5673,
    "CVXQP2_M": 820155.43102,
    "CVXQP3_M": 1362828.7416,
    "DUAL1": 0.035012965733,
    "DUAL2": 0.033733676123,
    "DUAL3": 0.13575583687,
    "DUAL4": 0.7460908418,
    "DUALC1": 6155.2508295,
    "DUALC2": 3551.3076927,
    "DUALC5": 427.23232678,
    "DUALC8": 18309.358833,
    "PRIMAL1": -0.035012965733,
    "PRIMAL2": -0.033733676123,
    "PRIMALC1": -6155.2508295,
    "PRIMALC2": -3551.3076927,
    "QAFIRO": -1.5907817939,
    "QADLITTL": 480318.85854,
    "QBEACONF": 164712.06015,
    "QBRANDY": 28375.114857,
    "QE226": 212.65343287,
    "QISRAEL": 25347837.79,
    "QPCBLEND": -0.0078425430742,
    "QPCBOEI1": 11503914.01,
    "QPCBOEI2": 8171962.2443,
    "QRECIPE": -266.616,
    "QSC205": -0.0058139534365,
    "QSCAGR7": 26865948.589,
    "QSHARE1B": 720078.3182,
    "QSHARE2B": 11703.691722,
    "QSTAIR": 7985452.757,
    "AUG3D": 554.06772579,
    "AUG3DQP": 675.23767127,
    "CONT-050": -4.5638508683,
    "DPKLO1": 0.37009621668,
    "GOULDQP2": 0.00018427506305,
    "GOULDQP3": 2.0627839718,
    "MOSARQP1": -952.87544244,
    "MOSARQP2": -1597.4821162,
}
QP_REF_SOURCE = "maros-meszaros-kkt+highs-1.16"

# Large Maros-Meszaros convex QP subset (15 classic large-scale instances,
# 1k-20k variables: 2D PDEs, optimal control, smoothing splines, CVXQP_*_L,
# stochastic QPs, and large Netlib QPs).
MAROS_MESZAROS_LARGE_REF = {
    "AUG2D": 1687411.7529,
    "AUG2DQP": 6237012.0282,
    "CONT-100": -4.6443978682,
    "CONT-101": 0.19552732463,
    "CVXQP1_L": 108704799.96,
    "CVXQP2_L": 81842458.289,
    "CVXQP3_L": 115711104.53,
    "DTOC3": 235.26248104,
    "LISWET1": 27.24051895,
    "POWELL20": 52089582812.1,
    "Q25FV47": 13744447.897,
    "QSHIP12L": 3018876.5996,
    "STCQP1": 155143.55495,
    "STCQP2": 22327.313416,
    "UBH1": 1.1160008157,
}
QP_LARGE_REF_SOURCE = "maros-meszaros-kkt"


# --------------------------------------------------------------------------
# download helpers

def log(*a):
    print(*a, file=sys.stderr, flush=True)


def download(url, dest, force=False, tries=3):
    if os.path.exists(dest) and not force:
        return False
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    for attempt in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "feasible-bench/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 16)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, dest)
            return True
        except (OSError, http.client.HTTPException) as e:
            log(f"  download failed ({attempt}/{tries}) {url}: {e}")
            if os.path.exists(tmp):
                os.remove(tmp)
            time.sleep(2 * attempt)
    raise RuntimeError(f"could not download {url}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_checksums():
    sums = {}
    if os.path.exists(CHECKSUMS):
        with open(CHECKSUMS) as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2:
                    sums[parts[1]] = parts[0]
    return sums


# --------------------------------------------------------------------------
# Netlib "emps" decoder (transliterated from netlib lp/data/emps.c)

TRTAB = ("!\"#$%&'()*+,-./0123456789;<=>?@"
         "ABCDEFGHIJKLMNOPQRSTUVWXYZ[]^_`abcdefghijklmnopqrstuvwxyz{|}~")
assert len(TRTAB) == 92
INVTR = [92] * 256
for _i, _c in enumerate(TRTAB):
    INVTR[ord(_c)] = _i
BOUND_TYPES = ["UP", "LO", "FX", "FR", "MI", "PL"]


class EmpsError(Exception):
    pass


class EmpsDecoder:
    """Expands one compressed netlib LP file into MPS text (like `emps -b`)."""

    def __init__(self, text, blanksubst="_"):
        # emps.c reads with fgets(); lines are at most 76 chars incl. newline.
        self.lines = text.split("\n")
        if self.lines and self.lines[-1] == "":
            self.lines.pop()
        self.pos = 0
        self.chk = [" "]          # chkbuf; len(chk) == ncs
        self.canend = False
        self.blanksubst = blanksubst
        self.out = []
        self.table = []
        self.kmax = -1
        self.names = {}

    # -- line reading with checksums
    def _tr(self, ch):
        o = ord(ch)
        return INVTR[o] if o < 256 else 92

    def _checkchar(self, s):
        x = 0
        for ch in s:
            c = self._tr(ch)
            if x & 1:
                x = (x >> 1) + c + 16384
            else:
                x = (x >> 1) + c
        self.chk.append(TRTAB[x % 92])

    def _checkline(self):
        self.canend = False
        while True:
            if self.pos >= len(self.lines):
                raise EmpsError("premature end of file (checksum line)")
            line = self.lines[self.pos].rstrip("\r")
            self.pos += 1
            expected = "".join(self.chk)
            if line == expected:
                break
            if line.startswith(":") and len(self.chk) + 1 <= 72:
                self._checkchar(line)
                self.out.append(line[1:])
                continue
            raise EmpsError(f"checksum mismatch at line {self.pos}: "
                            f"expected {expected!r}, got {line!r}")
        self.chk = [" "]

    def rdline(self):
        while True:
            if self.pos >= len(self.lines):
                if self.canend:
                    return None
                raise EmpsError("premature end of file")
            s = self.lines[self.pos].rstrip("\r")
            self.pos += 1
            if len(s) > 75:
                raise EmpsError(f"line {self.pos} too long")
            self._checkchar(s)
            if len(self.chk) >= 72:
                self._checkline()
            if s.startswith(":"):     # "mystery line": passed through
                self.out.append(s[1:])
                continue
            return s

    # -- number / index expansion
    def _get(self, z, p):
        if p >= len(z):
            raise EmpsError("encoded value runs past end of line")
        return self._tr(z[p])

    def exindx(self, z):
        """Expand a supersparse index; returns (index, rest)."""
        k = self._get(z, 0)
        p = 1
        if k >= 46:
            raise EmpsError(f"exindx: bad index in {z!r}")
        if k >= 23:
            x = k - 23
        else:
            x = k
            while True:
                k = self._get(z, p)
                p += 1
                x = x * 46 + k
                if k >= 46:
                    x -= 46
                    break
        return x, z[p:]

    def exform(self, z):
        """Expand one encoded number; returns (12-char right-justified text, rest)."""
        k = self._get(z, 0)
        if k < 46:  # reference into the number table
            idx, rest = self.exindx(z)
            if idx > self.kmax or idx < 1:
                raise EmpsError(f"index {idx} out of range (kmax={self.kmax})")
            return self.table[idx - 1], rest
        p = 1
        s = []
        k -= 46
        if k >= 23:
            s.append("-")
            k -= 23
            nelim = 11
        else:
            nelim = 12
        if k >= 11:  # integer
            k -= 11
            if k >= 6:
                x = k - 6
            else:
                x = k
                while True:
                    k = self._get(z, p)
                    p += 1
                    x = x * 46 + k
                    if k >= 46:
                        x -= 46
                        break
            s.append(str(x))
            s.append(".")
        else:  # general floating point
            ex = self._get(z, p) - 50
            p += 1
            x = self._get(z, p)
            p += 1
            y = 0
            for _ in range(k):
                if x >= 100000000:
                    y = x
                    x = self._get(z, p)
                    p += 1
                else:
                    x = x * 92 + self._get(z, p)
                    p += 1
            d = []  # digit chars, least significant first ("db" in emps.c)
            if y:
                while x > 1:
                    d.append(chr(48 + x % 10))
                    x //= 10
                while True:
                    d.append(chr(48 + y % 10))
                    if y < 10:
                        break
                    y //= 10
            elif x:
                while True:
                    d.append(chr(48 + x % 10))
                    if x < 10:
                        break
                    x //= 10
            else:
                d.append("0")
            nd = len(d) + ex
            eout = False
            if ex > 0:
                if nd < nelim or ex < 3:
                    while d:
                        s.append(d.pop())
                    s.append("0" * ex)
                    s.append(".")
                else:
                    eout = True
            elif nd >= 0:
                for _ in range(nd):
                    s.append(d.pop())
                s.append(".")
                while d:
                    s.append(d.pop())
            elif ex > -nelim:
                s.append(".")
                s.append("0" * (-nd))
                while d:
                    s.append(d.pop())
            else:
                eout = True
            if eout:
                ex += len(d) - 1
                if ex == -10:
                    ex = -9
                else:
                    if 9 < ex <= len(d) + 8:
                        while True:
                            s.append(d.pop())
                            ex -= 1
                            if ex <= 9:
                                break
                    s.append(d.pop())
                s.append(".")
                while d:
                    s.append(d.pop())
                s.append("E")
                if ex < 0:
                    s.append("-")
                    ex = -ex
                s.append(str(ex) if ex else "")
        txt = "".join(s)
        return txt.rjust(12), z[p:]

    def _blankfix(self, s):
        return s.replace(" ", self.blanksubst) if self.blanksubst else s

    def _name(self, i):
        if i not in self.names:
            raise EmpsError(f"bad name index {i}")
        return self.names[i]

    # -- sections
    def colout(self, head, nz, what):
        out = self.out
        if not nz:
            if what <= 2:
                out.append(head)
            return
        first = True
        k = 0
        z = ""
        curcol = ""
        rownm = ["", ""]
        rc1 = rc2 = ""
        while nz > 0:
            nz -= 1
            if not z:
                z = self.rdline()
            if first:
                out.append(head)
                first = False
            while True:
                n, z = self.exindx(z)
                if n:
                    break
                if k:
                    out.append("    %-8.8s  %-8.8s  %.15s" % (curcol, rownm[0], rc1))
                    k = 0
                if self.blanksubst:
                    z = self._blankfix(z) if z else head
                curcol = z[:8]
                if what == 1:
                    self.cn += 1
                    self.names[self.cn] = z[:8]
                z = self.rdline()
            if what >= 4:
                if n >= 7:
                    raise EmpsError(f"bad bound type index = {n}")
                if not z:
                    z = self.rdline()
                idx, z = self.exindx(z)
                rownm[0] = self._name(self.nrow + idx)
                n -= 1
                if n >= 3:  # FR, MI, PL: no value
                    out.append(" %s %-8.8s  %.8s" % (BOUND_TYPES[n], curcol, rownm[0]))
                    continue
            else:
                rownm[k] = self._name(n)
            if not z:
                z = self.rdline()
            if k:
                rc2, z = self.exform(z)
            else:
                rc1, z = self.exform(z)
            if what <= 3:
                k += 1
                if k == 1:
                    continue
                out.append("    %-8.8s  %-8.8s  %-15.15s%-8.8s  %.15s"
                           % (curcol, rownm[0], rc1, rownm[1], rc2))
                k = 0
            else:
                out.append(" %s %-8.8s  %-8.8s  %.15s"
                           % (BOUND_TYPES[n], curcol, rownm[0], rc1))
        if k:
            out.append("    %-8.8s  %-8.8s  %.15s" % (curcol, rownm[0], rc1))

    def decode(self):
        """Decode the first (only) problem in the file."""
        buf = self.rdline()
        self.kmax = -1
        self.chk = [" "]
        while not buf.startswith("NAME"):
            buf = self.rdline()
        self.canend = False
        self.out.append(buf)
        self.chk = [" "]
        st1 = self.rdline().split()
        st2 = self.rdline().split()
        if len(st1) != 8 or len(st2) != 3:
            raise EmpsError("bad statistics lines")
        nrow, ncol, _colmx, nz, _nrhs, rhsnz, _nran, ranz = map(int, st1)
        _nbd, bdnz, ns = map(int, st2)
        self.chk = [" "]
        self.nrow = self.cn = nrow
        z = ""
        for _ in range(ns):
            if not z:
                z = self.rdline()
            v, z = self.exform(z)
            self.table.append(v)
        self.kmax = ns
        for i in range(1, nrow + 1):
            buf = self.rdline()
            if i == 1:
                self.out.append("ROWS")
            b1 = self._blankfix(buf[1:])
            self.out.append(" %s  %s" % (buf[:1], b1))
            self.names[i] = b1[:8]
        self.colout("COLUMNS", nz, 1)
        self.colout("RHS", rhsnz, 2)
        self.colout("RANGES", ranz, 3)
        self.colout("BOUNDS", bdnz, 4)
        if len(self.chk) > 1:
            self._checkline()
        self.out.append("ENDATA")
        if self.cn != nrow + ncol:
            raise EmpsError(f"column count mismatch: {self.cn - nrow} vs {ncol}")
        # Anything after this must be blank/junk lines (emps ignores them).
        return "\n".join(self.out) + "\n"


def decode_emps_file(src, dst):
    with open(src, "rb") as f:
        text = f.read().decode("latin-1")
    mps = EmpsDecoder(text).decode()
    tmp = dst + ".part"
    with open(tmp, "w", encoding="latin-1") as f:
        f.write(mps)
    os.replace(tmp, dst)


# --------------------------------------------------------------------------
# MPS statistics (rows = constraints excluding N rows, nnz excludes objective)

def mps_stats(path):
    opener = gzip.open if path.endswith(".gz") else open
    nrows = 0
    nrows_free = set()
    cols = set()
    nnz = 0
    obj = None      # first N row = objective
    obj_rhs = 0.0   # RHS entry on the objective row (objective constant = -obj_rhs)
    section = None
    with opener(path, "rt", encoding="latin-1") as f:
        for line in f:
            if not line.strip() or line.startswith("*"):
                continue
            if not line[0].isspace():
                section = line.split()[0].upper()
                continue
            tok = line.split()
            if section == "ROWS":
                if tok[0].upper() == "N":
                    nrows_free.add(tok[1])
                    if obj is None:
                        obj = tok[1]
                else:
                    nrows += 1
            elif section == "COLUMNS":
                if len(tok) >= 3 and tok[1].strip("'").upper() == "MARKER":
                    continue
                cols.add(tok[0])
                for j in range(1, len(tok) - 1, 2):
                    if tok[j] not in nrows_free and float(tok[j + 1]) != 0.0:
                        nnz += 1
            elif section == "RHS":
                start = 1 if len(tok) % 2 == 1 else 0
                for j in range(start, len(tok) - 1, 2):
                    if tok[j] == obj:
                        obj_rhs = float(tok[j + 1])
    return nrows, len(cols), nnz, obj_rhs


def relax_mps(src, dst):
    """Write the LP relaxation of a (gzipped) MPS file: drop integrality."""
    opener = gzip.open if src.endswith(".gz") else open
    section = None
    tmp = dst + ".part"
    with opener(src, "rt", encoding="latin-1") as fi, open(tmp, "w", encoding="latin-1") as fo:
        for line in fi:
            if line.strip() and not line[0].isspace() and not line.startswith("*"):
                section = line.split()[0].upper()
                fo.write(line)
                continue
            tok = line.split()
            if section == "COLUMNS" and len(tok) >= 3 and tok[1].strip("'").upper() == "MARKER":
                continue
            if section == "BOUNDS" and tok:
                bt = tok[0].upper()
                if bt == "BV":
                    fo.write(f" LO {tok[1]} {tok[2]} 0\n UP {tok[1]} {tok[2]} 1\n")
                    continue
                if bt in ("UI", "LI"):
                    fo.write(f" {bt[0]}{'P' if bt == 'UI' else 'O'} {' '.join(tok[1:])}\n")
                    continue
                if bt == "SC":
                    raise ValueError("semi-continuous bounds not supported")
            fo.write(line)
    os.replace(tmp, dst)


def parse_kennington_readme(path):
    opt = {}
    with open(path, encoding="latin-1") as f:
        for line in f:
            m = re.match(r"^([A-Z]+-[A-Z0-9]+)\s+(\d+\s+){6}(-?\d\.\d+[eE][+-]\d+)\s*$", line)
            if m:
                opt[m.group(1)] = float(m.group(3))
    return opt


# --------------------------------------------------------------------------
# known optima

def parse_netlib_readme(path):
    """Returns {NAME: (minos_value, cplex_value_or_None)}."""
    with open(path, encoding="latin-1") as f:
        text = f.read()
    minos = {}
    for line in text.splitlines():
        m = re.match(r"^([0-9A-Z][0-9A-Z.\-]*)\s+(\d+)\s+(\d+)\s+(\d+)\s.*?"
                     r"(-?\d\.\d+E[+-]\d+)\s*(\*\*)?\s*$", line)
        if m:
            minos[m.group(1)] = float(m.group(5))
    cplex = {}
    start = text.find("Problem        CPLEX(Sparc)")
    end = text.find("The above CPLEX and MINOS results")
    if start >= 0 and end > start:
        for line in text[start:end].splitlines()[1:]:
            m = re.match(r"^([0-9A-Z][0-9A-Z.\-]*)\s", line)
            if not m:
                continue
            for vm in re.finditer(r"-?\d\.\d+E[+-]\d+", line):
                if vm.start() < 30:  # CPLEX column (MINOS(MIPS) starts ~col 34)
                    cplex[m.group(1)] = float(vm.group(0))
    return minos, cplex


def parse_solu(path):
    opt = {}
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 3 and p[0] == "=opt=":
                opt[p[1]] = p[2]
            elif len(p) >= 2 and p[0] == "=inf=":
                opt[p[1]] = "infeasible"
    return opt


# --------------------------------------------------------------------------

def read_existing_instances():
    rows = {}
    if os.path.exists(INSTANCES_CSV):
        with open(INSTANCES_CSV, newline="") as f:
            for r in csv.DictReader(f):
                rows[r["name"]] = r
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lp", action="store_true", help="Netlib LP")
    ap.add_argument("--lp-large", action="store_true",
                    help="Kennington LPs + MIPLIB LP relaxations")
    ap.add_argument("--lp-infeasible", action="store_true", help="Netlib infeasible LPs")
    ap.add_argument("--qp", action="store_true",
                    help="Maros-Meszaros convex QP subset")
    ap.add_argument("--qp-large", action="store_true",
                    help="Large Maros-Meszaros convex QP subset")
    ap.add_argument("--mip", action="store_true", help="the MIPLIB subset")
    ap.add_argument("--mip-holdout", action="store_true",
                    help="the held-out MIPLIB 2017 benchmark sample")
    ap.add_argument("--force", action="store_true", help="re-download and re-decode")
    ap.add_argument("--update-checksums", action="store_true",
                    help="write bench/sha256sums.txt from the downloaded files")
    args = ap.parse_args()
    any_set = (args.lp or args.lp_large or args.lp_infeasible or args.qp or args.qp_large
               or args.mip or args.mip_holdout)
    do_lp = args.lp or not any_set
    do_infeas = args.lp_infeasible or not any_set
    do_large = args.lp_large or not any_set
    do_qp = args.qp or not any_set
    do_qp_large = args.qp_large or not any_set
    do_mip = args.mip or not any_set
    do_holdout = args.mip_holdout or not any_set

    sums = load_checksums()
    new_sums = dict(sums)
    bad = []

    def check(path):
        rel = os.path.relpath(path, BENCH)
        h = sha256(path)
        if args.update_checksums:
            new_sums[rel] = h
        elif rel in sums and sums[rel] != h:
            bad.append(rel)
            log(f"  CHECKSUM MISMATCH: {rel}")

    instances = read_existing_instances()

    if do_lp:
        nl = os.path.join(DATA, "netlib")
        raw = os.path.join(nl, "emps")
        readme = os.path.join(nl, "readme")
        download(NETLIB_BASE + "readme", readme, args.force)
        minos, cplex = parse_netlib_readme(readme)
        for name in NETLIB_PROBLEMS:
            src = os.path.join(raw, name)
            dst = os.path.join(nl, name + ".mps")
            if download(NETLIB_BASE + name, src, args.force):
                log(f"netlib: downloaded {name}")
            check(src)
            if args.force or not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(src):
                try:
                    decode_emps_file(src, dst)
                except EmpsError as e:
                    log(f"netlib: FAILED to decode {name}: {e}")
                    continue
            key = name.upper()
            # Prefer the CPLEX value from the readme's second table where it
            # exists (MINOS 5.3's values are known to be inaccurate for a few
            # problems, e.g. GREENBEA, PILOT, DFL001), else the MINOS value.
            # STANDGUB = STANDATA once GUB markers are dropped (see readme).
            src_key = "STANDATA" if key == "STANDGUB" else key
            if src_key in NETLIB_OVERRIDES:
                opt, osrc = NETLIB_OVERRIDES[src_key], "koch2004-exact"
            elif src_key in cplex:
                opt, osrc = cplex[src_key], "netlib-readme-cplex"
            elif src_key in minos:
                opt, osrc = minos[src_key], "netlib-readme-minos"
            else:
                opt, osrc = "", ""
            if key == "STANDGUB":
                osrc += "(standata)"
            r, c, nnz, obj_rhs = mps_stats(dst)
            if obj_rhs and opt != "":
                # Netlib's values ignore an RHS on the objective row.  Convert
                # to the standard MPS convention (CPLEX/HiGHS): constant = -rhs.
                opt = opt - obj_rhs
                osrc += "+objconst"
            instances[name] = dict(name=name, type="lp", group="netlib",
                                   path=os.path.relpath(dst, BENCH),
                                   rows=r, cols=c, nnz=nnz,
                                   known_opt=repr(opt) if opt != "" else "",
                                   opt_source=osrc,
                                   obj_rhs=repr(obj_rhs) if obj_rhs else "")

    if do_infeas:
        nd = os.path.join(DATA, "netlib-infeas")
        for name in NETLIB_INFEAS_PROBLEMS:
            src = os.path.join(nd, "emps", name)
            dst = os.path.join(nd, name + ".mps")
            if download(NETLIB_INFEAS_BASE + name, src, args.force):
                log(f"netlib-infeas: downloaded {name}")
            check(src)
            if args.force or not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(src):
                try:
                    decode_emps_file(src, dst)
                except EmpsError as e:
                    log(f"netlib-infeas: FAILED to decode {name}: {e}")
                    continue
            r, c, nnz, obj_rhs = mps_stats(dst)
            instances[name + "-infeas"] = dict(name=name + "-infeas", type="lp", group="netlib-infeas",
                                               path=os.path.relpath(dst, BENCH),
                                               rows=r, cols=c, nnz=nnz,
                                               known_opt="infeasible",
                                               opt_source="netlib-infeas-readme",
                                               obj_rhs=repr(obj_rhs) if obj_rhs else "")

    if do_mip or do_holdout:
        mp = os.path.join(DATA, "miplib")
        solu_path = os.path.join(mp, "miplib2017-v31.solu")
        download(MIPLIB_SOLU, solu_path, args.force)
        solu = parse_solu(solu_path)
        for name, group in [(n, "miplib") for n in (MIPLIB_INSTANCES if do_mip else [])] + \
                           [(n, "miplib-holdout") for n in (MIPLIB_HOLDOUT if do_holdout else [])]:
            dst = os.path.join(mp, name + ".mps.gz")
            if download(MIPLIB_BASE + name + ".mps.gz", dst, args.force):
                log(f"miplib: downloaded {name}")
            check(dst)
            r, c, nnz, obj_rhs = mps_stats(dst)
            instances[name] = dict(name=name, type="mip", group=group,
                                   path=os.path.relpath(dst, BENCH),
                                   rows=r, cols=c, nnz=nnz,
                                   known_opt=solu.get(name, ""),
                                   opt_source="miplib2017-v31.solu" if name in solu else "",
                                   obj_rhs=repr(obj_rhs) if obj_rhs else "")

    if do_large:
        kd = os.path.join(DATA, "kennington")
        readme = os.path.join(kd, "readme")
        download(KENNINGTON_BASE + "readme", readme, args.force)
        kopt = parse_kennington_readme(readme)
        for name in KENNINGTON_PROBLEMS:
            src = os.path.join(kd, "emps", name + ".gz")
            dst = os.path.join(kd, name + ".mps")
            if download(KENNINGTON_BASE + name + ".gz", src, args.force):
                log(f"kennington: downloaded {name}")
            check(src)
            if args.force or not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(src):
                try:
                    with gzip.open(src, "rb") as f:
                        text = f.read().decode("latin-1")
                    mps = EmpsDecoder(text).decode()
                    with open(dst + ".part", "w", encoding="latin-1") as f:
                        f.write(mps)
                    os.replace(dst + ".part", dst)
                except (EmpsError, OSError) as e:
                    log(f"kennington: FAILED to decode {name}: {e}")
                    continue
            r, c, nnz, obj_rhs = mps_stats(dst)
            opt = kopt.get(name.upper(), "")
            instances[name] = dict(name=name, type="lp", group="kennington",
                                   path=os.path.relpath(dst, BENCH),
                                   rows=r, cols=c, nnz=nnz,
                                   known_opt=repr(opt) if opt != "" else "",
                                   opt_source="kennington-readme-alpo" if opt != "" else "",
                                   obj_rhs=repr(obj_rhs) if obj_rhs else "")
        mp = os.path.join(DATA, "miplib")
        rd = os.path.join(DATA, "miplib-relax")
        os.makedirs(rd, exist_ok=True)
        for base, ref in MIPLIB_RELAX_REF.items():
            src = os.path.join(mp, base + ".mps.gz")
            dst = os.path.join(rd, base + "-relax.mps")
            if download(MIPLIB_BASE + base + ".mps.gz", src, args.force):
                log(f"miplib: downloaded {base}")
            check(src)
            if args.force or not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(src):
                relax_mps(src, dst)
            r, c, nnz, obj_rhs = mps_stats(dst)
            name = base + "-relax"
            instances[name] = dict(name=name, type="lp", group="miplib-relax",
                                   path=os.path.relpath(dst, BENCH),
                                   rows=r, cols=c, nnz=nnz,
                                   known_opt=repr(ref) if ref is not None else "",
                                   opt_source=RELAX_REF_SOURCE if ref is not None else "",
                                   obj_rhs=repr(obj_rhs) if obj_rhs else "")

    if do_qp:
        qd = os.path.join(DATA, "qp")
        for name, ref in MAROS_MESZAROS_REF.items():
            dst = os.path.join(qd, name + ".mps")
            if download(MAROS_MESZAROS_BASE + name + ".SIF", dst, args.force):
                log(f"qp: downloaded {name}")
            check(dst)
            r, c, nnz, obj_rhs = mps_stats(dst)
            instances[name] = dict(name=name, type="qp", group="maros-meszaros",
                                   path=os.path.relpath(dst, BENCH),
                                   rows=r, cols=c, nnz=nnz,
                                   known_opt=repr(ref) if ref is not None else "",
                                   opt_source=QP_REF_SOURCE if ref is not None else "",
                                   obj_rhs=repr(obj_rhs) if obj_rhs else "")

    if do_qp_large:
        qd = os.path.join(DATA, "qp-large")
        for name, ref in MAROS_MESZAROS_LARGE_REF.items():
            dst = os.path.join(qd, name + ".mps")
            if download(MAROS_MESZAROS_BASE + name + ".SIF", dst, args.force):
                log(f"qp-large: downloaded {name}")
            check(dst)
            r, c, nnz, obj_rhs = mps_stats(dst)
            instances[name] = dict(name=name, type="qp", group="maros-meszaros-large",
                                   path=os.path.relpath(dst, BENCH),
                                   rows=r, cols=c, nnz=nnz,
                                   known_opt=repr(ref) if ref is not None else "",
                                   opt_source=QP_LARGE_REF_SOURCE if ref is not None else "",
                                   obj_rhs=repr(obj_rhs) if obj_rhs else "")

    fields = ["name", "type", "group", "path", "rows", "cols", "nnz", "known_opt",
              "opt_source", "obj_rhs"]
    order = {n: i for i, n in enumerate(NETLIB_PROBLEMS + [n + "-infeas" for n in NETLIB_INFEAS_PROBLEMS]
                                         + KENNINGTON_PROBLEMS
                                         + [b + "-relax" for b in MIPLIB_RELAX_REF]
                                         + list(MAROS_MESZAROS_REF)
                                         + list(MAROS_MESZAROS_LARGE_REF)
                                         + MIPLIB_INSTANCES + MIPLIB_HOLDOUT)}
    gorder = {"netlib": 0, "netlib-infeas": 1, "kennington": 2, "miplib-relax": 3,
              "maros-meszaros": 4, "maros-meszaros-large": 5, "miplib": 6, "miplib-holdout": 7}
    for n, inst in instances.items():  # rows written by older versions
        if not inst.get("group"):
            inst["group"] = "miplib" if inst["type"] == "mip" else "netlib"
    with open(INSTANCES_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for n in sorted(instances, key=lambda n: (gorder.get(instances[n]["group"], 9),
                                                  order.get(n, 1e9), n)):
            w.writerow({k: instances[n].get(k, "") for k in fields})
    log(f"wrote {INSTANCES_CSV} ({len(instances)} instances)")

    if args.update_checksums:
        with open(CHECKSUMS, "w") as f:
            for rel in sorted(new_sums):
                f.write(f"{new_sums[rel]}  {rel}\n")
        log(f"wrote {CHECKSUMS}")
    if bad:
        log(f"{len(bad)} file(s) failed checksum verification")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
