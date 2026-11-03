#!/usr/bin/env python3
"""Download the benchmark instances into bench/data/ and (re)write bench/instances.csv.

Usage (from the repo root):
    python3 -I bench/fetch.py              # fetch Netlib LP + MIPLIB subset
    python3 -I bench/fetch.py --lp         # Netlib only
    python3 -I bench/fetch.py --mip        # MIPLIB subset only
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
  * MIPLIB 2017: https://miplib.zib.de/WebData/instances/<name>.mps.gz
                 https://miplib.zib.de/downloads/miplib2017-v31.solu (optima)

Downloaded files are treated as untrusted data: they only live under
bench/data/ and are only ever parsed, never executed.

Python 3 stdlib only.
"""

import argparse
import csv
import gzip
import hashlib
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
MIPLIB_BASE = "https://miplib.zib.de/WebData/instances/"
MIPLIB_SOLU = "https://miplib.zib.de/downloads/miplib2017-v31.solu"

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

# MIPLIB 2017 subset: instances tagged "easy" with a proven optimum (=opt= in
# the solu file), small (<= ~60k nonzeros), and solved by HiGHS 1.15 in well
# under 60 s on one machine (screened 2026-11).  Mix of classic MIPLIB 3/2003
# models and members of the MIPLIB 2017 benchmark set.
MIPLIB_INSTANCES = """
flugpl gr4x6 gt2 khb05250 fiber dcmulti p0201 blend2 sp150x300d misc07
pg neos-911970 neos17 enlight_hard rout aflow30a n5-3 beasleyC3 binkar10_1
air05
""".split()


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
            req = urllib.request.Request(url, headers={"User-Agent": "glpk-rs-bench/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 16)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, dest)
            return True
        except Exception as e:  # noqa: BLE001 - report and retry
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
    ap.add_argument("--lp", action="store_true", help="only Netlib LP")
    ap.add_argument("--mip", action="store_true", help="only the MIPLIB subset")
    ap.add_argument("--force", action="store_true", help="re-download and re-decode")
    ap.add_argument("--update-checksums", action="store_true",
                    help="write bench/sha256sums.txt from the downloaded files")
    args = ap.parse_args()
    do_lp = args.lp or not args.mip
    do_mip = args.mip or not args.lp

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
            instances[name] = dict(name=name, type="lp",
                                   path=os.path.relpath(dst, BENCH),
                                   rows=r, cols=c, nnz=nnz,
                                   known_opt=repr(opt) if opt != "" else "",
                                   opt_source=osrc,
                                   obj_rhs=repr(obj_rhs) if obj_rhs else "")

    if do_mip:
        mp = os.path.join(DATA, "miplib")
        solu_path = os.path.join(mp, "miplib2017-v31.solu")
        download(MIPLIB_SOLU, solu_path, args.force)
        solu = parse_solu(solu_path)
        for name in MIPLIB_INSTANCES:
            dst = os.path.join(mp, name + ".mps.gz")
            if download(MIPLIB_BASE + name + ".mps.gz", dst, args.force):
                log(f"miplib: downloaded {name}")
            check(dst)
            r, c, nnz, obj_rhs = mps_stats(dst)
            instances[name] = dict(name=name, type="mip",
                                   path=os.path.relpath(dst, BENCH),
                                   rows=r, cols=c, nnz=nnz,
                                   known_opt=solu.get(name, ""),
                                   opt_source="miplib2017-v31.solu" if name in solu else "",
                                   obj_rhs=repr(obj_rhs) if obj_rhs else "")

    fields = ["name", "type", "path", "rows", "cols", "nnz", "known_opt", "opt_source", "obj_rhs"]
    order = {n: i for i, n in enumerate(NETLIB_PROBLEMS + MIPLIB_INSTANCES)}
    with open(INSTANCES_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for n in sorted(instances, key=lambda n: (instances[n]["type"], order.get(n, 1e9), n)):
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
