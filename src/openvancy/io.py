"""LAMMPS text dumps in, CSV out."""
import csv
import gzip
import warnings
import zlib

import numpy as np


COLUMNS = ("x y z", "xu yu zu", "xs ys zs", "xsu ysu zsu")  # the last two are fractions of the box

FAR = 1000  # boxes; atoms of an unwrapped dump do not get this far


def _open(path):
    with open(path, "rb") as f:
        packed = f.read(2) == b"\x1f\x8b"
    return gzip.open(path, "rt", errors="replace") if packed else open(path, errors="replace")


def _header(f, path):
    """Items of the header up to the names of the columns: {name: rest of its line and the lines below}."""
    items, line = {}, f.readline()
    while line.startswith("ITEM: ") and len(items) < 8:
        name = next((q for q in ("TIMESTEP", "NUMBER OF ATOMS", "BOX BOUNDS", "ATOMS", "UNITS", "TIME") if line[6:].startswith(q)), line[6:].strip())
        items[name] = [line[6 + len(name):].strip()]
        if name == "ATOMS":
            if {"TIMESTEP", "NUMBER OF ATOMS", "BOX BOUNDS"} <= set(items):
                return items
            break
        items[name] += [f.readline().strip() for _ in range(3 if name == "BOX BOUNDS" else 1)]
        line = f.readline()
    raise ValueError(f"not a LAMMPS text dump: {path}")


def read_dump(path):
    """Step, lower corner of the box, its lengths and the positions (n, 3) of a dump with one frame, also compressed with gzip. Orthogonal periodic box,
    columns x y z, xu yu zu, xs ys zs or xsu ysu zsu."""
    try:
        with _open(path) as f:
            return _read(f, path)
    except (EOFError, zlib.error, gzip.BadGzipFile):
        raise ValueError("the dump is cut or damaged: it cannot be uncompressed to its end") from None


def _read(f, path):
    head = _header(f, path)
    units = head.get("UNITS", ["", "metal"])[1]
    if units not in ("metal", "real"):
        raise ValueError(f"the dump is in units {units}: it has to be in Angstrom (metal or real)")
    if head["BOX BOUNDS"][0].split() != ["pp", "pp", "pp"]:
        raise ValueError(f"only orthogonal, fully periodic boxes (pp pp pp), got: {head['BOX BOUNDS'][0]}")
    cols = head["ATOMS"][0].split()
    names = next((q.split() for q in COLUMNS if set(q.split()) <= set(cols)), None)
    if names is None:
        raise ValueError(f"the dump needs the columns x y z (or {', '.join(COLUMNS[1:])}), it has: {' '.join(cols)}")
    try:
        step, n = int(head["TIMESTEP"][1]), int(head["NUMBER OF ATOMS"][1])
        box = np.array([[float(v) for v in q.split()[:2]] for q in head["BOX BOUNDS"][1:]]).reshape(3, 2)
        if n > 1e12:
            raise ValueError
    except ValueError:
        raise ValueError(f"damaged header: step {head['TIMESTEP'][1]!r}, atoms {head['NUMBER OF ATOMS'][1]!r}, box {head['BOX BOUNDS'][1:]}") from None
    if n < 1:
        raise ValueError("the dump has no atoms")
    last = "\n"

    def rows():
        nonlocal last
        for last in f:
            if last.strip():
                yield last
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # no rows: told below
            x = np.loadtxt(rows(), usecols=[cols.index(q) for q in names], max_rows=n, ndmin=2, comments=None)
    except ValueError as e:
        raise ValueError(f"broken rows of atoms, or the dump is cut: {e}") from None
    rest = next((q for q in f if q.strip()), "")
    if rest.startswith("ITEM: "):
        raise ValueError("the dump has more than one frame: write the one to analyse to its own file")
    if len(x) != n or rest:
        raise ValueError(f"the header says {n} atoms and the dump has {'more' if len(x) == n else len(x)} rows")
    if not last.endswith("\n"):
        raise ValueError("the dump is cut: its last row does not end")
    lo, L = box[:, 0], box[:, 1] - box[:, 0]
    x = lo + x * L if names[0].startswith("xs") else x
    if (np.abs(x - lo) > FAR * L).any():
        raise ValueError(f"an atom is very far from the box, more than {FAR} times its length: the dump is damaged")
    if (np.ptp(x, axis=0) < L / 4).all():
        raise ValueError("the atoms fill a small part of the box: are they fractions of it (xs ys zs) under the names x y z?")
    return step, lo, L, x


def write_csv(path, r):
    """One row per site: x, y, z, cluster (0 is the largest; empty for a doubtful site), kind. Does not overwrite."""
    with open(path, "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "y", "z", "cluster", "kind"])
        w.writerows([*(f"{q:.4f}" for q in p), c, "vacancy"] for p, c in zip(r.vacancies, r.clusters))
        w.writerows([*(f"{q:.4f}" for q in p), "", "doubtful"] for p in r.doubtful)
