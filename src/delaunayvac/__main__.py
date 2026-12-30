"""Command line: delaunayvac DUMP --lattice bcc [--method both|delaunay|sba]"""
import argparse
import json
import os
import sys

from scipy.spatial import QhullError

from . import METHODS, __version__, find_dump
from .io import write_csv

SHOWN = 5  # warnings printed; a large cascade can have hundreds


def warning_lines(said):
    more = [f"warning    and {len(said) - SHOWN} more: --json gives them all"] if len(said) > SHOWN else []
    return ["warning    " + q for q in said[:SHOWN]] + more


def main(argv=None):
    ap = argparse.ArgumentParser(prog="delaunayvac", description="Vacancies of a bcc or fcc crystal in one LAMMPS dump, without a reference configuration.")
    ap.add_argument("dump", help="text dump: one frame, orthogonal periodic box, Angstrom, columns x y z, xu yu zu or xs ys zs; .gz too")
    ap.add_argument("--lattice", required=True, choices=("bcc", "fcc"))
    ap.add_argument("--a0", type=float, help="approximate lattice parameter (Angstrom); default, from the volume per atom")
    ap.add_argument("--method", default="both", choices=METHODS, help="both (default), delaunay, or sba, Site Balance Analysis: it numbers the whole crystal, or "
                    "around each hole if it finds that the crystal flowed")
    ap.add_argument("--out", help="CSV file for the sites; it must not exist")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    ap.add_argument("--version", action="version", version=__version__)
    a = ap.parse_args(argv)
    if a.out and os.path.exists(a.out):  # before the calculation
        sys.exit(f"delaunayvac: {a.out} exists")
    try:
        r = find_dump(a.dump, a.lattice, a.a0, a.method)
        if a.out:
            write_csv(a.out, r)
    except (ValueError, OSError, QhullError) as e:
        sys.exit(f"delaunayvac: {e}")
    except MemoryError:
        sys.exit("delaunayvac: not enough memory for this crystal")
    if a.json:
        print(json.dumps(dict(version=__version__, method=r.method, mode=r.mode, status=r.status, n_vacancies=len(r.vacancies), n_doubtful=len(r.doubtful),
                              size_histogram=r.size_histogram, support=r.support, a0=r.a0, scale=r.scale.tolist(), warnings=r.warnings,
                              vacancies=r.vacancies.tolist(), clusters=r.clusters.tolist(), doubtful=r.doubtful.tolist(),
                              delaunay=None if r.delaunay is None else r.delaunay.tolist(), delaunay_note=r.delaunay_note)))
        return
    print(f"vacancies  {len(r.vacancies)}" + (f"  (and {len(r.doubtful)} doubtful sites)" if len(r.doubtful) else ""))
    print(f"method     {r.method}" + (f", {r.mode} mode" if r.mode else "") + f"\nstatus     {r.status}")
    if r.method == "both":
        print("delaunay   " + "  ".join(q for q in ("" if r.delaunay is None else str(len(r.delaunay)), r.delaunay_note) if q))
    print("clusters   " + (", ".join(f"{n} of size {s}" for s, n in r.size_histogram.items()) or "none"))
    for q in warning_lines(r.warnings):
        print(q)


if __name__ == "__main__":
    main()
