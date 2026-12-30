"""python -m pytest, or python tests/test_delaunayvac.py. Synthetic crystals and the dumps of examples/."""
import gzip
import json
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

import delaunayvac as dv
from delaunayvac import __main__ as main_module

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
A0 = {"bcc": 2.86, "fcc": 3.52}


def crystal(lattice, n, nvac, sigma, seed=0, compact=False):
    """Atoms, sites taken out, box."""
    a0, rng = A0[lattice], np.random.default_rng(seed)
    g = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 1, 3)
    s = ((g + dv.delaunay.BASIS[lattice] + .25) * a0).reshape(-1, 3)
    gone = np.argsort(np.linalg.norm(s - s.mean(0), axis=1))[:nvac] if compact else spread(s, nvac, 2.5 * a0, n * a0, rng)
    x = np.delete(s, gone, 0)
    return np.mod(x + rng.normal(0, sigma, x.shape), n * a0), s[gone], np.full(3, n * a0)


def spread(s, many, far, L, rng):
    out = []
    for q in rng.permutation(len(s)):
        d = s[out] - s[q]
        if len(out) < many and (not out or np.linalg.norm(d - L * np.rint(d / L), axis=1).min() > far):
            out.append(q)
    return np.array(out, int)


def same(found, true, L, r=1.2):
    d = found[:, None] - true[None]
    d = np.linalg.norm(d - L * np.rint(d / L), axis=2)
    return len(found) == len(true) and (len(true) == 0 or ((d.min(1) < r).all() and len(set(d.argmin(1))) == len(true)))


def write(path, x, L, lo=(0, 0, 0), rows=None, bounds="pp pp pp"):
    head = f"ITEM: TIMESTEP\n7\nITEM: NUMBER OF ATOMS\n{len(x) if rows is None else rows}\nITEM: BOX BOUNDS {bounds}\n"
    head += "".join(f"{a} {a + b}\n" for a, b in zip(lo, L)) + "ITEM: ATOMS id type x y z\n"
    Path(path).write_text(head + "".join(f"{i + 1} 1 {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n" for i, p in enumerate(x + np.array(lo))))


def test_every_method_finds_isolated_vacancies():
    for lattice in ("bcc", "fcc"):
        x, true, L = crystal(lattice, 10, 8, .05)
        for method, status in (("delaunay", "unchecked"), ("sba", "confirmed")):
            r = dv.find(x, L, lattice, A0[lattice], method)
            assert same(r.vacancies, true, L) and r.status == status, (lattice, method, len(r.vacancies), r.status)
            assert (r.method, r.mode) == (method, "whole" if method == "sba" else None)


def test_both_methods_are_applied_by_default():
    x, true, L = crystal("bcc", 8, 3, .05)
    r = dv.find(x, L, "bcc")
    assert (r.method, r.mode, r.status) == ("both", "whole", "confirmed") and same(r.vacancies, true, L)
    assert same(r.delaunay, true, L) and r.delaunay_note == ""


def test_both_gives_what_each_method_gives():
    for name, q in json.loads((EXAMPLES / "expected.json").read_text()).items():
        r = dv.find_dump(EXAMPLES / name, q["lattice"], q["a0"])
        assert (len(r.vacancies), len(r.delaunay)) == (q["counts"]["sba"], q["counts"]["delaunay"]), name


def test_both_goes_on_if_delaunay_cannot():
    x, true, L = crystal("bcc", 10, 0, .05)
    r = dv.find(x, L + [0, 0, 15], "bcc")
    assert r.delaunay is None and "surface" in r.delaunay_note and r.mode == "whole" and r.status == "flagged"


def test_both_keeps_sba_if_delaunay_runs_out_of_memory():
    x, true, L = crystal("bcc", 8, 3, .05)

    def full(*a, **k):
        raise MemoryError
    old, dv.delaunay.local_lattice = dv.delaunay.local_lattice, full
    try:
        r = dv.find(x, L, "bcc")
    finally:
        dv.delaunay.local_lattice = old
    assert same(r.vacancies, true, L) and r.delaunay is None and "memory" in r.delaunay_note


def test_no_vacancies():
    x, _, L = crystal("fcc", 8, 0, .05)
    for method in dv.METHODS:
        r = dv.find(x, L, "fcc", method=method)
        assert len(r.vacancies) == 0 == r.clusters.size and r.size_histogram == {}


def test_strain_and_a0_from_the_volume():
    x, true, L = crystal("bcc", 10, 6, .05)
    for F in ([1, 1, .7], [1, 1, 1.3]):
        for method in ("delaunay", "sba"):
            r = dv.find(x * F, L * F, "bcc", method=method)
            assert same(r.vacancies, true * F, L * F), (F, method, len(r.vacancies))


def test_sba_follows_a_wave():
    x, true, L = crystal("bcc", 14, 9, .05, compact=True)
    u = lambda p: np.mod(p + np.outer(.5 * A0["bcc"] * np.sin(2 * np.pi * p[:, 2] / L[2]), [1, 0, 0]), L)
    r = dv.find(u(x), L, "bcc", A0["bcc"], "sba")
    assert same(r.vacancies, u(true), L) and r.status == "confirmed"


def test_clusters():
    x, _, L = crystal("bcc", 10, 9, .03, compact=True)
    r = dv.find(x, L, "bcc", A0["bcc"], "sba")
    assert r.size_histogram == {9: 1} and np.array_equal(r.clusters, np.zeros(9, int))


def test_axes_that_are_not_those_of_the_cube():
    """[001] [110] [1-10] along the box: SBA counts; delaunay says that it cannot."""
    s2, a0, n = np.sqrt(2), 2.86, np.array([12, 9, 9])
    cell = np.array([[0, 0, 0], [0, .5, .5], [.5, .5, 0], [.5, 0, .5]])
    g = np.stack(np.meshgrid(*map(np.arange, n), indexing="ij"), -1).reshape(-1, 1, 3)
    size = np.array([1, s2, s2]) * a0
    x, L, rng = ((g + cell) * size).reshape(-1, 3), n * size, np.random.default_rng(3)
    gone = rng.choice(len(x), 10, replace=False)
    y = np.delete(x, gone, 0)
    y = np.mod(y + rng.normal(0, .05, y.shape), L)
    assert same(dv.find(y, L, "bcc", a0, "sba").vacancies, x[gone], L)
    assert "axes" in error(dv.find, y, L, "bcc", a0, "delaunay")
    r = dv.find(y, L, "bcc", a0)
    assert same(r.vacancies, x[gone], L) and r.delaunay is None and "axes" in r.delaunay_note


def error(f, *a, **k):
    try:
        f(*a, **k)
    except ValueError as e:
        return str(e)
    raise AssertionError("no error")


def test_bad_input():
    x, _, L = crystal("bcc", 8, 2, .05)
    assert "method" in error(dv.find, x, L, "bcc", None, "v4")
    assert "lattice" in error(dv.find, x, L, "hcp")
    assert "finite" in error(dv.find, np.where(x > 20, np.nan, x), L, "bcc")
    for a0 in (-1, np.nan, 0):
        assert "a0" in error(dv.find, x, L, "bcc", a0)


def test_dump_frame_and_bad_dumps():
    x, true, L = crystal("bcc", 9, 4, .04)
    lo = np.array([-10., 5., 100.])
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.dump"
        write(p, x, L, lo)
        r = dv.find_dump(p, "bcc", A0["bcc"], "sba")
        assert ((r.vacancies >= lo) & (r.vacancies < lo + L)).all() and same(r.vacancies - lo, true, L)
        write(p, x, L, rows=len(x) - 40)
        assert "rows" in error(dv.read_dump, p)
        write(p, x, L, rows=len(x) + 1)
        assert "rows" in error(dv.read_dump, p)
        write(p, x, L, bounds="pp pp ff")
        assert "periodic" in error(dv.read_dump, p)
        write(p, x, L)
        p.write_text(p.read_text() * 2)
        assert "frame" in error(dv.read_dump, p)


def test_a_void_as_wide_as_the_box_is_flagged():
    """Around it there is not enough crystal: delaunay counts too many. sba is right."""
    x, true, L = crystal("bcc", 10, 130, .05, compact=True)
    r = dv.find(x, L, "bcc", A0["bcc"], "delaunay")
    assert len(r.vacancies) != len(true) and r.status == "flagged" and "sba" in r.warnings[0]
    assert len(dv.find(x, L, "bcc", A0["bcc"], "sba").vacancies) == len(true)
    x, true, L = crystal("bcc", 12, 100, .05, compact=True)
    r = dv.find(x, L, "bcc", A0["bcc"], "delaunay")
    assert len(r.vacancies) == len(true) and r.status == "unchecked" and not r.warnings


def test_delaunay_says_that_there_is_empty_space():
    x, _, L = crystal("bcc", 10, 0, .05)
    assert "surface" in error(dv.find, x, L + [0, 0, 15], "bcc", None, "delaunay")


def test_damaged_ends_of_a_dump():
    x, _, L = crystal("bcc", 9, 4, .04)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.dump"
        write(p, x, L)
        whole = p.read_text()
        p.write_text(whole + "\n\n")
        assert len(dv.read_dump(p)[3]) == len(x)
        p.write_text(whole[:-6])  # cut inside the last number
        assert "cut" in error(dv.read_dump, p)
        p.write_text(whole + "\n" + whole)
        assert "frame" in error(dv.read_dump, p)
        p.write_text(whole + "\n9999 1 1.0 1.0 1.0\n")
        assert "rows" in error(dv.read_dump, p)


def test_forms_of_a_dump():
    """What LAMMPS writes by default (xs ys zs), unwrapped positions, compressed files and the optional headers give the same positions."""
    x, _, L = crystal("bcc", 9, 4, .04)
    lo = np.array([-10., 5., 100.])
    with tempfile.TemporaryDirectory() as d:
        p, z = Path(d) / "a.dump", Path(d) / "a.dump.gz"
        write(p, x, L, lo)
        text = p.read_text()
        want = dv.read_dump(p)[3]
        z.write_bytes(gzip.compress(text.encode()))
        assert np.array_equal(dv.read_dump(z)[3], want)
        z.write_bytes(z.read_bytes()[:-2000])
        assert "cut" in error(dv.read_dump, z)
        p.write_text("ITEM: UNITS\nmetal\nITEM: TIME\n0.5\n" + text)
        assert np.array_equal(dv.read_dump(p)[3], want)
        p.write_text(text.replace("x y z", "xu yu zu"))
        assert np.array_equal(dv.read_dump(p)[3], want)
        for names in ("xs ys zs", "xsu ysu zsu"):
            write(p, x / L, L)
            q = p.read_text().replace("x y z", names).split("ITEM: ATOMS")
            head = q[0].split("BOUNDS pp pp pp\n")[0] + "BOUNDS pp pp pp\n" + "".join(f"{a} {a + b}\n" for a, b in zip(lo, L))
            p.write_text(head + "ITEM: ATOMS" + q[1])
            assert np.abs(dv.read_dump(p)[3] - want).max() < 1e-4
        p.write_text(text.replace("x y z", "vx vy vz"))
        assert "columns" in error(dv.read_dump, p)
        p.write_text(text.replace("BOUNDS pp", "BOUNDS xy xz yz pp"))
        assert "orthogonal" in error(dv.read_dump, p)
        for junk in (b"", b"\x00\xff\x8b\x01" * 50, b"hello\n"):
            p.write_bytes(junk)
            assert "not a LAMMPS" in error(dv.read_dump, p)


def test_damaged_headers_and_other_units():
    x, _, L = crystal("bcc", 9, 4, .04)
    with tempfile.TemporaryDirectory() as d, warnings.catch_warnings():
        warnings.simplefilter("error")
        p = Path(d) / "a.dump"
        write(p, x, L)
        good = p.read_text()
        for u in ("nano", "si", "lj", "electron"):
            p.write_text(f"ITEM: UNITS\n{u}\n" + good)
            assert "units" in error(dv.read_dump, p)
        q = good.split("\n")
        for change in ({5: "0", 6: "0", 7: "0"}, {5: "0"}, {5: ""}, {3: "9" * 23}, {3: "abc"}, {1: ""}):
            p.write_text("\n".join(change.get(i, s) for i, s in enumerate(q)))
            assert "header" in error(dv.read_dump, p), change
        p.write_text("\n".join(q[:9]) + "\n")
        assert "rows" in error(dv.read_dump, p)
        p.write_text("\n".join(q[:20] + [""] + q[20:]))
        assert len(dv.read_dump(p)[3]) == len(x)
        p.write_text("\n".join(q[:9] + ["1 1 1e30 1.0 1.0"] + q[10:]))
        assert "far" in error(dv.read_dump, p)
        write(p, x / L, L)
        assert "fractions" in error(dv.read_dump, p)


def test_many_warnings_are_cut_in_the_terminal():
    lines = main_module.warning_lines([f"w{k}" for k in range(30)])
    assert len(lines) == main_module.SHOWN + 1 and "25 more" in lines[-1] and main_module.warning_lines(["a"]) == ["warning    a"]


def test_wrong_a0_is_named():
    x, _, L = crystal("bcc", 9, 4, .04)
    assert "a0" in error(dv.find, x, L, "bcc", 2 * A0["bcc"])


def test_sba_picks_the_mode():
    """Most walks around the box disagree in both: in Fe at 900 K repeated 2 x 2 x 1 because of heat, in the other because it flowed."""
    _, lo, L, x = dv.read_dump(EXAMPLES / "fe_900K.dump")
    m = np.array([2, 2, 1])
    g = np.stack(np.meshgrid(*map(np.arange, m), indexing="ij"), -1).reshape(-1, 1, 3)
    r = dv.find((x + g * L).reshape(-1, 3), L * m, "bcc", 2.866, "sba")
    assert r.support < .5 and r.mode == "whole" and len(r.vacancies) == 40, (r.support, r.mode, len(r.vacancies))
    r = dv.find_dump(EXAMPLES / "fe_flowed.dump", "bcc", 2.8569, "sba")
    assert r.support < .5 and r.mode == "local" and r.status == "estimate"


def test_examples():
    known = json.loads((EXAMPLES / "expected.json").read_text())
    assert known
    for name, q in known.items():
        for method, n in q["counts"].items():
            r = dv.find_dump(EXAMPLES / name, q["lattice"], q["a0"], method)
            assert len(r.vacancies) == n, (name, method, len(r.vacancies), n)


def test_command_line():
    x, _, L = crystal("fcc", 8, 4, .03)
    run = lambda *a: subprocess.run([sys.executable, "-m", "delaunayvac", *map(str, a)], capture_output=True, text=True)
    with tempfile.TemporaryDirectory() as d:
        p, out = Path(d) / "a.dump", Path(d) / "v.csv"
        write(p, x, L)
        q = run(p, "--lattice", "fcc", "--method", "sba", "--json", "--out", out)
        r = json.loads(q.stdout)
        assert r["n_vacancies"] == 4 and r["method"] == "sba" and r["status"] == "confirmed" and len(out.read_text().splitlines()) == 5
        q = run(p, "--lattice", "fcc")
        assert q.returncode == 0 and "vacancies  4" in q.stdout and "delaunay   4" in q.stdout
        q = run(p, "--lattice", "fcc", "--out", out)
        assert q.returncode != 0 and "exists" in q.stderr and "Traceback" not in q.stderr
        q = run(str(p) + "x", "--lattice", "fcc")
        assert q.returncode != 0 and "Traceback" not in q.stderr


if __name__ == "__main__":
    bad = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            try:
                f(); print("ok  ", k, flush=True)
            except Exception as e:
                bad += 1; print("FAIL", k, "|", type(e).__name__, str(e)[:300], flush=True)
    sys.exit(bad > 0)
