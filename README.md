# openvancy

Vacancies of a bcc or fcc crystal from one MD snapshot. It needs no initial configuration: only the positions, the box and the lattice.

## Install

    pip install openvancy

or, from a copy of the repository:

    git clone https://github.com/TiagoBe0/openvancy.git
    cd openvancy
    pip install -r requirements.txt
    pip install .

Python 3.10 or later. `requirements.txt` has the two dependencies, NumPy and SciPy; `pip install` brings them by itself.

Up to 0.0.4.0, `openvancy` was another program, with a graphical interface: `pip install openvancy==0.0.4.0`. The `legacy` branch keeps the earlier code of this repository (0.0.3.3).

## Use

    openvancy dump.file --lattice bcc
    openvancy dump.file --lattice fcc --a0 3.52 --out sites.csv

    import openvancy as ov
    r = ov.find_dump("dump.file", "bcc")             # or ov.find(positions, box, "bcc")
    len(r.vacancies), r.size_histogram, r.status, r.warnings
    len(r.delaunay)                                # what the Delaunay method finds; None if it could not be applied

Input: LAMMPS text dump with one frame (also `.gz`), orthogonal periodic box, in Angstrom, with the columns `x y z`, `xu yu zu`, `xs ys zs` or `xsu ysu zsu`. `--a0` is approximate; by default it comes from the volume per atom.

## Methods

Both methods are applied by default. The vacancies of the result are those of `sba`; the count of `delaunay` is printed next to it as a
comparison, and does not change the result or its `status`. `--method delaunay` or `--method sba` applies only one.

| `--method` | What it does | When |
|---|---|---|
| `delaunay` | finds the holes of the Delaunay tessellation and lays a rigid lattice around each | crystals at rest, near room temperature, or homogeneously strained |
| `sba` | Site Balance Analysis: numbers the sites of the crystal by walking its bonds and finds the empty ones | also displacement waves, high temperature and plastic flow |

`sba` looks at the crystal and takes one of two modes by itself; `mode` in the output says which:

- **whole**: numbers every site of the crystal, so vacancies minus interstitials is the number of sites minus that of atoms.
- **local**: in a crystal that flowed no numbering holds for all of it. Each hole gets its own numbered patch, and the count is an estimate.

`status` says how far to trust the count: `confirmed` (whole, nothing to warn about), `flagged` (read the warnings), `estimate` (local) or `unchecked` (delaunay cannot
tell whether it is right: compare with `sba`; it is `flagged` if a cluster is too wide for the box).

Time and memory, on one core: a few seconds for 10 000 atoms, half a minute and 1 GB for 200 000, about 4 minutes and 4 GB for a cascade of a million. A
crystal that flowed takes longer. Nothing is printed until the end.

## Examples

`examples/` has four simulations with a known number of removed atoms. The counts are those with `--a0 2.8569` (Fe; 2.866 at 900 K) and
`--a0 3.533` (Ni):

| File | Removed | delaunay | sba | mode of sba |
|---|---|---|---|---|
| `fe_300K.dump`: Fe at 300 K, one compact cluster | 20 | 20 | 20 | whole |
| `fe_900K.dump`: Fe at 900 K | 10 | 1 | 10 | whole |
| `ni_wave.dump`: Ni at 300 K, displaced by a shear wave of 0.5 a0 | 20 | 27 | 20 | whole |
| `fe_flowed.dump`: Fe stretched by MD until it flowed | 100 | 108 | 104 | local |

    openvancy examples/ni_wave.dump --lattice fcc --a0 3.533

In a crystal that flowed no method is exact, the count depends a little on `--a0` (`sba` gives 106 without it), and the flow itself can create vacancies.

## Limits

- Single bcc or fcc crystals in an orthogonal box, periodic along the three axes. No surfaces, grain boundaries or hcp.
- `delaunay` needs the cube axes along the box, and so does `sba` if the crystal flowed. They stop with an error if they are not; by default, if only
  `delaunay` needs them, the result of `sba` comes with a note.
- `delaunay` counts too many when a cluster is wider than about half the box, or so many vacancies touch that they cross it: the result is `flagged`. In one
  cluster of 500 in a larger box it missed one. `sba` was exact in both.
- The local mode misses vacancies in crystals that did not flow and are only near melting. `sba` avoids it there, but it can fail to tell: read the warning.

## Tests

    python tests/test_openvancy.py

## License

MIT, see `LICENSE`.
