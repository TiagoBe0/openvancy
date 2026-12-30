"""Delaunay + local lattice: holes of the Delaunay tessellation, and a rigid lattice around each group of them.

Units: Angstrom. Orthogonal periodic box [0, L) with positions wrapped into it; atom order is irrelevant.
  holes    circumcenters of Delaunay tetrahedra with radius R > delaunay_threshold (midpoint between the largest
           interstitial hole of the perfect lattice and d1NN)
  lattice  holes grouped by d1NN + 0.5 A; around each group a cubic lattice (bcc/fcc, given a0) is translated onto the
           atoms within r_loc and its empty sites within r_site of a hole are vacancies; duplicate sites of
           neighbouring groups are merged by NMS (r_nms)
"""
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, QhullError, cKDTree

BASIS = {"bcc": np.array([[0, 0, 0], [0.5, 0.5, 0.5]]),
         "fcc": np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])}
D1NN_REL = {"bcc": np.sqrt(3) / 2, "fcc": 1 / np.sqrt(2)}
R_HOLE_REL = {"bcc": np.sqrt(5) / 4, "fcc": 0.5}  # largest interstitial hole: tetrahedral (bcc), octahedral (fcc)
PAD = 6.0      # A of atoms around a block (or the box) so every hole inside has its whole tetrahedron
R_LOC = 6.0    # A, atoms used to fit the local lattice around a hole group
R_NMS = 2.0    # A, minimum separation between reported vacancies
LINK = 0.5     # A added to d1NN to group hole centers
N_FIT = 5      # mean-residual refinements of the local lattice translation
JITTER = 1e-6  # A, breaks the degeneracy of a perfect lattice
QHULL_TRIES = 3  # scipy 1.17 qhull fails ~1/100 calls at random on valid input; the same input then succeeds


def delaunay_threshold(a0, lattice="bcc"):
    """Midpoint between the largest interstitial hole of the perfect lattice and d1NN (A)."""
    return 0.5 * a0 * (R_HOLE_REL[lattice] + D1NN_REL[lattice])


def _circumcenters(pts, lo, hi, r_thr):
    """Holes with R > r_thr whose center lies in [lo, hi)."""
    for attempt in range(QHULL_TRIES):
        try:
            simplices = Delaunay(pts).simplices
            break
        except QhullError:
            if attempt == QHULL_TRIES - 1:
                raise
    tet = pts[simplices]
    A = tet[:, 1:] - tet[:, :1]
    ok = np.abs(np.linalg.det(A)) > 1e-8
    c = tet[ok, 0] + np.linalg.solve(A[ok], 0.5 * np.sum(A[ok] ** 2, axis=2)[..., None])[..., 0]
    R = np.linalg.norm(c - tet[ok, 0], axis=1)
    sel = (R > r_thr) & np.all((c >= lo) & (c < hi), axis=1)
    return c[sel], R[sel]


def _canonical(x):
    """Rows in lexicographic (x, y, z) order: results do not depend on the order of atoms or hole centers."""
    return x[np.lexsort(x.T[::-1])]


def _block_job(job):
    return _circumcenters(*job)


def void_centers(pos, L, r_thr, block=None, pad=PAD, mapper=map):
    """Hole centers in [0, L) and radii. block=None: one triangulation of the whole box; block=b: blocks of about b A
    triangulated independently (mapper: any map-like, e.g. a process pool's map). Both give the same holes: every
    block (or the box) takes the periodic images of the atoms within pad and keeps the holes centered inside it."""
    pos, L = np.asarray(pos, float), np.asarray(L, float)
    # canonical atom order: the jitter follows the atom, not its index or its block, and qhull sees the same input
    pos = _canonical(pos)
    pos = pos + np.random.default_rng(0).normal(0, JITTER, pos.shape)
    nb = np.ones(3, int) if block is None else np.maximum(np.round(L / block).astype(int), 1)
    shifts = np.array(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij")).reshape(3, -1).T * L
    jobs = []
    for idx in np.ndindex(*nb):
        lo = np.array(idx) * L / nb
        hi = np.where(np.array(idx) == nb - 1, L, (np.array(idx) + 1) * L / nb)
        pts = []
        for s in shifts[np.all((shifts < hi + pad) & (shifts + L > lo - pad), axis=1)]:
            q = pos + s
            pts.append(q[np.all((q > lo - pad) & (q < hi + pad), axis=1)])
        jobs.append((np.vstack(pts), lo, hi, r_thr))
    res = list(mapper(_block_job, jobs))
    radii = np.concatenate([r[1] for r in res])
    if np.any(radii >= pad):
        raise ValueError("hole radius reaches periodic pad; increase pad and repeat")
    return np.vstack([r[0] for r in res]), radii



def void_centers_widening(pos, L, r_thr, block=None, pad=PAD, mapper=map):
    """void_centers, doubling pad while a hole reaches it and 2 pad fits in half the box (large voids, e.g. a compact
    cluster of tens of vacancies); beyond that the ValueError propagates."""
    while True:
        try:
            return void_centers(pos, L, r_thr, block=block, pad=pad, mapper=mapper)
        except ValueError as e:
            if "periodic pad" not in str(e) or 2 * pad > np.min(L) / 2:
                raise
            pad *= 2

def nms(pts, score, L, r):
    """Greedy: by descending score, drop points closer than r to an accepted one."""
    keep = []
    if len(pts) == 0:
        return pts
    tree = cKDTree(pts, boxsize=L)
    dead = np.zeros(len(pts), bool)
    for i in np.argsort(-score, kind="stable"):
        if dead[i]:
            continue
        keep.append(i)
        dead[tree.query_ball_point(pts[i], r)] = True
    return pts[keep]


def local_lattice(pos, L, centers, a0, lattice="bcc", r_site=None, r_loc=R_LOC, r_nms=R_NMS, link=LINK, n_fit=N_FIT):
    """Empty sites of a cubic lattice fitted around each group of hole centers. r_site defaults to a0 + 0.45 A (up to
    2NN, so a split vacancy, whose atom sits halfway between two sites and covers the hole, is not lost)."""
    if len(centers) == 0:
        return np.zeros((0, 3))
    centers = _canonical(centers)  # group labels, hence which duplicate site NMS keeps, follow this order
    pos = _canonical(np.asarray(pos, float))
    basis = BASIS[lattice]
    d1nn = a0 * D1NN_REL[lattice]
    r_site = a0 + 0.45 if r_site is None else r_site
    ctree = cKDTree(centers, boxsize=L)
    _, lab = connected_components(ctree.sparse_distance_matrix(ctree, d1nn + link, output_type="coo_matrix"))
    atree = cKDTree(pos, boxsize=L)
    out = []
    for k in np.unique(lab):
        c = centers[lab == k]
        ref = c[0]
        cu = ref + (c - ref) - L * np.round((c - ref) / L)  # group not cut by the box
        mid = cu.mean(axis=0)
        rad = np.max(np.linalg.norm(cu - mid, axis=1))
        near = pos[atree.query_ball_point(np.mod(mid, L), rad + r_loc)]
        if len(near) == 0:
            raise ValueError("a hole has no crystal around it: a free surface or empty space in the box, or a wrong a0")
        near = mid + (near - mid) - L * np.round((near - mid) / L)
        # lattice translation: start at an atom, refine with the mean residual
        t = near[np.argmin(np.linalg.norm(near - mid, axis=1))]
        for _ in range(n_fit):
            f = (near - t) / a0
            rb = f[:, None] - basis[None] - np.round(f[:, None] - basis[None])
            r = rb[np.arange(len(f)), np.argmin(np.sum(rb ** 2, axis=2), axis=1)]
            t = t + a0 * r.mean(axis=0)
        # local lattice sites near the holes
        n = int(np.ceil((rad + r_site) / a0)) + 1
        g = np.arange(-n, n + 1)
        cc = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T
        base = t + a0 * np.round((mid - t) / a0)
        sites = base + (cc[:, None] + basis[None]).reshape(-1, 3) * a0
        dmin = cKDTree(cu).query(sites)[0]
        sites = sites[dmin < r_site]
        if len(sites) == 0:
            continue
        # each local atom goes to its nearest site of a larger local lattice
        gb = np.array(np.meshgrid(*[np.arange(-n - 3, n + 4)] * 3, indexing="ij")).reshape(3, -1).T
        big = base + (gb[:, None] + basis[None]).reshape(-1, 3) * a0
        _, idx = cKDTree(big).query(near)
        occ = np.zeros(len(big), int)
        np.add.at(occ, idx, 1)
        _, sidx = cKDTree(big).query(sites)
        out.append(np.mod(sites[occ[sidx] == 0], L))
    if not out:
        return np.zeros((0, 3))
    out = np.vstack(out)
    out = np.where(out >= L, out - L, out)  # np.mod(-1e-16, L) == L: a site on the box face breaks cKDTree(boxsize=L)
    return nms(out, np.zeros(len(out)), L, r_nms)  # neighbouring groups with slightly different translations repeat sites


def detect(pos, L, a0, lattice="bcc", block=None, pad=PAD, mapper=map, r_site=None, r_loc=R_LOC, r_nms=R_NMS,
           link=LINK, n_fit=N_FIT, thr_scale=1.0):
    """Vacancy sites (n, 3) of one periodic snapshot. thr_scale multiplies delaunay_threshold (parameter sweep only)."""
    pos = np.mod(pos, L)
    pos = np.where(pos >= L, 0.0, pos)
    c, _ = void_centers_widening(pos, L, thr_scale * delaunay_threshold(a0, lattice), block=block, pad=pad,
                                 mapper=mapper)
    return local_lattice(pos, L, c, a0, lattice, r_site=r_site, r_loc=r_loc, r_nms=r_nms,
                         link=link, n_fit=n_fit)
