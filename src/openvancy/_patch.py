"""Numbered patch of a crystal: bonds between neighbours, integer coordinates of the atoms, and positions of the sites that follow the local deformation.

  bonds    every atom looks for its ideal neighbours (bcc 1NN + 2NN, fcc 1NN) with its own deformation gradient F, fitted to the bonds found (local
           roto-strain field, idea of Mason et al. 2021). If the axes of the box do not explain the bonds, the orientation of the crystal is measured
  labels   walking the reciprocal bonds from one atom gives every atom integer lattice coordinates (idea of Boleininger et al. 2025)
  sites    one affine fit for the whole patch if it explains the atoms as well as local ones, else local fits
Units: Angstrom. Written from the ideas in the papers; no code of those authors is used."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .delaunay import D1NN_REL

MATCH = 0.35   # d1NN, largest distance between an atom and the place where a neighbour expects it
N_ITER = 3     # rounds of bond search + fit of F
MIN_BONDS = 6  # bonds needed to fit F of an atom; with fewer it takes the mean F of its neighbours
MIN_SHARE = 0.8  # reciprocal bonds / pairs of atoms at neighbour distance; below it the orientation is measured
N_SEED = 24    # atoms used to measure the orientation
CUBIC = Rotation.create_group("O").as_matrix()
K_FIT = 64     # labelled atoms in the affine fit of a site: plateau 64-128; more atoms blur a curved field
STIFF = 1.5    # median residual of one affine fit / local fits; below it one fit places the sites as well or better


def _bond_vectors(lattice):
    """Ideal neighbours in half cells: bcc 8 1NN + 6 2NN, fcc 12 1NN. Row i and row -1-i are opposite."""
    g = np.array(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij")).reshape(3, -1).T
    n2 = np.sum(g ** 2, axis=1); odd = np.sum(g % 2, axis=1)
    return g[((n2 == 3) | ((n2 == 4) & (odd == 0))) if lattice == "bcc" else (n2 == 2)]


def _bonds(x, a0, lattice, F0):
    """Reciprocal bonds (i, j, bond index, residual in A) of the atoms x and their deformation gradients."""
    B = _bond_vectors(lattice) * 0.5 * a0; nb = len(B); tol = MATCH * a0 * D1NN_REL[lattice]
    tree = cKDTree(x); F = np.repeat(F0[None], len(x), axis=0)
    for it in range(N_ITER):
        d, j = tree.query(x[:, None] + np.einsum("nab,kb->nka", F, B), distance_upper_bound=tol)
        ok = np.isfinite(d)
        if it == N_ITER - 1:
            break
        w = ok.astype(float); dx = np.where(ok[..., None], x[np.where(ok, j, 0)] - x[:, None], 0.0)
        M = np.einsum("nk,ka,kb->nab", w, B, B); good = (ok.sum(1) >= MIN_BONDS) & (np.linalg.det(M) > 0.05 * a0 ** 6)
        G = np.repeat(F0[None], len(x), axis=0)
        G[good] = np.einsum("nka,kb,nbc->nac", dx[good], B, np.linalg.inv(M[good]))
        wn = w * good[np.where(ok, j, 0)]; s = wn.sum(1); poor = ~good & (s > 0)
        G[poor] = np.einsum("nk,nkab->nab", wn[poor], G[np.where(ok, j, 0)[poor]]) / s[poor, None, None]
        F = G
    i = np.repeat(np.arange(len(x)), nb); k = np.tile(np.arange(nb), len(x)); j, d, ok = j.ravel(), d.ravel(), ok.ravel()
    back = np.full((len(x), nb), -1); back[i[ok], k[ok]] = j[ok]
    ok[ok] = back[j[ok], nb - 1 - k[ok]] == i[ok]
    return i[ok], j[ok], k[ok], d[ok]


def _frame(u, v):
    """Right-handed orthonormal frames (columns) of the directions u and the planes (u, v)."""
    unit = lambda q: q / np.linalg.norm(q, axis=-1, keepdims=True)
    e, f = unit(np.broadcast_to(u, np.shape(v))), unit(np.cross(u, v))
    return np.stack([e, f, np.cross(e, f)], axis=-1)


def _orientation(x, holes, a0, lattice):
    """Rotation of the crystal (the equivalent one closest to the identity): every pair of neighbours of some atoms away
    from the holes proposes one, and the one that explains most neighbours of all of them wins."""
    B = _bond_vectors(lattice) * 0.5 * a0; d1 = a0 * D1NN_REL[lattice]; size = np.linalg.norm(B, axis=1); tol = MATCH * d1
    tree = cKDTree(x); far = np.argsort(-cKDTree(holes).query(x)[0], kind="stable")
    whole = tree.query_ball_point(x, 1.25 * size.max(), return_length=True) > len(B)  # not at the edge of the region
    seeds = far[whole[far]][:N_SEED]; best, rot = -1, np.eye(3)
    b1 = B[np.argmin(size)]; cb = B @ b1 / size / d1; pairs = _frame(b1, B[(cb > 0.3) & (cb < 0.9)])
    for i in seeds:
        v = x[tree.query(x[i], k=len(B) + 1)[1][1:]] - x[i]; cv = v @ v[0] / np.linalg.norm(v, axis=1) / np.linalg.norm(v[0])
        v2 = v[(cv > 0.2) & (cv < 0.95)]
        if len(v2) == 0:
            continue
        R = np.einsum("nab,mcb->nmac", _frame(v[0], v2), pairs).reshape(-1, 3, 3)
        R = R[np.argmin(np.minimum(tree.query(x[i] + np.einsum("nab,kb->nka", R, B))[0], tol).sum(1))]
        d, j = tree.query(x[i] + B @ R.T); ok = d < tol
        U, _, Vt = np.linalg.svd((x[j[ok]] - x[i]).T @ B[ok]); R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        hits = int((tree.query(x[seeds][:, None] + (B @ R.T)[None])[0] < tol).sum())
        if hits > best:
            best, rot = hits, R
    C = rot @ CUBIC
    return C[np.argmax(np.trace(C, axis1=1, axis2=2))]


def _oriented_bonds(x, holes, a0, lattice, F0):
    """_bonds from F0; if they leave out too many neighbour pairs, from the measured orientation when that finds more.
    Also the share of neighbour pairs explained and whether the measured orientation was used."""
    b = _bonds(x, a0, lattice, F0); reach = 1.2 * a0 * (1 if lattice == "bcc" else D1NN_REL[lattice]); tree = cKDTree(x)
    pairs = max(tree.count_neighbors(tree, reach) - len(x), 1)
    if len(b[0]) < MIN_SHARE * pairs:
        r = _bonds(x, a0, lattice, _orientation(x, holes, a0, lattice))
        if len(r[0]) > len(b[0]):
            return r, len(r[0]) / pairs, True
    return b, len(b[0]) / pairs, False


def _labels(n, bonds, lattice):
    """Integer coordinates (half cells) of the atoms in the largest connected piece of the bond graph, that mask, and the
    number of bonds that contradict them (0 in a crystal without dislocations or stacking faults)."""
    i, j, k, d = bonds; B = _bond_vectors(lattice)
    tree = minimum_spanning_tree(coo_matrix((d + 1e-3, (i, j)), shape=(n, n)).tocsr())
    _, comp = connected_components(tree, directed=False)
    big = np.argmax(np.bincount(comp)); inside = comp == big
    order, pred = breadth_first_order(tree, np.flatnonzero(inside)[0], directed=False)
    step = np.zeros((n, 3), int)
    key = i * n + j; o = np.argsort(key); kid = order[1:]; at = o[np.searchsorted(key[o], pred[kid] * n + kid)]
    step[kid] = B[k[at]]
    up = np.where(pred < 0, np.arange(n), pred)
    while np.any(up != up[up]):  # pointer jumping: sum of the steps up to the root
        step, up = step + step[up], up[up]
    lab = step
    e = inside[i] & inside[j]
    return lab, inside, int(np.any(lab[j[e]] - lab[i[e]] != B[k[e]], axis=1).sum()) // 2


def _candidate_sites(lab, lattice):
    """Lattice points (half cells) in the ball of the labels lab. Outside it there are no atoms to fit a site, and the
    extrapolated position can fall anywhere, also next to a hole."""
    lo, hi = lab.min(0), lab.max(0); mid = (lo + hi) / 2
    g = np.stack(np.meshgrid(*[np.arange(a, b + 1) for a, b in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3)
    rel = g - lab[0]
    g = g[np.all(rel % 2 == rel[:, :1] % 2, axis=1) if lattice == "bcc" else rel.sum(1) % 2 == 0]
    return g[np.sum((g - mid) ** 2, axis=1) <= np.max(np.sum((lab - mid) ** 2, axis=1)) + 1e-9]


def _site_positions(want, lab, x, a0):
    """Positions of the lattice sites want (half cells): weighted affine fit to the K_FIT nearest labelled atoms."""
    u = lab * 0.5 * a0; v = want * 0.5 * a0; k = min(K_FIT, len(u))
    d, j = cKDTree(u).query(v, k=k); h = np.maximum(d[:, -1:], a0) / 2
    w = np.exp(-(d / h) ** 2) + 1e-9
    P = np.concatenate([np.ones((len(v), k, 1)), u[j] - v[:, None]], axis=2)  # value at the site = constant term
    M = np.einsum("nk,nka,nkb->nab", w, P, P) + 1e-6 * np.eye(4)
    disp = x[j] - u[j]
    return v + np.linalg.solve(M, np.einsum("nk,nka,nkc->nac", w, P, disp))[:, 0]


def _reference(want, lab, x, a0):
    """Positions of the sites want from the stiffest reference that explains the atoms x: one affine fit for the whole region, or the
    local ones when they leave clearly smaller residuals (bent crystal). Atoms displaced by a relaxed wall or a stacking fault
    bend the local fits, not the affine one."""
    ones = lambda q: np.c_[np.ones(len(q)), q * 0.5 * a0]; coef = np.linalg.lstsq(ones(lab), x, rcond=None)[0]
    res = lambda y: np.median(np.linalg.norm(x - y, axis=1))
    if res(ones(lab) @ coef) <= STIFF * res(_site_positions(lab, lab, x, a0)):
        return ones(want) @ coef
    return _site_positions(want, lab, x, a0)
