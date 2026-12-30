"""Local mode of Site Balance Analysis: vacancies of a crystal that flowed, where no numbering holds for all of it.

Delaunay finds the holes, each group of them gets its own numbered patch, and the atoms around tell whether a site is empty. What one patch gets wrong does
not reach another. The count is an estimate: there is no balance of sites and atoms behind it. In a crystal that is only very hot it misses most vacancies.
Units: Angstrom. The crystal has to be scaled to a0, with its cube axes along the box."""
import numpy as np
from scipy.spatial import cKDTree

from . import _patch, delaunay, sba

# doubtful sites: least room (atoms) and distance to the closest atom (d1NN). 99 of 100 of the 144 vacancies of Fe compressed 6 to 10 % by MD are above
ROOM, GAP = 0.70, 0.60


def _patch_sites(x, L, centers, a0, lattice):
    """Empty sites near every group of holes, each in its own numbered patch."""
    d1, r_site, empty = a0 * delaunay.D1NN_REL[lattice], a0 + 0.45, [np.zeros((0, 3))]
    if len(centers) == 0:
        return empty[0]
    centers = delaunay._canonical(centers)
    lab, tree = sba._pieces(centers, L, d1 + delaunay.LINK), cKDTree(x, boxsize=L)
    order = np.argsort(lab, kind="stable")
    for at in np.split(order, np.flatnonzero(np.diff(lab[order])) + 1):
        c = centers[at]
        c = c - L * np.round((c - c[0]) / L)
        mid = c.mean(0)
        near = x[tree.query_ball_point(np.mod(mid, L), np.linalg.norm(c - mid, axis=1).max() + delaunay.R_LOC)]
        near = near - L * np.round((near - mid) / L)
        bonds, _, _ = _patch._oriented_bonds(near, c, a0, lattice, np.eye(3))
        num, inside, _ = _patch._labels(len(near), bonds, lattice)
        firm = inside & (np.bincount(bonds[0], minlength=len(near)) >= _patch.MIN_BONDS)
        firm = firm if firm.sum() >= _patch.K_FIT else inside
        s = _patch._reference(_patch._candidate_sites(num[inside], lattice), num[firm], near[firm], a0)
        free = np.ones(len(s), bool)
        free[cKDTree(s).query(near)[1]] = False
        free &= cKDTree(c).query(s)[0] < r_site
        empty.append(s[free])
    empty = sba._inbox(np.vstack(empty), L)
    return delaunay.nms(empty, np.zeros(len(empty)), L, delaunay.R_NMS)


def analyse(x, L, a0, lattice, crystal):
    """Vacancies and doubtful sites without numbering the crystal as a whole. crystal: what sba._crystal gave for x.

    A site is a vacancy if the atoms around say that it is empty (SOUND). Below that it is doubtful if there is still room for an atom: a vacancy whose
    neighbours moved into it, or free volume of a slipped zone. The other candidates are none."""
    (i, j, k, w, _), _ = crystal
    B, F, d1 = sba._bond_vectors(lattice), np.eye(3), a0 * delaunay.D1NN_REL[lattice]
    centers, _ = delaunay.void_centers_widening(x, L, delaunay.delaunay_threshold(a0, lattice))
    p, places = _patch_sites(x, L, centers, a0, lattice), sba._holes(x, L, B, F, a0, lattice, i, k)
    if len(p) and len(places):  # empty places that no patch has a site for
        places = places[cKDTree(p, boxsize=L).query(places)[0] > sba.SAME * d1]
    patch = np.r_[np.ones(len(p), bool), np.zeros(len(places), bool)]
    p = np.vstack([p, places])
    if len(p) == 0:
        return p, p
    sure, _, _ = sba._empty(p, x, L, B, F, F, a0, lattice, i, j, k, w, np.zeros(len(x), bool))
    gap = cKDTree(x, boxsize=L).query(p)[0] / d1
    keep = sure >= sba.SOUND
    return p[keep], p[patch & ~keep & (sba._room(p, x, L, a0, lattice) >= ROOM) & (gap >= GAP)]
