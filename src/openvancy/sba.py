"""Site Balance Analysis (SBA): vacancies of a periodic crystal, numbering all its sites.

Units: Angstrom. Orthogonal periodic box [0, L); atom order is irrelevant. It needs no initial configuration, no empty space
around a vacancy and no undamaged ball around a cluster.

  bonds      every atom looks for its ideal neighbours (bcc 1NN + 2NN, fcc 1NN) with its own deformation gradient, fitted to
             the bonds found (local roto-strain field, idea of Mason et al. 2021). Where some are missing it also tries the
             gradients of the atoms around it and keeps the one that explains most bonds.
  strain     the axes of the box are scaled so that the crystal has no mean strain along them: from here on every distance is
             that of a crystal at rest. The positions that come out are those of the input.
  numbers    walking the bonds gives every atom integer lattice coordinates (neighbour connectivity instead of distances to
             a fixed reference, idea of Boleininger et al. 2025). The walk goes first where the crystal is farthest from any
             damage and enters the damage from all sides, so a cluster that closed, with the atoms of its two faces bonded to
             each other, keeps its missing layer.
  periods    a walk once around the box ends on the same atom with another number: the period of that axis, a lattice vector.
             The three periods M fix how many sites the box has, |det M| / 4 (bcc) or / 2 (fcc) in half cells, whatever the
             inside looks like, so vacancies minus atoms without a site = sites minus atoms, exactly.
  surfaces   around a dislocation the walks of two sides end in different numbers, which contradict each other along a surface
             that ends at it. It could be any surface that ends there: each one is made as small as it can be, so that few atoms
             have a number that contradicts the others.
  slips      where dislocations left the crystal slipped, both sides of such a surface are right: what the bonds across it add
             cancels. The numbers are changed along the rows that cross it, until they cross it nowhere: no site is then empty,
             and no atom left over, because of the slip.
  loops      each atom of a loop of interstitials has all its bonds, and what the bonds of its surface add does not cancel: it
             is the number of atoms in excess.
  places     position of a site: average lattice of the box plus the displacement of the atoms around it that have a number
             and no bad bond, one shift if it explains them as well as an affine fit, else the affine fit.
  holes      where an atom lacks a neighbour and there is none near, there is an empty place, whatever the numbers say. How
             sure it is that a place is empty, or a site, comes from the atoms around:
             how many lack a neighbour there, by their own bonds, and how much room there is. Both are measured where those
             atoms say that it is, because next to a dislocation a site can be far from it. In a stacking fault of fcc some
             neighbours are elsewhere, where the mirror image of the others would be, and they are looked for there.
  filling    one to one, around what is wrong: as many sites as possible and, among those ways, least squares. An atom can
             fill the site of its number, if it has one, or any one closer than REACH, but none that is empty beyond doubt,
             unless it has few bonds, and one of the two atoms of an interstitial only the site they share: so it does not
             disappear in an empty site through the atoms in between. They are two atoms closer than neighbours that have
             together the bonds of about one site.
             A hole that no site has is that of a doubtful empty site close to it, and if there is none, one more vacancy.
  pairs      if no atom without a site is around, every empty site is a vacancy: only a site and an atom can be wrong together.
             If there is one, an empty site that does not look empty is no vacancy, and that atom no interstitial: both are
             taken out, which leaves the balance as it was. And an interstitial in contact with an empty site fills it.
             `warnings` says where any of this happened, and where it is doubtful.

The balance is certain when the number of sites that most walks around the box give agrees with the volume of the cells of the
atoms, an independent measure. What it does not fix is how many pairs of a vacancy and an interstitial there are: `warnings`
says where that is doubtful.
Written from the ideas in the papers; no code of those authors is used.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import (breadth_first_order, connected_components, maximum_flow, min_weight_full_bipartite_matching,
                                  minimum_spanning_tree)
from scipy.spatial import cKDTree

from .delaunay import BASIS, D1NN_REL, _canonical
from ._patch import K_FIT, MATCH, MIN_BONDS, _bond_vectors, _orientation

WIDE = 1.5       # longest ideal bond; farthest atom that can be a neighbour in a strongly deformed crystal
ROUNDS = 12      # of the search for bonds; it ends before if nothing changes
STRAIN = 0.03    # mean strain along an axis of the box; if it is more, the bonds are looked for again without it
# d1NN, farthest atom that can fill a site: the point of the crystal farthest from all sites is at 0.646 (bcc) or 0.707
# (fcc), plus 0.05 for the vibration. The closest atom to a vacancy is at 0.8-1.0, at 0.5 if it is split between two sites
REACH = {"bcc": 0.70, "fcc": 0.76}
TOL = 0.3        # d1NN, an atom farther than this from its site counts as displaced
AROUND = 2.5     # d1NN, atoms this close to something wrong take part in the filling; a site and an atom, in taking pairs out
STIFF = 2.0      # misfit of one shift / of an affine fit around a site; below it the shift places the site
SHARE = 0.02     # periods that fewer walks than this give are not considered: there would be too many combinations
VOLUME = 0.3     # error of the number of sites that the volume gives, in units of what one wrong period changes
# the two atoms of an interstitial: how far apart (d1NN, at most 0.91 in cascades), and over the bonds of a site, those that
# they have together (at most 1.25 in 3700 interstitials of all shapes, 2 if they are sound) and those that one atom halfway
# between them would have (at least 0.7 in 1735 of 1737)
SPLIT, SHARED, WHOLE = 0.95, 1.25, 0.7
MIDDLE = 0.4     # d1NN, MATCH of the atom halfway: 0.35 off a site if one of the two is in the widest hole (octahedral, fcc)
# surfaces where the numbers contradict each other by a jump b. A bond V across one adds b.V atoms in excess. In a loop of
# interstitials they add up, in a slip b is in the plane and they cancel. PURE: how much is left, over what they add without
# their signs: 0.8-0.9 in a loop as a rule, at least 0.33 if it is hot or a slip crosses it; 0.02 in a slip, at most 0.27 with
# a loop in it. ONE: share of the bonds around with the same jump, at least 0.9 in both, at most 0.8 in a turned core. PART: of
# the jump, what the crystal has made across the surface: at most 0.135 in a slip; 0.2 or more in a loop with atoms in empty
# sites
PURE, ONE, PART = 0.5, 0.9, 0.17
# How sure it is that a place is empty: the share of the atoms around that lack a neighbour there, by their own bonds, plus half
# of the room that an atom would have there, in atoms (ROOM at most). An atom lacks one there if the place is closer than THERE
# (d1NN) to where that neighbour should be. A site next to a dislocation is not known well: it first goes to the mean of what
# the atoms around say, those that say something closer than WANT to it. Next to atoms without a site, 26 of 4723 vacancies were
# below SOUND, and 22 of 2374 other empty sites above it, 6 of them above CLEAR, beyond doubt. A place between FAINT and SOUND
# is told
WANT, THERE, ROOM, FAINT, SOUND, CLEAR = 0.55, 0.35, 2, 1.2, 1.3, 1.4
# d1NN, rms distance from the neighbours of an interstitial to where those of a site would be, once the strain around it is
# taken out. A sound one has all its neighbours and less than this: 79 of 93 next to a closed platelet of vacancies, and none of
# 2132 that look like one in a molten or turned zone. It says nothing about the places around, because the site that its two
# atoms share is between them
SHARP = 0.15
SMALL = 0.75     # d1NN, an empty place has no atom closer than this
SAME = 0.7       # d1NN, two empty places closer than this are one: at most 0.7 in 8500 like that, at least 0.8 in 10 of two
# d1NN, an empty site farther than this from where the atoms around say that it is goes there: next to a loop that place is the
# best one, but in the wall of a void, which is relaxed, the site is. Deep in a void a single atom of the wall may say it, and the
# site stays if it is an empty place itself, see SMALL
APART = 0.4
HOLD = 0.4       # d1NN, an atom closer than this to an empty site is on it
# d1NN, an atom without a site closer than CONTACT to an empty one fills it, if it is less sure than LONE that this one is
# empty: 45 of 47 like that were no vacancy, and 3 of 19 of the others. A vacancy closer than CLOSE to one is told: no real
# frame has any
CONTACT, LONE, CLOSE = 0.87, 1.55, 1.5
# price of the area of a surface where the numbers contradict each other, and how many bonds away from it the atoms are whose
# numbers can move at a time: see _smallest()
AREA, NEAR = 0.2, 4
CHUNK = 400000   # vectors matched at a time (memory)


def _inbox(x, L):
    y = np.mod(x, L)
    return np.where(y >= L, y - L, y)


def _gap(d, L):
    """Length of the difference vectors d, to the closest image."""
    return np.linalg.norm(d - L * np.rint(d / L), axis=-1)


def _link(lattice, a0):
    """Distance up to which two sites are neighbours."""
    return 1.2 * a0 * (1 if lattice == "bcc" else D1NN_REL[lattice])


# ------------------------------------------------------------------------------------------------------------------ bonds

def _neighbours(x, L, r, who=None):
    """Atoms j closer than r to every atom i (only those in `who`, if given): i, j, image of j and vector from i to it."""
    tree = cKDTree(x, boxsize=L)
    if who is None:
        p = tree.query_pairs(r, output_type="ndarray").astype(np.int64)
        i, j = np.r_[p[:, 0], p[:, 1]], np.r_[p[:, 1], p[:, 0]]
    else:
        near = tree.query_ball_point(x[who], r)
        i, j = np.repeat(who, [len(q) for q in near]), np.concatenate([np.asarray(q, np.int64) for q in near])
        i, j = i[i != j], j[i != j]
    d = x[j] - x[i]
    w = -np.rint(d / L).astype(np.int64)
    return i, j, w, d + w * L


def _match(of, d, G, V, tol, m):
    """Neighbour closest to every ideal bond V of m atoms with gradients G (one for all, or one each), -1 if none is within
    tol, and its misfit. d: vectors to the neighbours; of: whose neighbour each one is."""
    nb, g = len(V), V @ G.T if G.ndim == 2 else np.einsum("nab,kb->nka", G, V)
    at, miss = np.full(m * nb, -1), np.full(m * nb, np.inf)
    for c in np.array_split(np.arange(len(d)), max(1, len(d) // CHUNK)):
        if G.ndim == 2:  # a matrix product is several times faster
            s = np.maximum(np.sum(d[c] ** 2, axis=1)[:, None] - 2 * d[c] @ g.T + np.sum(g ** 2, axis=1), 0)
        else:
            s = np.sum((d[c][:, None] - g[of[c]]) ** 2, axis=2)
        k = s.argmin(1)
        s = np.sqrt(s[np.arange(len(c)), k])
        ok = s < tol
        c, s, key = c[ok], s[ok], of[c[ok]] * nb + k[ok]
        o = np.lexsort((s, key))
        o = o[np.diff(key[o], prepend=-1) > 0]
        o = o[s[o] < miss[key[o]]]
        at[key[o]], miss[key[o]] = c[o], s[o]
    return at.reshape(m, nb), miss.reshape(m, nb)


def bonds(x, L, a0, lattice, F0=None):
    """Reciprocal bonds in both directions, ordered by i: i, j, k (which ideal bond), w (image of j) and misfit (A).
    F0: gradient to start from (default: undeformed crystal along the axes of the box)."""
    B = _bond_vectors(lattice)
    V, nb, n = B * 0.5 * a0, len(B), len(x)
    tol, back = MATCH * a0 * D1NN_REL[lattice], nb - 1 - np.arange(nb)
    F0 = np.eye(3) if F0 is None else np.asarray(F0, float)
    longest = np.linalg.norm(V @ F0.T, axis=1).max()
    to, image, vec = np.full((n, nb), -1), np.zeros((n, nb, 3), np.int64), np.zeros((n, nb, 3))
    miss = np.full((n, nb), np.inf)
    F, fitted, before = np.repeat(F0[None], n, axis=0), np.zeros(n, bool), None

    def keep(who, at, m, j, w, d):
        ok = at >= 0
        p = np.where(ok, at, 0)
        to[who], miss[who] = np.where(ok, j[p], -1), m
        image[who], vec[who] = np.where(ok[..., None], w[p], 0), np.where(ok[..., None], d[p], 0.0)

    def mutual():
        ok = to >= 0
        return ok & (to[np.where(ok, to, 0), back] == np.arange(n)[:, None])

    i, j, w, d = _neighbours(x, L, longest + tol)
    if len(i):
        keep(slice(None), *_match(i, d, F0, V, tol, n), j, w, d)
    for turn in range(ROUNDS):
        both = mutual()
        full = both.all(1)
        need, state = np.flatnonzero(~full), to[~full].tobytes()
        if len(need) == 0 or state == before or turn > 2 and not full.any():  # all found, nothing changes, or not a crystal
            break
        before, m = state, len(need)
        i, j, w, d = _neighbours(x, L, WIDE * longest, need)
        if len(i) == 0:
            break
        of = np.searchsorted(need, i)
        # gradient of the atoms concerned, from the bonds they have
        fit = np.unique(np.r_[need, j])
        fit = fit[~(full[fit] & fitted[fit])]
        have = (to[fit] >= 0).astype(float)
        M = np.einsum("nk,ka,kb->nab", have, V, V)
        good = (have.sum(1) >= MIN_BONDS) & (np.linalg.det(M) > 0.05 * a0 ** 6)
        F[fit], fitted[fit] = F0, good
        F[fit[good]] = np.einsum("nka,kb,nbc->nac", vec[fit[good]], V, np.linalg.inv(M[good]))
        # how much each gradient is worth: the reciprocal bonds of its atom, less their misfit
        got = both.sum(1)
        worth = got - 0.5 * np.where(both, miss, 0).sum(1) / np.maximum(got, 1) / tol
        value = np.where(np.linalg.norm(d, axis=1) < 1.25 * longest, np.where(fitted & (got > 0), worth, 0.0)[j], 0.0)

        def mean(q):
            s = np.stack([np.bincount(of, q * F[j, a, b], minlength=m) for a in range(3) for b in range(3)], axis=1)
            total = np.bincount(of, q, minlength=m)
            return (s / np.maximum(total, 1e-9)[:, None]).reshape(m, 3, 3), total > 0

        o = np.lexsort((-value, of))
        o = o[np.diff(of[o], prepend=-1) > 0]
        best, some = np.repeat(F0[None], m, axis=0), np.zeros(m, bool)
        best[of[o]], some[of[o]] = F[j[o]], value[o] > 0
        tries = [(F[need], fitted[need]), mean(value), mean(value * full[j]), (best, some), (F0, np.ones(m, bool))]
        score, at, near = np.full(m, -np.inf), np.full((m, nb), -1), np.full((m, nb), np.inf)
        for G, use in tries:
            a, q = _match(of, d, G, V, tol, m)
            s = np.where(use, (a >= 0).sum(1) - np.where(a >= 0, q, 0).sum(1) / tol / (nb + 1), -np.inf)
            better = s > score + 1e-9
            score[better], at[better], near[better] = s[better], a[better], q[better]
        keep(need, at, near, j, w, d)
    i, k = np.nonzero(mutual())
    return i, to[i, k], k, image[i, k], miss[i, k]


def _crystal(x, L, a0, lattice, F0):
    """bonds() and which atoms have all of them. It starts from the axes of the box; if fewer than half of the atoms have all
    their neighbours that way, also from the measured orientation, and keeps the one that explains more atoms."""
    q, nb = bonds(x, L, a0, lattice, F0), len(_bond_vectors(lattice))
    full = np.bincount(q[0], minlength=len(x)) == nb
    if F0 is None and full.mean() < 0.5:
        odd = x[cKDTree(x, boxsize=L).query_ball_point(x, _link(lattice, a0), return_length=True) != nb + 1]
        r = bonds(x, L, a0, lattice, _orientation(x, odd if len(odd) else np.zeros((1, 3)), a0, lattice))
        more = np.bincount(r[0], minlength=len(x)) == nb
        if more.sum() > full.sum():
            return r, more
    return q, full


# ------------------------------------------------------------------------------------------------------ numbers and periods

def _walk(tree, root, i, j, k, w, B):
    """Number (half cells) and image of every atom: sum of the bonds along the tree from the root."""
    n = tree.shape[0]
    order, before = breadth_first_order(tree, root, directed=False)
    key, kid = i * n + j, order[1:]
    o = np.argsort(key)
    at = o[np.searchsorted(key[o], before[kid].astype(np.int64) * n + kid)]
    step, up = np.zeros((n, 6), np.int64), np.where(before < 0, np.arange(n), before)
    step[kid, :3], step[kid, 3:] = B[k[at]], w[at]
    while np.any(up != up[up]):  # pointer jumping
        step, up = step + step[up], up[up]
    return step[:, :3], step[:, 3:]


def _adjugate(M):
    """Adjugate and determinant of an integer matrix, exact (int64 is enough for boxes of a million cells along each axis)."""
    a, b, c = M.T
    A = np.stack([np.cross(b, c), np.cross(c, a), np.cross(a, b)])
    return A, int(A[0] @ a)


def _lattice_vector(q, lattice):
    """The one closest to q (half cells)."""
    g = np.rint(q) + np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    g = g[np.all(g % 2 == g[:, :1] % 2, axis=1) if lattice == "bcc" else g.sum(1) % 2 == 0]
    return g[np.argmin(np.linalg.norm(g - q, axis=1))].astype(np.int64)


def _turns(B, i, j, k, w, atoms):
    """For every axis, the lattice vectors that the walks once around the box give, most frequent first, and the share of the
    walks that gives each. The walks go through the largest piece of `atoms`."""
    n, e = len(atoms), atoms[i] & atoms[j]
    g = coo_matrix((np.ones(e.sum(), np.int8), (i[e], j[e])), shape=(n, n)).tocsr()
    piece = connected_components(g, directed=False)[1]
    piece = atoms & (piece == np.argmax(np.bincount(piece[atoms])))
    e &= piece[i]
    lab, W = _walk(g, np.flatnonzero(piece)[0], i[e], j[e], k[e], w[e], B)
    turn, jump = W[i[e]] + w[e] - W[j[e]], lab[i[e]] + B[k[e]] - lab[j[e]]
    found = []
    for u in np.eye(3, dtype=np.int64):
        v, c = np.unique(np.vstack([jump[np.all(turn == u, axis=1)], -jump[np.all(turn == -u, axis=1)]]), axis=0,
                         return_counts=True)
        c = c / max(c.sum(), 1)
        o = np.argsort(-c, kind="stable")
        o = o[c[o] >= SHARE]
        found.append((v[o], c[o]))
    return found


def periods(x, L, a0, lattice, i, j, k, w):
    """Periods M of the box (columns, half cells), the votes for its number of sites (chance that three walks around the box,
    one along each axis, give it), whether the crystal goes around each axis, and whether that number is certain. M is None
    if this is not a crystal.

    In a crystal that slipped the walks do not all give the same periods: they differ by Burgers vectors, and mixing walks of
    the two sides of a slip can give a wrong number of sites. A second measure, that does not use the walks, tells: the volume
    of the cell of an atom, averaged over the atoms with all their bonds. It does not depend on how the crystal is turned or
    waved. In units of what one wrong period changes, its error is 0.02, 0.1-0.2 if a tenth of the atoms lack bonds, and up to
    one if half of them do. The number chosen is the one with most votes, each weighted by how near the volume it is.

    Two wrong periods together can change the number much less than one. It happens between two grains, where the walks end in
    many different ways and none has many votes. So the number is certain only if it has most votes and agrees with the volume
    within half of the smallest change.

    The walks go through the atoms with all their bonds. If they do not go around the box (it happens with more than a tenth
    of the sites empty), those that lack one bond join them, then those that lack two, and so on."""
    B, n = _bond_vectors(lattice), len(x)
    V, d, got = B * 0.5 * a0, x[j] - x[i] + w * L, np.bincount(i, minlength=n)
    full = got == len(B)
    if not full.any():
        return None, 0.0, np.zeros(3, bool), False
    G = np.einsum("nka,kb->nab", d[full[i]].reshape(-1, len(B), 3), V) / np.sum(V[:, 0] ** 2)  # gradient of every atom
    volume = np.prod(2 * L / a0) / np.abs(np.linalg.det(G)).mean()
    for least in range(len(B), MIN_BONDS - 1, -1):
        found = _turns(B, i, j, k, w, got >= least)
        around = np.array([len(c) > 0 for _, c in found])
        if around.all():
            break
    # along an axis that they do not go around, the average cell
    cell = np.linalg.solve(G.mean(0), np.diag(2 * L / a0))
    (p, f), (q, g), (r, h) = [t if ok else (_lattice_vector(cell[:, a], lattice)[None], np.ones(1))
                              for a, (t, ok) in enumerate(zip(found, around))]
    det = np.abs(np.cross(p[:, None], q[None]).reshape(-1, 3) @ r.T)
    chance = np.outer(np.outer(f, g), h)
    sites, at = np.unique(det, return_inverse=True)
    votes = np.bincount(at.ravel(), chance.ravel()) * (sites > 0)

    def matrix(chance):
        a, c = np.unravel_index(np.argmax(chance), chance.shape)
        return np.stack([p[a // len(q)], q[a % len(q)], r[c]], axis=1)

    # what one wrong period changes. If the crystal slipped, the box is a little tilted to it, and a bond that lies along the
    # planes changes the number a little too: that does not count to choose, but it does to be certain
    change, off = np.abs(_adjugate(matrix(chance))[0] @ B.T), np.abs(sites - volume)
    plane = change[change > change.max(1, keepdims=True) / 5].min()
    best = np.argmax(votes * np.exp(-0.5 * (off / plane / VOLUME) ** 2))
    if votes[best] == 0:
        return None, 0.0, np.zeros(3, bool), False
    return (matrix(np.where(det == sites[best], chance, -1)), float(votes[best]), around,
            bool(around.all() and off[best] < change[change > 0].min() / 2
                 and votes[best] > np.delete(votes, best).max(initial=0)))


class Sites:
    """The sites of the box: lattice points up to the periods M (columns, half cells)."""

    def __init__(self, M, lattice):
        self.M = M
        self.adj, self.det = _adjugate(M)
        corner = np.array(list(np.ndindex(2, 2, 2))) @ M.T
        self.lo, self.shape = corner.min(0), np.ptp(corner, axis=0) + 1
        g = np.stack(np.meshgrid(*[np.arange(q) for q in self.shape], indexing="ij"), axis=-1).reshape(-1, 3) + self.lo
        g = g[np.all(g % 2 == g[:, :1] % 2, axis=1) if lattice == "bcc" else g.sum(1) % 2 == 0]
        self.lab = g[np.all(self._home(g) == g, axis=1)]
        self.table = np.full(np.prod(self.shape), -1)
        self.table[self._key(self.lab)] = np.arange(len(self.lab))
        if len(self.lab) * (4 if lattice == "bcc" else 2) != abs(self.det):
            raise RuntimeError(f"{len(self.lab)} sites for the periods {M.tolist()}")

    def _home(self, lab):
        """The same site inside the cell of the periods (integers, exact)."""
        return lab - (np.sign(self.det) * (lab @ self.adj.T) // abs(self.det)) @ self.M.T

    def _key(self, lab):
        return np.ravel_multi_index((lab - self.lo).T, self.shape)

    def index(self, lab):
        return self.table[self._key(self._home(lab))]


# ------------------------------------------------------------------------------------------------------ places and filling

class Places:
    """Positions of the sites: average lattice of the box plus the displacement of the atoms `firm` around the site."""

    def __init__(self, x, L, M, lab, W, firm, a0, slips=()):
        self.L, self.a0, self.H, self.slips = L, a0, np.diag(L) @ np.linalg.inv(M), slips
        y = lab[firm] @ self.H.T
        self.u = x[firm] + W[firm] * L - y
        self.shift = np.median(self.u, axis=0)
        self.y = _inbox(y, L)
        self.tree = cKDTree(self.y, boxsize=L)

    def __call__(self, lab):
        """Positions in the box."""
        if len(lab) == 0:
            return np.zeros((0, 3))
        v = lab @ self.H.T
        d, j = self.tree.query(_inbox(v, self.L), k=np.arange(1, min(K_FIT, len(self.y)) + 1))
        e, u = self.y[j] - v[:, None], self.u[j]
        for b in self.slips:  # across a slip the displacement jumps by b: all as seen from the closest atom in the row along b
            h, t = self.H @ b, np.array([-1, 1, -2, 2, -3, 3])
            r, q = self.tree.query(_inbox((v[:, None] + t[:, None] * h).reshape(-1, 3), self.L))
            r, q = r.reshape(-1, len(t)) < 0.1 * self.a0, q.reshape(-1, len(t))
            side = np.where(r.any(1)[:, None], self.u[q[np.arange(len(q)), r.argmax(1)]], u[:, 0])
            u = u - np.rint((u - side[:, None]) @ h / (h @ h))[..., None] * h
        P = np.concatenate([np.ones((*d.shape, 1)), e - self.L * np.rint(e / self.L)], axis=2)

        def fit(g):
            A = np.einsum("nk,nka,nkb->nab", g, P, P) + 1e-6 * np.eye(4)
            return np.linalg.solve(A, np.einsum("nk,nka,nkc->nac", g, P, u))

        one = np.median(np.linalg.norm(u - self.shift, axis=2), axis=1)
        bent = np.median(np.linalg.norm(u - P @ fit(np.ones(d.shape)), axis=2), axis=1)
        near = fit(np.exp(-(2 * d / np.maximum(d[:, -1:], self.a0)) ** 2) + 1e-9)[:, 0]
        return _inbox(v + np.where((one > STIFF * bent)[:, None], near, self.shift), self.L)


def _straighten(x, L, H, S, lab, site, atoms, b):
    """Where the crystal slipped by b, the walks of its two sides meet along a surface that is not flat. A row of atoms along b
    that crosses it and comes back is numbered from one side, then from the other, and then from the first one again. At one
    crossing the crystal goes one step b farther than the numbers (two atoms b apart have the same number, or there is a
    vacancy without a number), at the other one step less (a number is missing and there is no room for it). Here the numbers of
    the atoms from the first one back to the other one move by b, and the slip leaves no trace. Only the crossings at `atoms`.
    It changes lab and site."""
    h, order, moved = H @ b, np.argsort(site, kind="stable"), {}
    first = np.searchsorted(site[order], np.arange(len(S.lab) + 1))
    after = {way: S.index(S.lab + way * b) for way in (1, -1)}

    def at(s):
        return moved[s] if s in moved else order[first[s]:first[s + 1]].tolist()

    def steps(p, q):
        """How many times b it is from the atom p to q, nan if q is not in its row."""
        d = x[q] - x[p]
        d = d - L * np.rint(d / L)
        t = d @ h / (h @ h)
        return t if np.linalg.norm(d - t * h) < 0.75 * np.linalg.norm(h) else np.nan

    def beyond(p, way):
        """The atoms with the next number in the row of p, on its side of the slip; and if there is one of the other side, how
        many steps more than the numbers the crystal goes to it. Empty places, and atoms that are not in the place of their
        number (interstitials), are passed over."""
        s, room = after[way][site[p]], 1
        while s != site[p]:
            more = {a: way * steps(p, a) - room for a in at(s)}
            same = [a for a in more if abs(more[a]) < 0.5]
            for a in more:
                if more[a] > 0.5 - room and a not in same:
                    return same, more[a]
            if same:
                return same, 0
            s, room = after[way][s], room + 1
        return [], 0

    def run(p):
        """The atoms of the row from p back that are on its side, up to where a number has no room; none if that is nowhere."""
        found = [p]
        while True:
            same, more = beyond(found[-1], -1)
            if more or not same or same[-1] in found:
                return found if more < 0 else []
            found += same

    for p in atoms.tolist():
        if not any(steps(p, q) > 0.5 for q in at(site[p])):
            same, more = beyond(p, 1)
            if more <= 0 or same:
                continue
        for a in run(p):
            moved[site[a]] = [c for c in at(site[a]) if c != a]
            lab[a] -= b
            site[a] = after[-1][site[a]]
            moved[site[a]] = at(site[a]) + [a]


def _smallest(lab, jump, i, j, V):
    """Where the walks from two sides meet, their numbers contradict each other along a surface that ends at a dislocation. It
    can be any surface that ends there: if the numbers of all the atoms next to one side of it move by its jump b, it passes on
    the other side of them. Here every surface is made as small as it can be: which atoms move is a minimum cut of the graph of
    the bonds (Kolmogorov and Zabih 2004). A bond V that is wrong by b costs |b.V|, which is what counts the sites without an
    atom, or with two, that the surface makes, plus a little for its area. It changes lab. Of every bond, once: its two atoms,
    its vector and how much its numbers are wrong."""
    v2, jump, last = float(V[0] @ V[0]), jump.copy(), {}

    def price(J, V):
        return np.rint(100 * (np.abs(np.sum(J * V, axis=1)) / v2 + AREA * np.sqrt(np.sum(J ** 2, axis=1) / v2))).astype(int)

    moved = True
    while moved:
        moved, far = False, np.sum(jump ** 2, axis=1)
        there = np.unique(jump[(far > 0) & (far <= 4 * v2)], axis=0)
        for g in np.unique(np.vstack([there, -there]), axis=0):
            on = np.flatnonzero((np.abs(jump @ g) > 0.6 * (g @ g)) & (far <= 9 * v2))
            old, last[tuple(g)] = last.get(tuple(g)), (on, jump[on])
            if len(on) == 0 or old is not None and np.array_equal(old[0], on) and np.array_equal(old[1], jump[on]):
                continue
            part = np.zeros(len(lab), bool)
            part[i[on]] = part[j[on]] = True
            for _ in range(NEAR):
                a, c = part[i], part[j]
                part[i[c]] = part[j[a]] = True
            q, nodes, name = np.flatnonzero(part[i] | part[j]), np.flatnonzero(part), np.full(len(lab), -1)
            name[nodes] = np.arange(len(nodes))
            a, c, J, s, t = name[i[q]], name[j[q]], jump[q], len(nodes), len(nodes) + 1
            now, first, second = price(J, V[q]), price(J + g, V[q]), price(J - g, V[q])  # as it is, if i moves, if j moves
            # what each atom gains or loses by moving alone, and what two of them lose if only one moves
            both, i_only, j_only = (a >= 0) & (c >= 0), c < 0, a < 0
            gain = np.r_[(first - now)[both], (now - first)[both], (first - now)[i_only], (second - now)[j_only]]
            pull = np.bincount(np.r_[a[both], c[both], a[i_only], c[j_only]], gain, s)
            up, down, e = np.flatnonzero(pull > 0), np.flatnonzero(pull < 0), np.maximum(first + second - 2 * now, 0)[both]
            if len(down) == 0:
                continue
            G = coo_matrix((np.r_[e, pull[up], -pull[down]], (np.r_[a[both], np.full(len(up), s), down],
                                                              np.r_[c[both], up, np.full(len(down), t)])), shape=(t + 1, t + 1))
            G = G.tocsr().astype(np.int32)
            G.eliminate_zeros()
            left = (G - maximum_flow(G, s, t).flow).tocsr()
            left.data[left.data < 0] = 0
            left.eliminate_zeros()
            to = breadth_first_order(left.T.tocsr(), t, directed=True, return_predecessors=False)
            move = np.zeros(len(lab), int)
            move[nodes[to[to < s]]] = 1
            new = J + (move[i[q]] - move[j[q]])[:, None] * g
            if price(new, V[q]).sum() < now.sum():
                lab += move[:, None] * g
                jump[q], moved = new, True


def _surfaces(x, L, H, reach, B, i, j, k, w, jump, on):
    """The surfaces where the walks from two sides meet, made of the bonds `on` (in both directions), those between atoms whose
    numbers contradict each other by a jump. All the bonds of one have the same jump b, the Burgers vector of the dislocation
    around it, or the opposite one, seen from the other side. H: half cells to Angstrom.
    Of every bond: its surface (-1: none), and whether what the bonds of the surface add closer than reach cancels. Of every
    surface: b, whether it is a slip and whether it is of a loop of interstitials: see PURE. In both, nearly all the bonds `on`
    around, up to twice as far, are of the surface; those of other loops do not count."""
    on, of, flat = np.flatnonzero(on), np.full(len(i), -1), np.zeros(len(i), bool)
    i, j, k, w, jump = i[on], j[on], k[on], w[on], jump[on]
    back = jump @ np.array([10 ** 6, 10 ** 3, 1]) < 0
    b, name = np.unique(np.where(back[:, None], -jump, jump), axis=0, return_inverse=True)
    extra, h = np.sum(jump * B[k], axis=1) / np.sum(B[:, 0] ** 2), jump @ H.T
    one, which = np.zeros(len(i), int), []
    for z in range(len(b)):
        q = np.flatnonzero(name.ravel() == z)
        atoms, p = np.unique(i[q], return_inverse=True)
        near = _near(x[atoms], L, reach)
        one[q] = len(which) + connected_components(near, directed=False)[1][p]
        which += [z] * (one[q].max() + 1 - len(which))
        cancels = np.abs(near @ np.bincount(p, extra[q])) <= PURE * (near @ np.bincount(p, np.abs(extra[q])))
        flat[on[q]] = cancels[p] & cancels[np.searchsorted(atoms, j[q])]
    of[on], count = one, np.bincount(one)
    total, size = np.bincount(one, extra), np.bincount(one, np.abs(extra))
    loop, atoms = total > PURE * size, np.unique(i)
    around = _pieces(x[atoms], L, 2 * reach)[np.searchsorted(atoms, i)]
    share = count / (np.bincount(around, ~loop[one])[around[np.unique(one, return_index=True)[1]]] + count * loop)
    part = np.bincount(one, np.sum((B[k] @ H.T - (x[j] - x[i] + w * L)) * h, axis=1) / np.sum(h ** 2, axis=1)) / count
    return of, flat, b[which], (share > ONE) & (np.abs(total) <= PURE * size) & (part < PART), (share > ONE) & loop


def _fill(sites, atoms, L, own, reach, half, tol, shut, loose):
    """Atom of every site, -1 if none, and whether an atom could fill it: as many sites as possible and, among those ways, least
    squares. Atoms fill sites closer than reach and, at any distance, the one of their number (own, -1: none). One of the two
    atoms of an interstitial (half) cannot fill a site if another one is closer to it by tol. Only the loose atoms can fill the
    sites that are shut."""
    n, m = len(sites), len(atoms)
    if n == 0 or m == 0:
        return np.full(n, -1), np.zeros(n, bool)
    p = cKDTree(sites, boxsize=L).sparse_distance_matrix(cKDTree(atoms, boxsize=L), reach, output_type="coo_matrix")
    least = np.full(m, np.inf)
    np.minimum.at(least, p.col, p.data)
    ok = (~half[p.col] | (p.data < least[p.col] + tol)) & (~shut[p.row] | loose[p.col])
    p = coo_matrix((p.data[ok], (p.row[ok], p.col[ok])), shape=(n, m))
    a = np.flatnonzero(own >= 0)
    a = a[~shut[own[a]] | loose[a]]
    a = a[~np.isin(own[a] * m + a, p.row.astype(np.int64) * m + p.col)]
    # one dummy atom per site, dearer than all the others together. A cost of zero would be no edge, so one is added
    dummy, price = np.arange(n), np.full(n, (reach ** 2 + 1) * (n + 1) + 1)
    row, col = np.r_[p.row, own[a], dummy], np.r_[p.col, a, m + dummy]
    cost = np.r_[p.data ** 2 + 1, np.full(len(a), reach ** 2 + 1), price]
    row, col = min_weight_full_bipartite_matching(coo_matrix((cost, (row, col)), shape=(n, m + n)).tocsr())
    of = np.empty(n, int)
    of[row] = col
    return np.where(of < m, of, -1), np.bincount(p.row, minlength=n) > 0


def _halves(x, L, a0, lattice, i, j, k, w, hole, rest):
    """Which atoms are one of the two of an interstitial, whatever the numbers say: they are close, they have the bonds of about
    one site between them, and one atom halfway would have most of its bonds. The last condition leaves out the atoms of a
    stacking fault or of a dislocation, which have few bonds because their neighbours are elsewhere. And which are of a sound
    one: see SHARP. hole: empty sites; a bond that points to one is not missing. rest: scale of the axes that takes their
    strain out. If the crystal is stretched, the two are as close as this in it at rest; if it is compressed, as it is."""
    B, n, d1, tree = _bond_vectors(lattice), len(x), a0 * D1NN_REL[lattice], cKDTree(x, boxsize=L)
    V, got, half = B * 0.5 * a0, np.bincount(i, minlength=n), np.zeros(n, bool)
    full = got == len(B)
    for q in tree.query_ball_point(hole, _link(lattice, a0)):
        got[q] += 1
    e = tree.query_pairs(SPLIT * d1 * max(1, rest.max()), output_type="ndarray")
    e = e[got[e].sum(1) <= SHARED * len(B)]
    d = x[e[:, 1]] - x[e[:, 0]]
    d -= L * np.rint(d / L)
    close = np.minimum(np.linalg.norm(d, axis=1), np.linalg.norm(d / rest, axis=1)) < SPLIT * d1
    e, c = e[close], _inbox(x[e[:, 0]] + d / 2, L)[close]
    if len(e) == 0:
        return half, half
    # gradient of the closest atoms that have all their bonds
    G = np.einsum("nka,kb->nab", (x[j] - x[i] + w * L)[full[i]].reshape(-1, len(B), 3), V) / np.sum(V[:, 0] ** 2)
    G = G[cKDTree(x[full], boxsize=L).query(c, k=np.arange(1, min(4, full.sum()) + 1))[1]].mean(1)
    p = np.vstack([x, hole])
    near = cKDTree(p, boxsize=L).query_ball_point(c, WIDE * np.linalg.norm(V, axis=1).max())
    of, to = np.repeat(np.arange(len(e)), [len(q) for q in near]), np.concatenate([np.asarray(q, np.int64) for q in near])
    of, to = of[np.all(e[of] != to[:, None], axis=1)], to[np.all(e[of] != to[:, None], axis=1)]
    d = p[to] - c[of]
    d -= L * np.rint(d / L)
    at, _ = _match(of, d, G, V, MIDDLE * d1, len(e))
    sharp, ok = half.copy(), np.sum(at >= 0, axis=1) >= WHOLE * len(B)
    half[e[ok]] = True
    ok = np.all(at >= 0, axis=1)
    A = np.c_[V, np.full(len(B), d1)]  # the strain, and where the middle is
    d = d[at[ok]] - A @ np.linalg.pinv(A) @ d[at[ok]]
    ok[ok] = np.sum(d ** 2, axis=(1, 2)) <= (SHARP * d1) ** 2 * (len(B) - 4)
    sharp[e[ok]] = True
    return half, sharp


def _holes(x, L, B, F, a0, lattice, i, k):
    """Places where atoms lack a neighbour, by the mean gradient F, and none is close: see SMALL. It uses neither numbers nor
    sites."""
    have, tree, d1 = np.zeros((len(x), len(B)), bool), cKDTree(x, boxsize=L), a0 * D1NN_REL[lattice]
    have[i, k] = True
    a, z = np.nonzero(~have & (have.sum(1) >= MIN_BONDS)[:, None])
    c = _inbox(x[a] + 0.5 * a0 * B[z] @ F.T, L)
    if len(c) == 0:
        return c
    _, first, of, many = np.unique(_pieces(c, L, 0.25 * d1), return_index=True, return_inverse=True, return_counts=True)
    d = c - c[first][of]
    d -= L * np.rint(d / L)
    c = _inbox(c[first] + np.stack([np.bincount(of, d[:, q]) for q in range(3)], axis=1) / many[:, None], L)
    return c[tree.query(c)[0] > SMALL * d1]


def _room(p, x, L, a0, lattice, many=200):
    """Volume of the cell that an atom at every place p would have, over that of an atom of the crystal: the points closer to it
    than to any other atom, up to d1NN from it. It is measured along `many` directions, and is exact to 0.01."""
    z, turn = 1 - (2 * np.arange(many) + 1) / many, np.pi * (1 + 5 ** 0.5) * np.arange(many)
    u = np.stack([np.sqrt(1 - z ** 2) * np.cos(turn), np.sqrt(1 - z ** 2) * np.sin(turn), z])
    tree, d1, out = cKDTree(x, boxsize=L), a0 * D1NN_REL[lattice], [np.zeros(0)]
    for c in np.array_split(p, len(p) // 2000 + 1):
        d = x[tree.query(c, k=min(48, len(x)))[1]] - c[:, None]
        d -= L * np.rint(d / L)
        wall = np.max(2 * d @ u / np.sum(d ** 2, axis=2)[..., None], axis=1)  # one over the distance to it
        out.append(np.mean(np.maximum(wall, 1 / d1) ** -3, axis=1) * 4 / 3 * np.pi / a0 ** 3 * (2 if lattice == "bcc" else 4))
    return np.concatenate(out)


def _least(F, lattice):
    """A lattice can be numbered in many ways. In a crystal turned from the axes of the box, as with [1-10] [11-2] [111] along
    them, the numbers can take two second neighbours of every atom for first ones: the count is the same, but F, the gradient
    of the numbers, is not a rotation even if there is no strain. Of all the gradients that give the same lattice, the one that
    strains it least; F itself if there is none better."""
    g = np.stack(np.meshgrid(*[np.arange(-4, 5)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    g = g[np.all(g % 2 == g[:, :1] % 2, axis=1) if lattice == "bcc" else g.sum(1) % 2 == 0]
    v = g[np.argsort(np.linalg.norm(g @ F.T, axis=1), kind="stable")[1:27]]  # the shortest ones, without zero
    b = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]] if lattice == "bcc" else [[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    q = np.argwhere(np.einsum("pc,qrc->pqr", v, np.cross(v[:, None], v[None])) == round(np.linalg.det(b)))
    G = np.swapaxes(np.linalg.inv(b) @ (v[q] @ F.T), 1, 2)  # those that take the basis b of the lattice to three of them
    strain = np.sum(G ** 2, axis=(1, 2))
    return G[strain.argmin()] if strain.min() < (1 - 1e-6) * np.sum(F ** 2) else F


def _shells(x, L, B, F, N, a0, lattice, who, G, have):
    """The neighbours of the atoms `who`: the vectors V to where they should be, in half cells, one set for each atom; its
    gradient G; and which of them are there. As a rule they are those of its bonds (B, G, have). They are others where the
    numbers do not take the closest atoms for neighbours (N is not F, see _least()), and in fcc next to a stacking fault, or in
    it, where the neighbours at one side of a layer {111} are the mirror image of those at the other side: if they explain
    what is around the atom better than those of its bonds, by one neighbour at least. The misfit of a set of neighbours is
    the sum of the squares of their distances to the atoms, and one that is missing counts as MATCH."""
    tol, sets, U = MATCH * a0 * D1NN_REL[lattice], [B.astype(float)], np.linalg.solve(F, N).T
    for normal in np.array([[1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]] if lattice == "fcc" else np.zeros((0, 3), int)):
        for h in (B @ normal, -B @ normal):
            sets.append(np.vstack([B[h <= 0], B[h < 0] - 2 / 3 * np.outer(B[h < 0] @ normal, normal)]))
    i, _, _, d = _neighbours(x, L, WIDE * a0 * D1NN_REL[lattice], who)
    of, least, V = np.searchsorted(who, i), np.full(len(who), np.inf), np.repeat(sets[0][None], len(who), axis=0)
    start, have = G, have.copy()
    G = G.copy()
    for z, v in enumerate(sets):
        v, g = v @ U, start.copy()
        for _ in range(3):  # its gradient, from the neighbours that it finds, and these again
            at, miss = _match(of, d, np.swapaxes(g, 1, 2), v, tol, len(who))
            found = at >= 0
            P = np.einsum("nk,ka,kb->nab", found.astype(float), v, v)
            Q = np.einsum("ka,nkb->nab", v, np.where(found[..., None], d[at], 0))
            good = (found.sum(1) >= MIN_BONDS) & (np.linalg.det(P) > 0.5)
            g[good] = np.linalg.solve(P[good], Q[good])
        misfit = np.where(good, np.sum(np.where(found, miss, tol) ** 2, axis=1), np.inf)
        better = misfit < least - 1e-9
        least[better] = misfit[better] - (tol ** 2 if z == 0 else 0)
        if z > 0 or N is not F:
            V[better], G[better], have[better] = v, g[better], found[better]
    return V, G, have


def _empty(p, x, L, B, F, N, a0, lattice, i, j, k, w, sharp):
    """How sure it is that the places p are empty (see SOUND), where the atoms around say that each one is, and how many of them
    say it. An atom knows where its neighbours should be, by its own bonds and what is around it: see _shells(). If it has few
    bonds, or all of them are in a plane, it lacks nothing; if it is of an interstitial (sharp), it is not asked. F: mean
    gradient of the numbers; N: see _least()."""
    m, d1, reach = len(p), a0 * D1NN_REL[lattice], _link(lattice, a0)
    tree, have, start, none = cKDTree(x, boxsize=L), np.zeros((len(x), len(B)), bool), p, np.zeros(0, int)
    if m == 0:
        return np.zeros(0), p, none
    have[i, k] = True
    some = np.unique(np.concatenate([none, *tree.query_ball_point(p, reach + WANT * d1)]).astype(int))
    e = np.flatnonzero(np.isin(i, some))
    r, V, d = np.searchsorted(some, i[e]), B.astype(float), x[j[e]] - x[i[e]] + w[e] * L
    P, Q, G = np.zeros((len(some), 3, 3)), np.zeros((len(some), 3, 3)), np.zeros((len(some), 3, 3))
    np.add.at(P, r, V[k[e]][:, :, None] * V[k[e]][:, None])
    np.add.at(Q, r, V[k[e]][:, :, None] * d[:, None])
    V, have = np.repeat(V[None], len(some), axis=0), have[some]
    ok = (have.sum(1) >= MIN_BONDS) & (np.linalg.det(P) > 0.5)
    G[ok] = np.linalg.solve(P[ok], Q[ok])
    if ok.any() and (lattice == "fcc" or N is not F):
        V[ok], G[ok], have[ok] = _shells(x, L, B, F, N, a0, lattice, some[ok], G[ok], have[ok])
    for close in (WANT, THERE):
        near = tree.query_ball_point(p, reach)
        of, a = np.repeat(np.arange(m), [len(q) for q in near]), np.concatenate([none, *near]).astype(int)
        of, a = of[~sharp[a]], a[~sharp[a]]
        around = np.bincount(of, minlength=m)
        at = np.searchsorted(some, a)
        c = x[a][:, None] + V[at] @ G[at] - p[of][:, None]  # from the place to where they should be
        c -= L * np.rint(c / L)
        d = np.where(have[at] | ~ok[at][:, None], np.inf, np.linalg.norm(c, axis=2))
        best = d.argmin(1)
        yes = np.flatnonzero(d[np.arange(len(a)), best] < close * d1)
        lack = np.bincount(of[yes], minlength=m)
        if close == WANT:
            votes = lack
            c = np.stack([np.bincount(of[yes], c[yes, best[yes], q], m) for q in range(3)], axis=1)
            p = _inbox(p + c / np.maximum(lack, 1)[:, None], L)
    sure = (lack + 1) / (around + 1) + np.minimum(_room(p, x, L, a0, lattice), ROOM) / 2
    # if two go to the same place, it is that of the closest one
    moved = _gap(p - start, L)
    for a, b in cKDTree(p, boxsize=L).query_pairs(0.5 * d1):
        sure[a if moved[a] > moved[b] else b] = 0
    return sure, p, votes


def _near(p, L, reach):
    """Which points are closer than reach to each other, and each one to itself: sparse matrix of ones."""
    tree = cKDTree(p, boxsize=L)
    g = tree.sparse_distance_matrix(tree, reach, output_type="coo_matrix")
    return coo_matrix((np.ones(len(g.data)), (g.row, g.col)), shape=g.shape).tocsr()


def _closest(p, q, L):
    """Distance from every point of p to the closest one of q."""
    return cKDTree(q, boxsize=L).query(p)[0] if len(q) and len(p) else np.full(len(p), np.inf)


def _pieces(p, L, reach):
    """Piece of every point; those closer than reach are in the same one."""
    return connected_components(_near(p, L, reach), directed=False)[1] if len(p) else np.zeros(0, int)


def _checked(pos, L, a0, lattice):
    """Positions inside the box in an order that does not depend on the input, and the box. ValueError if they are not valid."""
    if lattice not in BASIS:
        raise ValueError(f"lattice must be one of {', '.join(BASIS)}, got {lattice}")
    x, L, B = np.asarray(pos, float), np.asarray(L, float), _bond_vectors(lattice)
    if x.ndim != 2 or x.shape[1] != 3 or L.shape != (3,) or not (np.isfinite(x).all() and np.isfinite(L).all()):
        raise ValueError("positions must be finite and (n, 3), and the box finite and (3,)")
    if not (np.isfinite(a0) and a0 > 0 and (L > 0).all()):
        raise ValueError(f"a0 and the box must be positive, got {a0} and {L.tolist()}")
    if len(x) <= len(B):
        raise ValueError(f"{len(x)} atoms are not a crystal")
    if L.min() <= WIDE * np.linalg.norm(B, axis=1).max() * a0:
        raise ValueError(f"the box is too small ({L.min():.1f} A): an atom would be a neighbour of its own image")
    return _canonical(_inbox(x, L)), L


# ---------------------------------------------------------------------------------------------------------------- detector

def analyse(pos, L, a0, lattice="bcc", F0=None):
    """Everything about one snapshot, in a dict. F0: gradient to start from (3, 3); default: it is found.

    vacancies, extra   positions of the empty sites, and of the atoms without a site
    sites, balance     number of sites of the box; sites minus atoms, which is vacancies minus extra
    certain            whether that number of sites is certain; periods, support, around: see periods()
    dropped            pairs of an empty site and an extra atom taken out, because the site does not look empty: the crystal is
                       disturbed there, and some may have been a vacancy and an interstitial
    recombined         positions of the interstitials that were in contact with an empty site and fill it. Near melting it may
                       also be an atom on its way to a vacancy (a tenth of the frames)
    zones              one dict per zone (empty sites, atoms without a site and displaced atoms, each a neighbour of another):
                       vacancies, extra, dropped, displaced atoms, center, size
    zone, contested    for every vacancy: its zone; whether an atom closer than REACH fills another site, so that which of the
                       two is empty is a convention (next to a dislocation it can be any site of the zone)
    warnings           what is not certain (list of str)"""
    x, box = _checked(pos, L, a0, lattice)
    B, n, d1, L, rest = _bond_vectors(lattice), len(x), a0 * D1NN_REL[lattice], box, np.ones(3)
    for turn in range(3):
        (i, j, k, w, miss), full = _crystal(x, L, a0, lattice, F0)
        M, support, around, certain = periods(x, L, a0, lattice, i, j, k, w)
        if M is None:
            raise ValueError("no atom has all its neighbours: a0 or the lattice is wrong, or this is not a crystal")
        many = abs(_adjugate(M)[1]) // (4 if lattice == "bcc" else 2)
        if n > 1.5 * many:  # neighbours at twice the distance, or of one of the sublattices, make a crystal of the same kind
            raise ValueError(f"{n} atoms for {many} sites: a0 or the lattice is wrong")
        # without the mean strain along the axes of the box, if it is known; F: mean gradient of the numbers
        F = 2 / a0 * np.diag(L) @ np.linalg.inv(M)
        scale = 1 / np.linalg.norm(_least(F, lattice), axis=1)
        if not certain:
            break
        x, L, rest, F = x * scale, L * scale, rest * scale, scale[:, None] * F
        if np.abs(scale - 1).max() < STRAIN:
            break
        F0 = F
    N = _least(F, lattice)
    depth = np.ones(n) if full.all() else cKDTree(x[~full], boxsize=L).query(x)[0]

    # numbers, from the places farthest from any damage inwards
    once = i < j
    cost = depth.max() - np.minimum(depth[i], depth[j])[once] + 1e-3 * miss[once] + 1e-6
    span = minimum_spanning_tree(coo_matrix((cost, (i[once], j[once])), shape=(n, n)).tocsr())
    piece = connected_components(span, directed=False)[1]
    inside = piece == np.argmax(np.bincount(piece))
    lab, W = _walk(span, np.flatnonzero(inside)[np.argmax(depth[inside])], i, j, k, w, B)
    S, H, site = Sites(M, lattice), np.diag(L) @ np.linalg.inv(M), np.full(n, -1)
    e = np.flatnonzero(once & inside[i] & inside[j])
    _smallest(lab, lab[i[e]] + B[k[e]] - lab[j[e]] - (W[i] + w - W[j])[e] @ M.T, i[e], j[e], B[k[e]])
    site[inside] = S.index(lab[inside])

    def surfaces(on=True):
        """Bonds `on` whose numbers contradict each other, and the surfaces that they make: see _surfaces()."""
        jump = lab[i] + B[k] - lab[j] - (W[i] + w - W[j]) @ M.T
        on = on & inside[i] & inside[j] & np.any(jump != 0, axis=1)
        return on, *_surfaces(x, L, H, AROUND * d1, B, i, j, k, w, jump, on)

    # in a slip, or in a loop of interstitials, nothing is wrong: the numbers of the two sides are both good
    against, of, flat, b, slip, _ = surfaces()
    slips = np.unique(b[slip], axis=0)
    for q in slips:
        # atoms that share their number, or that have an empty place in their row
        twice = np.bincount(site[inside], minlength=len(S.lab))[site] > 1
        _straighten(x, L, H, S, lab, site, np.flatnonzero(inside & (twice | (depth < 1.2 * np.linalg.norm(H @ q)))), q)
    if len(slips):
        against, of, flat, _, slip, _ = surfaces()
        against &= ~(flat & np.r_[slip, False][of])
    _, of, _, _, _, loop = surfaces(against)
    against &= ~np.r_[loop, False][of]
    own = np.where(inside & (np.bincount(site[inside], minlength=len(S.lab))[site] == 1), site, -1)
    place = Places(x, L, M, lab, W, (own >= 0) & (np.bincount(i[against], minlength=n) == 0), a0, slips)

    # what is wrong: sites that nobody owns and atoms that own none, and empty places, that need no numbers. The atoms and sites
    # around are filled again
    tree, loose, free, reach = cKDTree(x, boxsize=L), own < 0, np.setdiff1d(np.arange(len(S.lab)), own), REACH[lattice] * d1
    hole, places = place(S.lab[free]), _holes(x, L, B, F, a0, lattice, i, k)
    # the two atoms of an interstitial on the site next to an empty one are at least this far from it
    half, sharp = _halves(x, L, a0, lattice, i, j, k, w, hole[tree.query(hole)[0] > (1 - SPLIT / 2) * d1], rest)
    crystal = x, L, B, F, N, a0, lattice, i, j, k, w, sharp
    sure, _, _ = _empty(places, *crystal)
    wrong, atoms = np.vstack([hole, x[loose], places[sure >= CLEAR]]), np.zeros(0, int)
    if len(wrong):
        atoms = np.unique(np.concatenate(tree.query_ball_point(wrong, AROUND * d1))).astype(int)
    mine = own[atoms]
    q = np.union1d(free, mine[mine >= 0])
    p, own_site = place(S.lab[q]), np.where(mine >= 0, np.searchsorted(q, mine), -1)
    # a site that is empty beyond doubt stays so, unless an atom with few bonds is close: it is not one in excess, but one of
    # the wall of a hole, halfway into it
    value, e, at = np.zeros(len(p)), np.flatnonzero(tree.query(p)[0] > TOL * d1), p.copy()
    value[e], c, votes = _empty(p[e], *crystal)
    few = np.bincount(i, minlength=n)[atoms] < MIN_BONDS
    of, close = _fill(p, x[atoms], L, own_site, reach, half[atoms], TOL * d1, value >= CLEAR, few)
    e, c, votes = e[value[e] >= SOUND], c[value[e] >= SOUND], votes[value[e] >= SOUND]
    at[e] = c  # where the atoms around say that it is
    stay = (_gap(c - p[e], L) <= APART * d1) | (votes < 2) & (tree.query(p[e])[0] > SMALL * d1)
    p[e] = np.where(stay[:, None], p[e], c)

    # an empty place that no site has is that of the closest site without an atom, if that one is not sound: it was misplaced
    good, a = np.flatnonzero((of < 0) & (value >= SOUND)), np.flatnonzero((of < 0) & (value < SOUND))
    c = np.flatnonzero(sure >= SOUND)
    if len(good):
        c = c[cKDTree(at[good], boxsize=L).query(places[c])[0] > SAME * d1]
    d = _gap(p[a][:, None] - places[c], L)
    r, t = linear_sum_assignment(np.minimum(d, 1.5 * d1) ** 2)
    ok = d[r, t] < 1.5 * d1
    p[a[r[ok]]] = at[a[r[ok]]] = places[c[t[ok]]]
    value[a[r[ok]]] = sure[c[t[ok]]]
    # and if there is none, the numbers left no site for it: there is one more vacancy, and one more atom without a site
    c = np.delete(c, t[ok])
    for c in c[sure[c] >= CLEAR]:
        a = np.flatnonzero(of >= 0)
        a = a[np.argmin(_gap(p[a] - places[c], L))]
        of[a], p[a], at[a], value[a] = -1, places[c], places[c], sure[c]
    empty, spare, away = of < 0, np.ones(len(atoms), bool), loose[atoms]
    spare[of[~empty]] = False
    d = np.zeros(len(p))
    d[~empty] = _gap(x[atoms[of[~empty]]] - p[~empty], L)
    away[of[~empty]] |= d[~empty] > TOL * d1
    far = np.flatnonzero((d > 0.5 * d1) & (value >= SOUND))
    away &= ~spare

    # zones: empty sites, atoms without a site and displaced atoms, each a neighbour of another
    v, s, value, at = p[empty], x[atoms[spare]], value[empty], at[empty]
    nv, ns, every = len(v), len(s), np.vstack([v, s, x[atoms[away]]])
    zone, wide = _pieces(every, L, _link(lattice, a0)), _pieces(every, L, AROUND * d1)
    zv, zs, gone_v, gone_s = zone[:nv], zone[nv:nv + ns], np.zeros(nv, bool), np.zeros(ns, bool)

    def together(a, b):
        """Which of the empty sites a can be wrong together with which of the atoms b: those that are close, one displaced atom
        after another."""
        return wide[a][:, None] == wide[nv + b]

    def pairs(a, b, ok, cost):
        """As many pairs as possible of the sites a and the atoms b, of those that are ok, and the cheapest ones."""
        r, c = linear_sum_assignment(np.where(ok, cost, 1e6))
        r, c = r[ok[r, c]], c[ok[r, c]]
        gone_v[a[r]], gone_s[b[c]] = True, True
        return a[r]

    # an empty site that is not sound and an atom without a site are no vacancy and interstitial: the least sound ones go out.
    # But if the atom is of a sound interstitial, that is a vacancy: of a closed platelet or a stacking fault tetrahedron
    bell = sharp[atoms[spare]]
    a, b = np.flatnonzero(value < SOUND), np.flatnonzero(~bell)
    pairs(a, b, together(a, b), value[a][:, None] + 1e-6 * _gap(v[a][:, None] - s[b], L))
    # and an atom without a site in contact with an empty one fills it, unless there is room for more than one atom, or it is of
    # a sound interstitial and closer to the site that its two atoms share
    a, b = np.flatnonzero(~gone_v), np.flatnonzero(~gone_s)
    d = _gap(at[a][:, None] - s[b], L)
    shared = np.where(bell[b], _closest(s[b], p[~empty], L) + TOL * d1, np.inf)
    filled = pairs(a, b, (d < np.minimum(CONTACT * d1, shared)) & (value[a] < LONE)[:, None], d)
    # the vacancies that stay next to an atom without a site are told
    d = d < np.minimum(CLOSE * d1, shared)
    doubt = a[(d & ~gone_s[b]).any(1) & ~gone_v[a] & (value[a] >= SOUND)]

    def out(p):
        """Positions in the box of the input."""
        return _inbox(p / rest, box)

    zones, names = [], np.unique(zone[:nv + ns])
    for z in names:
        g = every[zone == z]
        h = g[0] + (g - g[0]) - L * np.rint((g - g[0]) / L)
        zones.append(dict(vacancies=int(((zv == z) & ~gone_v).sum()), extra=int(((zs == z) & ~gone_s).sum()),
                          dropped=int(((zv == z) & gone_v).sum() - (zv[filled] == z).sum()),
                          displaced=int((zone[nv + ns:] == z).sum()),
                          center=out(h.mean(0)), size=float(np.linalg.norm((h - h.mean(0)) / rest, axis=1).max())))

    # halves of an interstitial where every atom has a site: it was next to an empty one and fills it
    c = np.vstack([v, s, x[half]])
    q = _pieces(c, L, _link(lattice, a0))
    here, c = np.unique(q[nv + ns:], return_index=True)

    met = np.vstack([x[half][c[~np.isin(here, q[nv:nv + ns])]], v[filled]])

    said = []
    if not around.all():
        said.append(f"the crystal does not go around the box along {', '.join(np.array(list('xyz'))[~around])} (surface, grain"
                    " boundary, melt?): the number of sites is not certain")
    elif not certain:
        said.append("the number of sites is not certain: the one that most walks around the box give does not agree with the"
                    f" volume of the crystal (the one used has {100 * support:.0f} % of them)")
    said += [f"zone at {q['center'].round(1).tolist()}, {q['size']:.0f} A in radius: {q['dropped']} pairs of an empty site and"
             " an extra atom taken out as disorder" for q in zones if q["dropped"]]
    said += [f"an interstitial next to a vacancy at {q.round(1).tolist()}: they count as recombined" for q in out(met)]
    said += [f"the vacancy at {q.round(1).tolist()} is next to an atom without a site: there may be one more, or none"
             for q in out(v[doubt])]
    said += [f"there is an atom on the vacancy at {q.round(1).tolist()}"
             for q in out(v[~gone_v][tree.query(v[~gone_v])[0] < HOLD * d1])]
    q = places[sure >= FAINT]
    d = cKDTree(v, boxsize=L).query(q)[0] if len(v) and len(q) else np.full(len(q), np.inf)
    said += [f"an empty place at {c.round(1).tolist()} that is not one of the vacancies" for c in out(q[d > SAME * d1])]
    far = p[far][_closest(p[far], met, L) > AROUND * d1]
    said += [f"the atom closest to the site at {q.round(1).tolist()} is far from it: it may be empty" for q in out(far)]
    return dict(vacancies=out(v[~gone_v]), extra=out(s[~gone_s]), sites=len(S.lab), balance=len(S.lab) - n, certain=certain,
                periods=M, support=support, around=around, dropped=sum(q["dropped"] for q in zones), recombined=out(met),
                zones=zones, zone=np.searchsorted(names, zv[~gone_v]), contested=close[empty][~gone_v],
                torn=int(against.sum()) // 2, lost=int((~inside).sum()), warnings=said)


def detect(pos, L, a0, lattice="bcc", info=None, F0=None):
    """Vacancy sites (n, 3) of one periodic snapshot. info: dict that receives what analyse() returns."""
    r = analyse(pos, L, a0, lattice, F0)
    if info is not None:
        info.update(r)
    return r["vacancies"]
