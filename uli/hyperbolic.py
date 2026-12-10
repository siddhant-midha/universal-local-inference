"""The {5,3,3,5} hyperbolic codes of Breuckmann and Londe, arXiv:2001.03568 (Table I): qubits on the pentagons
(2-cells) of a tessellation of a closed hyperbolic 4-manifold, X checks on the edges (1-cells: 12 pentagons each),
Z checks on the dodecahedra (3-cells: 12 pentagons each); every qubit is in 5 checks of each kind.

The manifold is a finite quotient of the Coxeter group [5,3,3,5] (generators a0..a4).  Its chambers (fundamental
simplices) are the elements of the image of the reflection representation, rho(a_i) e_j = e_j - g_ij e_i with the
Gram matrix g (g_ii = 2, g_ij = -2 cos(pi / m_ij)), whose entries lie in Z[phi], reduced modulo an ideal:
    "2"     Z[phi]/(2) = F4 (phi a root of x^2 + x + 1): the group Omega_5(4), 979 200 chambers,   n =  9 792 (#6)
    "2or"   the same with the parity of the word length kept (the orientation): 1 958 400 chambers, n = 19 584 (#9)
    "r5"    Z[phi]/(2 phi - 1) = F5 (phi = 3): 9 000 000 chambers,                                 n = 90 000 (#10)
An i-cell is an orbit of the chambers under right multiplication by the a_j, j != i (a left coset of the parabolic
subgroup); two cells are incident when they share a chamber.  With the reduction mod 2 the central element of the
vertex and 4-cell stabilizers becomes trivial, so those cells are counted twice over (as in the paper: Euler
characteristic 1 904 for #6); the faces, edges and 3-cells, which make the code, have their full stabilizers.

python -m uli.hyperbolic 2 codes/hyp5335_n9792.npz      (writes HX, HZ in CSR form and the cell counts; see uli.css)
"""
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

M = {(0, 1): 5, (1, 2): 3, (2, 3): 3, (3, 4): 5}           # Schlafli symbol {5,3,3,5}


class Ring:
    """Matrices over F4 (two bit planes, a + b phi, phi^2 = phi + 1) or F5 (phi = 3), optionally with a parity bit;
    each element has an integer key."""

    def __init__(self, name):
        self.name = name
        self.f4 = name in ("2", "2or")
        self.parity = name == "2or"

    def generators(self):
        gens = []
        for i in range(5):
            if self.f4:                                        # char 2: signs drop; -g_ij = phi (m = 5) or 1 (m = 3)
                A = np.zeros((2, 5, 5), np.int64)
                A[0] = np.eye(5, dtype=np.int64)
                for (a, b), m in M.items():
                    if i in (a, b):
                        j = b if i == a else a
                        if m == 5:
                            A[1, i, j] = 1
                        else:
                            A[0, i, j] = 1
            else:                                              # F5, phi = 3: row i is -1 on the diagonal, -g_ij off it
                A = np.eye(5, dtype=np.int64)
                A[i, i] = 4
                for (a, b), m in M.items():
                    if i in (a, b):
                        j = b if i == a else a
                        A[i, j] = 3 if m == 5 else 1
            gens.append(A)
        return gens

    def identity(self):
        if self.f4:
            A = np.zeros((1, 2, 5, 5), np.int64)
            A[0, 0] = np.eye(5, dtype=np.int64)
        else:
            A = np.eye(5, dtype=np.int64)[None]
        return A, np.zeros(1, np.int64)

    def mul(self, A, par, R):
        """A R for a batch A (and the parities flipped)"""
        if self.f4:
            a0, a1 = A[:, 0], A[:, 1]
            c0 = (a0 @ R[0] + a1 @ R[1]) & 1
            c1 = (a0 @ R[1] + a1 @ R[0] + a1 @ R[1]) & 1
            return np.stack([c0, c1], axis=1), par ^ 1
        return (A @ R) % 5, par ^ 1

    def keys(self, A, par):
        if self.f4:
            k = (A[:, 0] + 2 * A[:, 1]).reshape(len(A), 25) @ (4 ** np.arange(25, dtype=np.int64))
        else:
            k = A.reshape(len(A), 25) @ (5 ** np.arange(25, dtype=np.int64))
        return 2 * k + par if self.parity else k


def enumerate_group(ring, batch=1 << 18, log=print):
    """All elements by breadth-first search from the identity (right multiplication by the generators).
    Returns (elements, parities, keys)."""
    gens = ring.generators()
    A, par = ring.identity()
    seen = ring.keys(A, par)
    els, pars = [A.astype(np.int8)], [par.astype(np.int8)]
    front, fpar = A, par
    t0, layer = time.time(), 0
    while len(front):
        cand, cpar = [], []
        for R in gens:
            for s in range(0, len(front), batch):
                c, q = ring.mul(front[s:s + batch], fpar[s:s + batch], R)
                cand.append(c)
                cpar.append(q)
        cand, cpar = np.concatenate(cand), np.concatenate(cpar)
        ck, first = np.unique(ring.keys(cand, cpar), return_index=True)
        new = ~np.isin(ck, seen, assume_unique=True)
        front, fpar = cand[first[new]], cpar[first[new]]
        seen = np.union1d(seen, ck[new])
        els.append(front.astype(np.int8))
        pars.append(fpar.astype(np.int8))
        layer += 1
        if layer % 10 == 0:
            log(f"  layer {layer}: {len(seen)} elements ({time.time() - t0:.0f} s)")
    E, P = np.concatenate(els), np.concatenate(pars)
    return E, P, ring.keys(E.astype(np.int64), P.astype(np.int64))


def right_action(ring, E, P, K, batch=1 << 18):
    """sigma[j][c] = index of the chamber c a_j"""
    order = np.argsort(K)
    Ks = K[order]
    sig = []
    for R in ring.generators():
        s = np.empty(len(E), np.int64)
        for a in range(0, len(E), batch):
            c, q = ring.mul(E[a:a + batch].astype(np.int64), P[a:a + batch].astype(np.int64), R)
            k = ring.keys(c, q)
            i = np.searchsorted(Ks, k)
            assert (Ks[i] == k).all(), "the group is not closed"
            s[a:a + batch] = order[i]
        sig.append(s)
    return sig


def cells(sig, i):
    """Label of the i-cell of every chamber: orbits under the a_j, j != i."""
    n = len(sig[0])
    rows = np.concatenate([np.arange(n)] * 4)
    cols = np.concatenate([sig[j] for j in range(5) if j != i])
    G = sp.csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(n, n))
    return connected_components(G, directed=True, connection="weak")


def incidence(lab_a, lab_b, na, nb):
    key = np.unique(lab_a.astype(np.int64) * nb + lab_b)
    H = sp.csr_matrix((np.ones(len(key), np.uint8), (key // nb, key % nb)), shape=(na, nb))
    H.sort_indices()
    return H


def build(name, log=print):
    ring = Ring(name)
    t0 = time.time()
    E, P, K = enumerate_group(ring, log=log)
    log(f"group: {len(E)} elements ({time.time() - t0:.0f} s)")
    sig = right_action(ring, E, P, K)
    del E, P, K
    for j in range(5):                                         # involutions without fixed points
        assert (sig[j][sig[j]] == np.arange(len(sig[j]))).all() and (sig[j] != np.arange(len(sig[j]))).all()
    lab = {}
    for i in range(5):
        lab[i] = cells(sig, i)
        log(f"{i}-cells: {lab[i][0]} ({len(sig[0]) / lab[i][0]:g} chambers each)")
    nf = lab[2][0]
    HX = incidence(lab[1][1], lab[2][1], lab[1][0], nf)       # edges x faces
    HZ = incidence(lab[3][1], lab[2][1], lab[3][0], nf)       # dodecahedra x faces
    counts = [lab[i][0] for i in range(5)]
    return HX, HZ, dict(chambers=len(sig[0]), cells=counts, euler=counts[0] - counts[1] + counts[2] - counts[3] + counts[4])


def main():
    from uli.css import save_css
    name, out = sys.argv[1], sys.argv[2]
    HX, HZ, info = build(name)
    assert not ((HX.astype(np.int32) @ HZ.T.astype(np.int32)).data % 2).any(), "X and Z checks do not commute"
    save_css(out, HX, HZ, ideal=name, **info)
    print(info)


if __name__ == "__main__":
    main()
