"""Classical seeds: random (dv,dc)-biregular Tanner graphs, GF(2) linear algebra, the classical distance.

random_biregular: configuration model, double edges removed by random swaps, then a hill climb on
10^3 * #4-cycles + #6-cycles by edge swaps (a swap of the check ends of two random edges, kept if the cost does not
go up), the change of the cost counted locally from the cycles through the two removed and two added edges.
distance: by enumeration when the code has at most 2^kmax words, otherwise 0 (unknown).
Make a code with  python -m scripts.make_code --n 120 --m 100 --dv 5 --dc 6 --out codes/hgp56_n120.npz
"""
import numpy as np
from numba import njit

from uli.ssf import popcount


def gf2_rref(A):
    A = (np.array(A, dtype=np.uint8) & 1).copy()
    rows, cols = A.shape
    piv = []
    r = 0
    for c in range(cols):
        if r == rows:
            break
        nz = np.nonzero(A[r:, c])[0]
        if len(nz) == 0:
            continue
        p = r + nz[0]
        if p != r:
            A[[r, p]] = A[[p, r]]
        others = np.nonzero(A[:, c])[0]
        others = others[others != r]
        A[others] ^= A[r]
        piv.append(c)
        r += 1
    return A[:r], piv


def gf2_kernel(H):
    """Basis of ker H (rows), in reduced form: basis vector a has a 1 at free column f_a and 0 at the other free columns."""
    R, piv = gf2_rref(H)
    n = H.shape[1]
    free = [c for c in range(n) if c not in set(piv)]
    K = np.zeros((len(free), n), dtype=np.uint8)
    for a, f in enumerate(free):
        K[a, f] = 1
        for i, pc in enumerate(piv):
            K[a, pc] = R[i, f]
    return K, free


def count_cycles(H):
    """(# 4-cycles, # 6-cycles) of the Tanner graph; the 6-cycle count is exact once there are no 4-cycles."""
    O = H.astype(np.int64) @ H.T.astype(np.int64)
    np.fill_diagonal(O, 0)
    n4 = int((O * (O - 1) // 2).sum() // 2)
    B = (O > 0).astype(np.int64)
    tri = int(np.trace(B @ B @ B) // 6)
    colw = H.sum(0).astype(np.int64)
    fake = int((colw * (colw - 1) * (colw - 2) // 6).sum())
    return n4, tri - fake



@njit(cache=True)
def cyc_edge(b, c, H, bc, cb):
    """(# 4-cycles, # 6-cycles) through the edge (b, c) of a simple graph; empty adjacency slots hold -1."""
    n4 = 0
    n6 = 0
    for i in range(bc.shape[1]):
        c1 = bc[b, i]
        if c1 < 0 or c1 == c:
            continue
        for j in range(cb.shape[1]):
            b1 = cb[c1, j]
            if b1 < 0 or b1 == b:
                continue
            if H[c, b1]:
                n4 += 1
            for k in range(bc.shape[1]):
                c2 = bc[b1, k]
                if c2 < 0 or c2 == c1 or c2 == c:
                    continue
                for l in range(cb.shape[1]):
                    b2 = cb[c2, l]
                    if b2 >= 0 and b2 != b and b2 != b1 and H[c, b2]:
                        n6 += 1
    return n4, n6


@njit(cache=True)
def _remove(b, c, H, bc, cb):
    H[c, b] = 0
    for i in range(bc.shape[1]):
        if bc[b, i] == c:
            bc[b, i] = -1
            break
    for j in range(cb.shape[1]):
        if cb[c, j] == b:
            cb[c, j] = -1
            break


@njit(cache=True)
def _add(b, c, H, bc, cb):
    H[c, b] = 1
    for i in range(bc.shape[1]):
        if bc[b, i] < 0:
            bc[b, i] = c
            break
    for j in range(cb.shape[1]):
        if cb[c, j] < 0:
            cb[c, j] = b
            break


@njit(cache=True)
def improve(eb, ec, H, bc, cb, proposals, seed):
    """Hill climb on 10^3 * #4-cycles + #6-cycles by edge swaps that keep the graph simple.  Returns the change
    of (#4-cycles, #6-cycles)."""
    np.random.seed(seed)
    E = len(eb)
    d4 = 0
    d6 = 0
    for it in range(proposals):
        x = np.random.randint(E)
        y = np.random.randint(E)
        b1, c1, b2, c2 = eb[x], ec[x], eb[y], ec[y]
        if c1 == c2 or b1 == b2 or H[c2, b1] or H[c1, b2]:
            continue
        o4, o6 = cyc_edge(b1, c1, H, bc, cb)
        _remove(b1, c1, H, bc, cb)
        t4, t6 = cyc_edge(b2, c2, H, bc, cb)
        o4 += t4
        o6 += t6
        _remove(b2, c2, H, bc, cb)
        _add(b1, c2, H, bc, cb)
        n4, n6 = cyc_edge(b1, c2, H, bc, cb)
        _add(b2, c1, H, bc, cb)
        t4, t6 = cyc_edge(b2, c1, H, bc, cb)
        n4 += t4
        n6 += t6
        if 1000 * n4 + n6 <= 1000 * o4 + o6:
            ec[x], ec[y] = c2, c1
            d4 += n4 - o4
            d6 += n6 - o6
        else:
            _remove(b1, c2, H, bc, cb)
            _remove(b2, c1, H, bc, cb)
            _add(b1, c1, H, bc, cb)
            _add(b2, c2, H, bc, cb)
    return d4, d6


def random_biregular(n, m, dv, dc, rng, per_edge=700):
    """A simple (dv,dc)-biregular graph from the configuration model, then the hill climb with per_edge proposals
    per edge.  Returns H (m x n, uint8)."""
    assert n * dv == m * dc
    eb = np.repeat(np.arange(n), dv)
    ec = np.repeat(np.arange(m), dc)
    rng.shuffle(ec)
    H = np.zeros((m, n), dtype=np.int64)
    np.add.at(H, (ec, eb), 1)
    E = len(eb)
    while H.max() > 1:                                         # double edges: swap one end with a random edge
        x = int(rng.choice(np.nonzero(H[ec, eb] > 1)[0]))
        y = int(rng.integers(E))
        b1, c1, b2, c2 = eb[x], ec[x], eb[y], ec[y]
        if c1 == c2 or b1 == b2 or H[c2, b1] or H[c1, b2]:
            continue
        H[c1, b1] -= 1
        H[c2, b2] -= 1
        H[c2, b1] += 1
        H[c1, b2] += 1
        ec[x], ec[y] = c2, c1
    H = H.astype(np.uint8)
    bc = np.array([np.nonzero(H[:, b])[0] for b in range(n)], dtype=np.int64)
    cb = np.array([np.nonzero(H[c])[0] for c in range(m)], dtype=np.int64)
    improve(eb, ec, H, bc, cb, per_edge * E, int(rng.integers(1 << 31)))
    assert (H.sum(0) == dv).all() and (H.sum(1) == dc).all()
    return H


@njit(cache=True)
def min_weight(words, k):
    """Smallest weight of a nonzero combination of the k basis words (rows of uint64 words), Gray code."""
    nw = words.shape[1]
    cur = np.zeros(nw, dtype=np.uint64)
    best = 64 * nw + 1
    one = np.uint64(1)
    for i in range(1, 1 << k):
        j = 0
        ii = i
        while (ii & 1) == 0:
            ii >>= 1
            j += 1
        w = 0
        for t in range(nw):
            cur[t] ^= words[j, t]
            w += popcount(cur[t])
        if w < best:
            best = w
    return best


def distance(H, kmax=32):
    K, _ = gf2_kernel(H)
    k, n = K.shape
    if k > kmax:
        return 0
    words = np.zeros((k, (n + 63) // 64), dtype=np.uint64)
    for r in range(k):
        for c in np.nonzero(K[r])[0]:
            words[r, c // 64] |= np.uint64(1) << np.uint64(c % 64)
    return int(min_weight(words, k))
