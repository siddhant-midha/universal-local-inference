"""Small-set-flip (SSF), Alg. 2 of Grospellier, Grou\u00e8s, Krishna, Leverrier (arXiv:2004.11199), on hypergraph
product codes.

ssf_grid (default, used by SSF): the best subset of a generator is found without enumerating its subsets.  In a
hypergraph product code the local checks of a Z generator form a grid: its second-block qubits are the rows, its
first-block qubits the columns, and each check of the grid sits on exactly one row qubit and one column qubit.  For a
fixed set B of rows the columns contribute independently (column b gives g1_b if chosen and g0_b if not), so the best
set of k columns is the k with the largest g1_b - g0_b, and the best gain / |F| comes from the 2^(#rows) row sets, a
sort and a prefix scan: 32 x 10 column evaluations instead of 32768 subsets on the (5,10) codes.
ssf_full: all 2^w subsets of every generator (the reference).  Both give the same best ratio on every generator
(scripts/ssf_check.py); among subsets with the same ratio a different one may be chosen.
"""
import numpy as np
from numba import njit

@njit(cache=True, inline="always")
def popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int64((x * np.uint64(0x0101010101010101)) >> np.uint64(56))   # signed: differences must not wrap


@njit(cache=True, inline="always")
def ctz(i):
    k = 0
    while (i & 1) == 0:
        i >>= 1
        k += 1
    return k


@njit(cache=True)
def ssf_gen_best(g, s, gen_ptr, gen_lc_ptr, gen_lc, gen_mask):
    """Best (gain/|F|, gain, F mask) over nonempty subsets F of generator g."""
    nl = gen_lc_ptr[g + 1] - gen_lc_ptr[g]
    smask = np.uint64(0)
    anyact = False
    for t in range(nl):
        if s[gen_lc[gen_lc_ptr[g] + t]]:
            smask |= np.uint64(1) << np.uint64(t)
            anyact = True
    if not anyact:
        return -1.0, 0
    full = np.uint64((1 << nl) - 1) if nl < 64 else np.uint64(0xFFFFFFFFFFFFFFFF)
    nmask = full & ~smask
    w = gen_ptr[g + 1] - gen_ptr[g]
    syn = np.uint64(0)
    f = 0
    wt = 0
    best = -1.0
    bf = 0
    for i in range(1, 1 << w):
        b = ctz(i)
        f ^= 1 << b
        syn ^= gen_mask[g, b]
        wt += 1 if (f >> b) & 1 else -1
        gain = popcount(syn & smask) - popcount(syn & nmask)
        if gain > 0:
            ratio = gain / wt
            if ratio > best:
                best = ratio
                bf = f
    return best, bf


@njit(cache=True)
def ssf_full(s, e, gen_ptr, gen_q, gen_lc_ptr, gen_lc, gen_mask, cg_ptr, cg, q_ptr, q_chk, gbest, gf, dirty):
    """Small-set-flip on syndrome s (modified in place); flips accumulated into e.  Returns 1 if s = 0."""
    G = len(gen_ptr) - 1
    for g in range(G):
        gbest[g], gf[g] = ssf_gen_best(g, s, gen_ptr, gen_lc_ptr, gen_lc, gen_mask)
    while True:
        bg = -1
        bv = 0.0
        for g in range(G):
            if gbest[g] > bv:
                bv = gbest[g]
                bg = g
        if bg < 0:
            break
        f = gf[bg]
        for t in range(gen_ptr[bg + 1] - gen_ptr[bg]):
            if (f >> t) & 1:
                v = gen_q[gen_ptr[bg] + t]
                e[v] ^= 1
                for x in range(q_ptr[v], q_ptr[v + 1]):
                    j = q_chk[x]
                    s[j] ^= 1
                    for y in range(cg_ptr[j], cg_ptr[j + 1]):
                        dirty[cg[y]] = 1
        for g in range(G):
            if dirty[g]:
                dirty[g] = 0
                gbest[g], gf[g] = ssf_gen_best(g, s, gen_ptr, gen_lc_ptr, gen_lc, gen_mask)
    for j in range(len(s)):
        if s[j]:
            return 0
    return 1


@njit(cache=True)
def gen_best_grid(g, s, gen_ptr, gen_lc_ptr, gen_lc, gen_mask, ncol, dl, idx):
    """Best (gain / |F|, F mask over the generator's qubits) over nonempty subsets F of generator g; its first
    ncol qubits are the columns (VV block), the others the rows (CC block)."""
    nl = gen_lc_ptr[g + 1] - gen_lc_ptr[g]
    smask = np.uint64(0)
    for t in range(nl):
        if s[gen_lc[gen_lc_ptr[g] + t]]:
            smask |= np.uint64(1) << np.uint64(t)
    if smask == np.uint64(0):
        return -1.0, 0
    nrow = gen_ptr[g + 1] - gen_ptr[g] - ncol
    best = -1.0
    bf = 0
    rows = np.uint64(0)
    fB = 0
    nB = 0
    for i in range(1 << nrow):
        if i > 0:
            b = ctz(i)
            fB ^= 1 << b
            rows ^= gen_mask[g, ncol + b]
            nB += 1 if (fB >> b) & 1 else -1
        gain = 0
        for c in range(ncol):
            cm = gen_mask[g, c]
            x0 = cm & rows                                     # cells of column c flipped when c is not chosen
            x1 = cm & ~rows                                    # ... when it is
            g0 = 2 * popcount(x0 & smask) - popcount(x0)
            g1 = 2 * popcount(x1 & smask) - popcount(x1)
            gain += g0
            d = g1 - g0
            k = c                                              # insertion sort, largest difference first
            while k > 0 and dl[k - 1] < d:
                dl[k] = dl[k - 1]
                idx[k] = idx[k - 1]
                k -= 1
            dl[k] = d
            idx[k] = c
        if nB > 0 and gain > 0:
            ratio = gain / nB
            if ratio > best:
                best = ratio
                bf = fB << ncol
        fA = 0
        for k in range(ncol):
            gain += dl[k]
            fA |= 1 << idx[k]
            if gain > 0:
                ratio = gain / (nB + k + 1)
                if ratio > best:
                    best = ratio
                    bf = fA | (fB << ncol)
    return best, bf


@njit(cache=True)
def ssf_grid(s, e, gen_ptr, gen_q, gen_lc_ptr, gen_lc, gen_mask, cg_ptr, cg, q_ptr, q_chk, ncol, gbest, gf, dirty):
    """decoders.ssf with gen_best_grid.  s is changed in place, flips go to e; returns 1 if s = 0."""
    G = len(gen_ptr) - 1
    dl = np.zeros(64, dtype=np.int64)
    idx = np.zeros(64, dtype=np.int64)
    for g in range(G):
        gbest[g], gf[g] = gen_best_grid(g, s, gen_ptr, gen_lc_ptr, gen_lc, gen_mask, ncol, dl, idx)
    while True:
        bg = -1
        bv = 0.0
        for g in range(G):
            if gbest[g] > bv:
                bv = gbest[g]
                bg = g
        if bg < 0:
            break
        f = gf[bg]
        for t in range(gen_ptr[bg + 1] - gen_ptr[bg]):
            if (f >> t) & 1:
                v = gen_q[gen_ptr[bg] + t]
                e[v] ^= 1
                for x in range(q_ptr[v], q_ptr[v + 1]):
                    j = q_chk[x]
                    s[j] ^= 1
                    for y in range(cg_ptr[j], cg_ptr[j + 1]):
                        dirty[cg[y]] = 1
        for g in range(G):
            if dirty[g]:
                dirty[g] = 0
                gbest[g], gf[g] = gen_best_grid(g, s, gen_ptr, gen_lc_ptr, gen_lc, gen_mask, ncol, dl, idx)
    for j in range(len(s)):
        if s[j]:
            return 0
    return 1


class SSF:
    """SSF on a code from uli.hgp.HGPCode; decode(s0) -> (cleared, correction)."""

    def __init__(self, code, full=False):
        self.C, self.full = code, full
        G = len(code.gen_ptr) - 1
        self.gbest, self.gf, self.dirty = np.zeros(G), np.zeros(G, dtype=np.int64), np.zeros(G, dtype=np.uint8)
        self.ncol = int(code.H.sum(1).max())                   # first-block qubits of a generator come first
        assert (code.H.sum(1) == self.ncol).all()
        self.s, self.ehat = np.zeros(code.m, np.uint8), np.zeros(code.N, np.uint8)

    def decode(self, s0):
        C = self.C
        self.s[:] = s0
        self.ehat[:] = 0
        if self.full:
            ok = ssf_full(self.s, self.ehat, C.gen_ptr, C.gen_q, C.gen_lc_ptr, C.gen_lc, C.gen_mask, C.cg_ptr, C.cg,
                          C.q_ptr, C.q_chk, self.gbest, self.gf, self.dirty)
        else:
            ok = ssf_grid(self.s, self.ehat, C.gen_ptr, C.gen_q, C.gen_lc_ptr, C.gen_lc, C.gen_mask, C.cg_ptr, C.cg,
                          C.q_ptr, C.q_chk, self.ncol, self.gbest, self.gf, self.dirty)
        return bool(ok), self.ehat
