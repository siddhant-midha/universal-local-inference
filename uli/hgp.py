"""Hypergraph product codes HGP(H, H) built from the classical parity-check matrix H alone (codes/*.npz hold H):
only what SSF and the BP decoder need.

    H_X = [H (x) I_n | I_m (x) H^T],   H_Z = [I_n (x) H | H^T (x) I_m],   N = n^2 + m^2 qubits (first block n^2),
    Z errors are decoded with H_X (checks = rows of H_X, generators for SSF = rows of H_Z).

Lean representation:
  * no qubit graph;
  * no dense matrix of logical operators: the X logicals are e_i (x) y on the VV block, i in an information set F
    of ker H and y in a basis K of ker H, so a Z residual r with zero syndrome is a logical error iff
    R[F] K^T != 0 (mod 2), R = the VV block of r as an n x n matrix.  ([[219600,3600]] would need 790 MB dense);
  * the SSF tables are built in numba;
  * index arrays are int32.
"""
import numpy as np
import scipy.sparse as sp
from numba import njit

from uli.codes import gf2_kernel


@njit(cache=True)
def ssf_tables(gen_ptr, gen_q, q_ptr, q_chk, m):
    """Per Z generator: its local checks (sorted) and a bitmask per generator qubit over them; per check: the
    generators that see it."""
    G = len(gen_ptr) - 1
    w = 0
    for g in range(G):
        w = max(w, gen_ptr[g + 1] - gen_ptr[g])
    mark = np.full(m, -1, dtype=np.int64)
    lc_ptr = np.zeros(G + 1, dtype=np.int64)
    for g in range(G):
        nl = 0
        for x in range(gen_ptr[g], gen_ptr[g + 1]):
            a = gen_q[x]
            for y in range(q_ptr[a], q_ptr[a + 1]):
                j = q_chk[y]
                if mark[j] != g:
                    mark[j] = g
                    nl += 1
        assert nl <= 64
        lc_ptr[g + 1] = lc_ptr[g] + nl
    lc = np.empty(lc_ptr[G], dtype=np.int32)
    masks = np.zeros((G, w), dtype=np.uint64)
    pos = np.zeros(m, dtype=np.int64)
    cnt = np.zeros(m + 1, dtype=np.int64)
    tmp = np.empty(64, dtype=np.int64)
    mark[:] = -1
    for g in range(G):
        nl = 0
        for x in range(gen_ptr[g], gen_ptr[g + 1]):
            a = gen_q[x]
            for y in range(q_ptr[a], q_ptr[a + 1]):
                j = q_chk[y]
                if mark[j] != g:
                    mark[j] = g
                    tmp[nl] = j
                    nl += 1
        loc = np.sort(tmp[:nl])
        for t in range(nl):
            pos[loc[t]] = t
            lc[lc_ptr[g] + t] = loc[t]
            cnt[loc[t] + 1] += 1
        for t in range(gen_ptr[g + 1] - gen_ptr[g]):
            a = gen_q[gen_ptr[g] + t]
            mk = np.uint64(0)
            for y in range(q_ptr[a], q_ptr[a + 1]):
                mk |= np.uint64(1) << np.uint64(pos[q_chk[y]])
            masks[g, t] = mk
    cg_ptr = np.cumsum(cnt)
    fill = cg_ptr[:-1].copy()
    cg = np.empty(lc_ptr[G], dtype=np.int32)
    for g in range(G):
        for t in range(lc_ptr[g], lc_ptr[g + 1]):
            j = lc[t]
            cg[fill[j]] = g
            fill[j] += 1
    return lc_ptr, lc, masks, cg_ptr, cg


@njit(cache=True)
def syndrome(idx, q_ptr, q_chk, s):
    """Syndrome of the error with support idx, written to s."""
    s[:] = 0
    for v in idx:
        for y in range(q_ptr[v], q_ptr[v + 1]):
            s[q_chk[y]] ^= 1


class HGPCode:
    def __init__(self, path, ssf=True):
        z = np.load(path)
        H = (z["H"] & 1).astype(np.uint8)
        mc, n = H.shape
        self.H, self.n, self.mc = H, n, mc
        self.d = int(z["d"]) if "d" in z.files else 0
        Hs = sp.csr_matrix(H)
        In, Im = sp.identity(n, dtype=np.uint8, format="csr"), sp.identity(mc, dtype=np.uint8, format="csr")
        HX = sp.hstack([sp.kron(Hs, In), sp.kron(Im, Hs.T)]).tocsr()
        HX.sort_indices()
        HXc = HX.tocsc()
        HXc.sort_indices()
        self.m, self.N = HX.shape
        self.chk_ptr, self.chk_q = HX.indptr.astype(np.int64), HX.indices.astype(np.int32)   # check -> qubits
        self.q_ptr, self.q_chk = HXc.indptr.astype(np.int64), HXc.indices.astype(np.int32)   # qubit -> checks
        self.Kker, free = gf2_kernel(H)
        self.free = np.array(free, dtype=np.int64)
        self.KT = self.Kker.T.astype(np.int64)
        self.K = len(free) ** 2
        assert self.Kker.shape[0] == n - mc, "H must have full rank"
        if ssf:                                                # Z generators (rows of H_Z)
            HZ = sp.hstack([sp.kron(In, Hs), sp.kron(Hs.T, Im)]).tocsr()
            HZ.sort_indices()
            self.gen_ptr, self.gen_q = HZ.indptr.astype(np.int64), HZ.indices.astype(np.int32)
            self.gen_lc_ptr, self.gen_lc, self.gen_mask, self.cg_ptr, self.cg = ssf_tables(
                self.gen_ptr, self.gen_q, self.q_ptr, self.q_chk, self.m)

    def syndrome(self, e, out):
        syndrome(np.nonzero(e)[0], self.q_ptr, self.q_chk, out)

    def wrong_class(self, r):
        """Is the zero-syndrome Z residual r a logical error?"""
        R = r[:self.n * self.n].reshape(self.n, self.n)[self.free].astype(np.int64)
        return bool(((R @ self.KT) & 1).any())
