"""GF(2) linear algebra on bit-packed rows (numba), for check matrices with tens of thousands of rows and columns:
echelon form and rank, and whether a vector lies in the row space (reduction by an echelon form).

    P = pack(ptr, idx, ncols)          # CSR rows -> (m, W) uint64, W = ceil(ncols / 64)
    r, piv = echelon(P)                # in place: rows 0..r-1 are an echelon form, piv[i] = leading column of row i
    in_rowspace(P[:r], piv, v)         # v: packed (W,) vector (copied)
"""
import numpy as np
from numba import njit, prange


@njit(cache=True)
def _pack(ptr, idx, out):
    for r in range(len(ptr) - 1):
        for x in range(ptr[r], ptr[r + 1]):
            c = idx[x]
            out[r, c >> 6] ^= np.uint64(1) << np.uint64(c & 63)


def pack(ptr, idx, ncols):
    out = np.zeros((len(ptr) - 1, (ncols + 63) // 64), dtype=np.uint64)
    _pack(np.asarray(ptr, np.int64), np.asarray(idx, np.int64), out)
    return out


def pack_vec(v):
    """0/1 vector -> packed (W,) uint64"""
    out = np.zeros((1, (len(v) + 63) // 64), dtype=np.uint64)
    nz = np.nonzero(v)[0]
    _pack(np.array([0, len(nz)], np.int64), nz.astype(np.int64), out)
    return out[0]


@njit(cache=True, parallel=True)
def echelon(A):
    """Row echelon form of A in place (rows below the rank are left as garbage).  Returns (rank, pivot columns)."""
    m, W = A.shape
    piv = np.empty(m, np.int64)
    r = 0
    tmp = np.empty(W, np.uint64)
    for c in range(W * 64):
        if r == m:
            break
        w = c >> 6
        b = np.uint64(1) << np.uint64(c & 63)
        p = -1
        for i in range(r, m):
            if A[i, w] & b:
                p = i
                break
        if p < 0:
            continue
        if p != r:
            tmp[:] = A[r]
            A[r] = A[p]
            A[p] = tmp
        for i in prange(r + 1, m):
            if A[i, w] & b:
                for k in range(w, W):
                    A[i, k] ^= A[r, k]
        piv[r] = c
        r += 1
    return r, piv[:r].copy()


@njit(cache=True)
def in_rowspace(E, piv, v):
    """Is the packed vector v in the row space of the echelon form E (rows with leading columns piv)?"""
    x = v.copy()
    W = len(x)
    for i in range(len(piv)):
        c = piv[i]
        if (x[c >> 6] >> np.uint64(c & 63)) & np.uint64(1):
            for k in range(c >> 6, W):
                x[k] ^= E[i, k]
    for k in range(W):
        if x[k]:
            return False
    return True
