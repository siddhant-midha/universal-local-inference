"""Classical distance d(H) of a code file (= the distance of the hypergraph product HGP(H, H)).

Exact by Gray-code enumeration of all 2^k codewords when k <= --exact-max-k (uli.codes.min_weight, numba; k = 40 takes
about an hour on one core); otherwise an upper bound from a randomized information-set search (Lee-Brickell with up
to two information bits) for --secs seconds, which found the exact distance on every code where it is known.
Prints one JSON line.

python -m scripts.distance codes/hgp56_n240.npz [--exact-max-k 40] [--secs 1800]
"""
import argparse
import json
import time

import numpy as np

from uli.codes import gf2_kernel, min_weight


def systematic(H, perm):
    """Codewords with one information bit set, on the columns permuted by perm (rows of a generator matrix)."""
    m, n = H.shape
    A = H[:, perm].copy()
    piv, r = [], 0
    for c in range(n):
        if r == m:
            break
        nz = np.nonzero(A[r:, c])[0]
        if len(nz) == 0:
            continue
        p = r + nz[0]
        if p != r:
            A[[r, p]] = A[[p, r]]
        rows = np.nonzero(A[:, c])[0]
        rows = rows[rows != r]
        A[rows] ^= A[r]
        piv.append(c)
        r += 1
    pset = set(piv)
    free = [c for c in range(n) if c not in pset]
    G = np.zeros((len(free), n), np.uint8)
    for a, f in enumerate(free):
        G[a, perm[f]] = 1
        for i, pc in enumerate(piv):
            if A[i, f]:
                G[a, perm[pc]] = 1
    return G


def search(H, secs, seed=1):
    rng = np.random.default_rng(seed)
    n = H.shape[1]
    best, it, t0 = n, 0, time.time()
    while time.time() - t0 < secs:
        G = systematic(H, rng.permutation(n))
        it += 1
        w = G.sum(1).astype(np.int64)
        best = min(best, int(w.min()))
        Gi = G.astype(np.int64)
        pair = w[:, None] + w[None, :] - 2 * (Gi @ Gi.T)
        np.fill_diagonal(pair, n + 1)
        best = min(best, int(pair.min()))
    return best, it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("code")
    ap.add_argument("--exact-max-k", type=int, default=40)
    ap.add_argument("--secs", type=float, default=1800.0)
    a = ap.parse_args()
    H = (np.load(a.code)["H"] & 1).astype(np.uint8)
    K, _ = gf2_kernel(H)
    k, n = K.shape
    t0 = time.time()
    if k <= a.exact_max_k:
        words = np.zeros((k, (n + 63) // 64), dtype=np.uint64)
        for r in range(k):
            for c in np.nonzero(K[r])[0]:
                words[r, c // 64] |= np.uint64(1) << np.uint64(c % 64)
        out = dict(code=a.code, n=n, k=k, d=int(min_weight(words, k)), exact=True)
    else:
        d, it = search(H, a.secs)
        out = dict(code=a.code, n=n, k=k, d=d, exact=False, information_sets=it)
    out["secs"] = round(time.time() - t0)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
