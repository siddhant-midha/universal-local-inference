"""Upper bounds on the distance of CSS codes from the logical errors of a sweep: the wrong-class failures recorded in
the shard files of scripts/ens_shard.py are redone (same error stream and decoder seed), and each residual (a
nontrivial Z logical) is made lighter by multiplying in Z checks: greedily while that lowers the weight, with
random weight-preserving moves to leave plateaus.  The lightest one found bounds d from above.

python -m scripts.hyp_logicals $ULI_LOCAL/uli-hyp/out --pmax 0.02 --max 40 --out results/hyp/logicals.json
"""
import argparse
import glob
import json
import os
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from numba import njit

from uli import Decoder, load_code, variant
from uli.flood import FloodBP


@njit(cache=True)
def _reduce(r, z_ptr, z_idx, q_ptr_z, q_z, iters, seed):
    """lower the weight of r by adding Z checks; returns the lightest weight seen and that vector in r"""
    np.random.seed(seed)
    m = len(z_ptr) - 1
    w = r.sum()
    best = w
    keep = r.copy()
    stall = 0
    for it in range(iters):
        improved = False
        sup = np.nonzero(r)[0]                                 # checks touching the support, in random order
        ncand = 0
        for v in sup:
            ncand += q_ptr_z[v + 1] - q_ptr_z[v]
        cand = np.empty(ncand, np.int64)
        nc = 0
        for v in sup:
            for y in range(q_ptr_z[v], q_ptr_z[v + 1]):
                cand[nc] = q_z[y]
                nc += 1
        np.random.shuffle(cand[:nc])
        for t in range(nc):
            g = cand[t]
            d = 0
            for x in range(z_ptr[g], z_ptr[g + 1]):
                d += 1 - 2 * r[z_idx[x]]
            if d < 0 or (d == 0 and np.random.random() < 0.05):
                for x in range(z_ptr[g], z_ptr[g + 1]):
                    r[z_idx[x]] ^= 1
                w += d
                if d < 0:
                    improved = True
                if w < best:
                    best = w
                    keep[:] = r
        if not improved:
            stall += 1
            if stall > 20:
                break
        else:
            stall = 0
    r[:] = keep
    return best


def redo(args):
    f, pmax, mx = args
    st = json.load(open(f))
    if st["p"] > pmax + 1e-12:
        return None
    want = {}
    for nshot, inst, dec, kind in st["fail_shots"]:
        if kind == "wrong" and len(want) < mx:
            want.setdefault(nshot, []).append(dec)
    if not want:
        return None
    C = load_code(os.path.join(os.path.dirname(__file__), "..", "codes", st["code"]))
    p = st["p"]
    decs = {k: (FloodBP(C, p) if k == "blbp" else Decoder(C, **variant(k, p))) for ds in want.values() for k in ds}
    import scipy.sparse as sp
    HZc = sp.csr_matrix((np.ones(len(C.hz_idx), np.uint8), C.hz_idx, C.hz_ptr), shape=(len(C.hz_ptr) - 1, C.N)).tocsc()
    HZc.sort_indices()
    rng = np.random.default_rng([1, int(round(p * 1e6)), int(st["family"]), st["n"], st["shard"], 2026])
    s0 = np.zeros(C.m, np.uint8)
    out = []
    for i in range(max(want) + 1):
        e = (rng.random(C.N) < p).astype(np.uint8)
        dseed = int(rng.integers(1 << 62))
        if i not in want:
            continue
        C.syndrome(e, s0)
        for k in want[i]:
            res, eh = decs[k].decode(s0) if k == "blbp" else decs[k].decode(s0, dseed)
            r = (e ^ eh).astype(np.int64)
            w0 = int(r.sum())
            w = _reduce(r, C.hz_ptr, C.hz_idx, HZc.indptr.astype(np.int64), HZc.indices.astype(np.int64), 400, i)
            out.append(dict(N=C.N, p=p, dec=k, shot=i, w_residual=w0, w_reduced=int(w), status=res,
                            support=np.nonzero(r)[0].tolist() if w <= 40 else None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--pmax", type=float, default=0.02)
    ap.add_argument("--max", type=int, default=40, help="wrong-class failures redone per shard file")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.src, "*", "s*.json")))
    rows = []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(redo, [(f, a.pmax, a.max) for f in files]):
            if r:
                rows += r
    json.dump(rows, open(a.out, "w"))
    by = defaultdict(list)
    for r in rows:
        by[r["N"]].append(r)
    for N in sorted(by):
        ws = sorted(r["w_reduced"] for r in by[N])
        print(f"n = {N}: {len(ws)} logical errors redone; lightest after reduction {ws[0]} (residual weights "
              f"{min(r['w_residual'] for r in by[N])}-{max(r['w_residual'] for r in by[N])}); reduced weights {ws[:12]}")


if __name__ == "__main__":
    main()
