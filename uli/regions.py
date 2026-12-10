"""The R-step region of every check, computed once per code, so that the decoder builds nothing while decoding.

For check c the region is what uli.decoder.region_build makes: the checks within R steps of c in breadth-first
order (c first), their qubits in order of first appearance (the qubits of c first), and for every check slot the
local index of its qubit.  All checks have the same weight w, so the slots of local check t are t w ... t w + w - 1.
Stored for all checks, concatenated:

    C[coff[c]:coff[c+1]]   global check ids        (int32)
    Q[qoff[c]:qoff[c+1]]   global qubit ids        (int32)
    E[eoff[c]:eoff[c+1]]   local qubit of each slot (int16 if every region has < 32768 qubits, else int32)

The memory is about m (|C| + |Q|) 4 + m |E| 2 bytes: 0.7 GB for [[24400,400]] at R = 2, 2.6 GB for [[50000,10000]].
Save with Regions.save(dir) (one .npy per array and meta.json, which records the code's H checksum); load with
Regions.load(dir, code) (the whole arrays are read into memory, so that no page is fetched while decoding).

python -m uli.regions codes/hgp56_n120.npz /scratch/.../regions/hgp56_n120_R2      (R = 2 by default; --R)
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
from numba import njit

from uli.decoder import region_build, region_reset


@njit(cache=True)
def _sizes(R, m, chk_ptr, chk_q, q_ptr, q_chk, cpos, qpos, clist, qlist, eptr, evar, lay, nc_out, nq_out):
    for c in range(m):
        nc, nq = region_build(c, R, chk_ptr, chk_q, q_ptr, q_chk, cpos, qpos, clist, qlist, eptr, evar, lay)
        nc_out[c] = nc
        nq_out[c] = nq
        region_reset(nc, nq, cpos, qpos, clist, qlist)


@njit(cache=True)
def _fill(R, m, w, chk_ptr, chk_q, q_ptr, q_chk, cpos, qpos, clist, qlist, eptr, evar, lay, coff, qoff, eoff, C, Q, E):
    for c in range(m):
        nc, nq = region_build(c, R, chk_ptr, chk_q, q_ptr, q_chk, cpos, qpos, clist, qlist, eptr, evar, lay)
        for t in range(nc):
            C[coff[c] + t] = clist[t]
        for i in range(nq):
            Q[qoff[c] + i] = qlist[i]
        for e in range(nc * w):
            E[eoff[c] + e] = evar[e]
        region_reset(nc, nq, cpos, qpos, clist, qlist)


def checksum(H):
    return hashlib.sha1(np.ascontiguousarray(H, dtype=np.uint8).tobytes()).hexdigest()


def code_checksum(code):
    """checksum of the classical H of a product code, or the code's own (uli.css.CSSCode.checksum)"""
    return code.checksum() if hasattr(code, "checksum") else checksum(code.H)


class Regions:
    def __init__(self, R, w, m, coff, qoff, eoff, C, Q, E, meta=None):
        self.R, self.w, self.m = R, w, m
        self.coff, self.qoff, self.eoff, self.C, self.Q, self.E = coff, qoff, eoff, C, Q, E
        self.maxnc = int(np.max(np.diff(coff)))
        self.meta = meta or {}

    @classmethod
    def build(cls, code, R=2):
        C_ = code
        w = int(C_.chk_ptr[1] - C_.chk_ptr[0])
        assert (np.diff(C_.chk_ptr) == w).all()
        m, N = C_.m, C_.N
        i32 = np.int32
        cpos, qpos = -np.ones(m, i32), -np.ones(N, i32)
        clist, qlist = np.zeros(m, i32), np.zeros(N, i32)
        eptr, evar, lay = np.zeros(m + 1, np.int64), np.zeros(len(C_.chk_q), i32), np.zeros(R + 2, np.int64)
        nc, nq = np.zeros(m, np.int64), np.zeros(m, np.int64)
        t0 = time.time()
        _sizes(R, m, C_.chk_ptr, C_.chk_q, C_.q_ptr, C_.q_chk, cpos, qpos, clist, qlist, eptr, evar, lay, nc, nq)
        coff = np.concatenate([[0], np.cumsum(nc)]).astype(np.int64)
        qoff = np.concatenate([[0], np.cumsum(nq)]).astype(np.int64)
        eoff = coff * w
        Et = np.int16 if nq.max() < 32768 else np.int32
        C, Q, E = np.zeros(coff[-1], i32), np.zeros(qoff[-1], i32), np.zeros(eoff[-1], Et)
        _fill(R, m, w, C_.chk_ptr, C_.chk_q, C_.q_ptr, C_.q_chk, cpos, qpos, clist, qlist, eptr, evar, lay,
              coff, qoff, eoff, C, Q, E)
        meta = dict(R=R, w=w, m=m, N=N, h_sha1=code_checksum(C_), checks_per_region=[int(nc.min()), float(nc.mean()), int(nc.max())],
                    qubits_per_region=[int(nq.min()), float(nq.mean()), int(nq.max())], E_dtype=np.dtype(Et).name,
                    bytes=int(C.nbytes + Q.nbytes + E.nbytes + 3 * coff.nbytes), build_secs=round(time.time() - t0, 1))
        return cls(R, w, m, coff, qoff, eoff, C, Q, E, meta)

    def save(self, d):
        os.makedirs(d, exist_ok=True)
        for k in ("coff", "qoff", "eoff", "C", "Q", "E"):
            np.save(os.path.join(d, k + ".npy"), getattr(self, k))
        json.dump(self.meta, open(os.path.join(d, "meta.json"), "w"), indent=1)

    @classmethod
    def load(cls, d, code=None):
        meta = json.load(open(os.path.join(d, "meta.json")))
        if code is not None:
            assert meta["h_sha1"] == code_checksum(code) and meta["m"] == code.m, f"{d} was made for another code"
        a = {k: np.load(os.path.join(d, k + ".npy")) for k in ("coff", "qoff", "eoff", "C", "Q", "E")}
        return cls(meta["R"], meta["w"], meta["m"], a["coff"], a["qoff"], a["eoff"], a["C"], a["Q"], a["E"], meta)


def main():
    from uli import load_code
    code, out = sys.argv[1], sys.argv[2]
    R = int(sys.argv[sys.argv.index("--R") + 1]) if "--R" in sys.argv else 2
    reg = Regions.build(load_code(code), R)
    reg.save(out)
    print(json.dumps(dict(code=code, out=out, **reg.meta)))


if __name__ == "__main__":
    main()
