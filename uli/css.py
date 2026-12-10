"""A general CSS code for the decoders: Z errors, decoded with the X checks H_X; a residual with zero syndrome is a
logical error when it is not in the row space of H_Z.  Same interface as uli.hgp.HGPCode (N, m, K, chk_ptr, chk_q,
q_ptr, q_chk, syndrome, wrong_class), so Decoder, uli.regions and scripts/ens_shard.py take it as it is.

File format (.npz): hx_ptr, hx_idx, hz_ptr, hz_idx (CSR rows), N, and optional metadata (k, d, ...).  The echelon
form of H_Z used by wrong_class is computed on first use and cached next to the code (<path>.hz_echelon.npz).

    C = CSSCode("codes/hyp5335_n9792.npz")
"""
import hashlib
import json
import os

import numpy as np
import scipy.sparse as sp

from uli.gf2 import echelon, in_rowspace, pack, pack_vec
from uli.hgp import syndrome


def save_css(path, HX, HZ, **meta):
    HX, HZ = sp.csr_matrix(HX), sp.csr_matrix(HZ)
    HX.sort_indices()
    HZ.sort_indices()
    np.savez_compressed(path, hx_ptr=HX.indptr.astype(np.int64), hx_idx=HX.indices.astype(np.int32),
                        hz_ptr=HZ.indptr.astype(np.int64), hz_idx=HZ.indices.astype(np.int32), N=HX.shape[1],
                        meta=json.dumps(meta))


def add_meta(path, **kw):
    """add or change metadata of a code file (e.g. k once it is known)"""
    z = dict(np.load(path))
    meta = json.loads(str(z["meta"])) if "meta" in z else {}
    meta.update(kw)
    z["meta"] = json.dumps(meta)
    np.savez_compressed(path, **z)


def rank(ptr, idx, ncols):
    return echelon(pack(ptr, idx, ncols))[0]


class CSSCode:
    def __init__(self, path, ssf=False):
        z = np.load(path)
        self.path, self.N = path, int(z["N"])
        self.meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
        self.hx_ptr, self.hx_idx = z["hx_ptr"].astype(np.int64), z["hx_idx"].astype(np.int32)
        self.hz_ptr, self.hz_idx = z["hz_ptr"].astype(np.int64), z["hz_idx"].astype(np.int32)
        HX = sp.csr_matrix((np.ones(len(self.hx_idx), np.uint8), self.hx_idx, self.hx_ptr), shape=(len(self.hx_ptr) - 1, self.N))
        HXc = HX.tocsc()
        HXc.sort_indices()
        self.m = HX.shape[0]
        self.chk_ptr, self.chk_q = self.hx_ptr, self.hx_idx                                   # check -> qubits
        self.q_ptr, self.q_chk = HXc.indptr.astype(np.int64), HXc.indices.astype(np.int32)   # qubit -> checks
        self.K = int(self.meta.get("k", 0))
        self.d = self.meta["d"] if isinstance(self.meta.get("d"), int) else 0
        self._ech = None

    def checksum(self):
        h = hashlib.sha1()
        for a in (self.hx_ptr, self.hx_idx):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()

    def syndrome(self, e, out):
        syndrome(np.nonzero(e)[0], self.q_ptr, self.q_chk, out)

    def hz_echelon(self):
        if self._ech is None:
            cache = self.path + ".hz_echelon.npz"
            if os.path.exists(cache):
                z = np.load(cache)
                self._ech = (z["E"], z["piv"])
            else:
                P = pack(self.hz_ptr, self.hz_idx, self.N)
                r, piv = echelon(P)
                self._ech = (np.ascontiguousarray(P[:r]), piv)
                tmp = f"{cache}.{os.getpid()}.npz"             # atomic: several jobs may build it at once
                np.savez(tmp, E=self._ech[0], piv=piv)
                os.replace(tmp, cache)
        return self._ech

    def wrong_class(self, r):
        """Is the zero-syndrome Z residual r a logical error (not a product of Z checks)?"""
        E, piv = self.hz_echelon()
        return not in_rowspace(E, piv, pack_vec(r))

    def k(self):
        """N - rank H_X - rank H_Z"""
        E, piv = self.hz_echelon()
        return self.N - rank(self.hx_ptr, self.hx_idx, self.N) - len(piv)
