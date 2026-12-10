"""universal-local-inference: local decoders for hypergraph product codes.

    from uli import HGPCode, Decoder, SSF
    C = HGPCode("codes/hgp56_n120.npz")
    status, correction = Decoder(C).decode(syndrome, seed)    # default: R = 2, synchronous, rho = 21, no certificate
    cleared, correction = SSF(C).decode(syndrome)

Modules: codes (random biregular seeds, GF(2), distance), hgp (the product code), css (any CSS code from H_X, H_Z),
hyperbolic (the {5,3,3,5} codes of arXiv:2001.03568), gf2 (bit-packed GF(2) algebra), decoder (the BP decoder and
its variants), ssf (small-set-flip, product codes only).
"""
import numpy as np

from uli.css import CSSCode
from uli.decoder import Decoder, variant, RHO
from uli.hgp import HGPCode
from uli.ssf import SSF


def load_code(path, ssf=False):
    """CSSCode for files with H_X and H_Z (uli.css), HGPCode for a classical H"""
    return CSSCode(path) if "hx_ptr" in np.load(path).files else HGPCode(path, ssf=ssf)
