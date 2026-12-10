"""The generalized bicycle codes of codes/gb: H_X = [A | B], H_Z = [B^T | A^T] with A = a(P), B = b(P) for P the right
cyclic shift of size l (A[j, k] = a_{(j - k) mod l}).
  gb_n900   [[900, 50, 15]] of Panteleev and Kalachev (Quantum 5, 585, appendix A): l = 450,
            a = 1 + x^97 + x^372 + x^425, b = 1 + x^50 + x^265 + x^390
  gb_n1800  [[1800, 50]], the same construction at l = 900: a and b of weight 4, each a multiple of x^25 + 1 (two pairs of
            exponents congruent mod 25), so k = 2 deg gcd(a, b, x^l + 1) = 50; no 4-cycles; the first of three random
            draws (seed 900), chosen by a short BP-OSD comparison; d <= l / 25 = 36 (the vector (x^l + 1) / (x^25 + 1)
            lies in ker H_X).  a = 1 + x^300 + x^423 + x^448, b = 1 + x^209 + x^384 + x^400
python -m scripts.gb_codes      (writes codes/gb/gb_n900.npz, codes/gb/gb_n1800.npz)
"""
import numpy as np

CODES = {"gb_n900": (450, [0, 97, 372, 425], [0, 50, 265, 390]),
         "gb_n1800": (900, [0, 300, 423, 448], [0, 209, 384, 400])}


def circ(l, exps):
    A = np.zeros((l, l), np.uint8)
    for e in exps:
        A ^= np.roll(np.eye(l, dtype=np.uint8), e, axis=0)
    return A


def build(l, a, b):
    A, B = circ(l, a), circ(l, b)
    return np.hstack([A, B]), np.hstack([B.T, A.T])


if __name__ == "__main__":
    for name, (l, a, b) in CODES.items():
        HX, HZ = build(l, a, b)
        assert not ((HX.astype(np.int64) @ HZ.T.astype(np.int64)) % 2).any()
        np.savez_compressed(f"codes/gb/{name}.npz", HX=HX, HZ=HZ)
        print(name, HX.shape)
