"""Make a classical (dv,dc)-biregular seed with no 4-cycles (unless --max4) and full row rank, and save it for
uli.hgp.HGPCode (the file holds H, the distance d if known, the girth and the seed).
python -m scripts.make_code --n 120 --m 100 --dv 5 --dc 6 --seed 1 --out codes/hgp56_n120.npz
"""
import argparse
import time

import numpy as np

from uli.codes import count_cycles, distance, gf2_rref, random_biregular


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--m", type=int, required=True)
    ap.add_argument("--dv", type=int, default=5)
    ap.add_argument("--dc", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tries", type=int, default=50)
    ap.add_argument("--per-edge", type=int, default=700)
    ap.add_argument("--max4", type=int, default=0, help="largest number of 4-cycles accepted (small dense graphs "
                                                       "cannot avoid them)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    for t in range(a.tries):
        t0 = time.time()
        H = random_biregular(a.n, a.m, a.dv, a.dc, rng, a.per_edge)
        n4, n6 = count_cycles(H)
        rk = len(gf2_rref(H)[1])
        print(f"try {t}: 4-cycles {n4}, 6-cycles {n6}, rank {rk}/{a.m}  [{time.time() - t0:.0f}s]", flush=True)
        if n4 > a.max4 or rk != a.m:
            continue
        d = distance(H)
        k = a.n - rk
        N, K = a.n ** 2 + a.m ** 2, k * k                      # H has full rank: the transposed code is trivial
        girth = 4 if n4 else 6
        print(f"classical [{a.n},{k},{d if d else '?'}] ({a.dv},{a.dc})-regular, girth {girth}; HGP [[{N},{K}]]")
        np.savez_compressed(a.out, H=H, d=d, girth=girth, n4=n4, seed=a.seed)
        return
    raise SystemExit("no valid code found")


if __name__ == "__main__":
    main()
