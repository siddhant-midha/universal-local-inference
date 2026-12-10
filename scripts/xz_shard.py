"""One shard of a sweep with both error types (della/mitten, della/bb): any CSS code given as an npz with H_X, H_Z
(codes/mitten, codes/bb).  Code capacity:  Every shot draws independent
X and Z errors of rate p on the n qubits; Z errors are decoded with H_X and X errors with H_Z; a sector fails if its
syndrome is not cleared or the residual is a logical operator (CSSCode.wrong_class); the shot fails if either sector
fails.  Decoders, the same shots for all (rng [2026, n, round(p 1e6), shard]):
  bp_ms   ldpc BpDecoder, min-sum (scaling 0.625), 100 iterations
  bp_ps   ldpc BpDecoder, product-sum, 100 iterations
  bposd   ldpc BpOsdDecoder, bp_ms followed by OSD-CS of order 9
  <name>  Localinf, Decoder(**variant(name, p)): the Mitten sweep uses t50R2a (R = 2, at most 50 rounds,
          rho = (1 - p) / p, always rule), the BB sweep t100R9r9a (R = 9: the whole Tanner graph; at most 100 rounds;
          rho = 9)
Stops at --maxfail failing shots, --maxshots shots or --maxsecs; the state goes to <out>/n<n>_p<p>_<dec>_s<shard>.json
every 60 s and at the end, and a shard that finds its file resumes from it.
python -m scripts.xz_shard --code codes/mitten/mitten_n975.npz --p 0.02 --dec t50R2a --shard 0 --out out
"""
import argparse
import json
import os
import tempfile
import time

import numpy as np

from uli.css import CSSCode, save_css


def sector_codes(HX, HZ):
    Cs = {}
    for sec, H, Ho in (("Z", HX, HZ), ("X", HZ, HX)):
        fd, path = tempfile.mkstemp(suffix=".npz")
        os.close(fd)
        save_css(path, H, Ho)
        C = CSSCode(path)
        C.hz_echelon()
        os.remove(path)
        Cs[sec] = C
    return Cs


def decoder(name, H, C, p):
    if name in ("bp_ms", "bp_ps"):
        from ldpc import BpDecoder
        kw = dict(bp_method="minimum_sum", ms_scaling_factor=0.625) if name == "bp_ms" else dict(bp_method="product_sum")
        d = BpDecoder(H, error_rate=p, max_iter=100, **kw)
        return lambda s, i: np.asarray(d.decode(s), np.uint8)
    if name == "bposd":
        from ldpc import BpOsdDecoder
        d = BpOsdDecoder(H, error_rate=p, max_iter=100, bp_method="minimum_sum", ms_scaling_factor=0.625,
                         osd_method="osd_cs", osd_order=9)
        return lambda s, i: np.asarray(d.decode(s), np.uint8)
    from uli.decoder import Decoder, variant
    d = Decoder(C, **variant(name, p))
    return lambda s, i: d.decode(s, i)[1].copy()


def main(a):
    t_start = time.time()
    z = np.load(a.code)
    HX, HZ = z["HX"].astype(np.uint8), z["HZ"].astype(np.uint8)
    n = HX.shape[1]
    Cs = sector_codes(HX, HZ)
    decs = {sec: decoder(a.dec, H, Cs[sec], a.p) for sec, H in (("Z", HX), ("X", HZ))}
    os.makedirs(a.out, exist_ok=True)
    out = f"{a.out}/n{n}_p{a.p}_{a.dec}_s{a.shard}.json"
    st = dict(n=n, p=a.p, decoder=a.dec, shard=a.shard, shots=0, fail=0, fail_Z=0, fail_X=0, unsat=0, wrong=0, secs=0.0,
              done=False)
    rng = np.random.default_rng([2026, n, int(round(a.p * 1e6)), a.shard])
    if os.path.exists(out):
        old = json.load(open(out))
        st.update({k: old[k] for k in st if k in old})
        rng.bit_generator.state = old["rng_state"]
        if st["done"]:
            return

    def save(final=False):
        st["done"] = final and (st["fail"] >= a.maxfail or st["shots"] >= a.maxshots)
        json.dump(dict(st, rng_state=rng.bit_generator.state), open(out + ".tmp", "w"))
        os.replace(out + ".tmp", out)

    s0 = {k: np.zeros(Cs[k].m, np.uint8) for k in Cs}
    s1 = {k: np.zeros(Cs[k].m, np.uint8) for k in Cs}
    t0 = last = time.time()
    secs0 = st["secs"]
    while st["shots"] < a.maxshots and st["fail"] < a.maxfail and time.time() - t_start < a.maxsecs:
        errs = {"Z": (rng.random(n) < a.p).astype(np.uint8), "X": (rng.random(n) < a.p).astype(np.uint8)}
        seed = st["shots"] + 1_000_003 * a.shard
        bad = False
        for sec in ("Z", "X"):
            C, e = Cs[sec], errs[sec]
            C.syndrome(e, s0[sec])
            r = e ^ decs[sec](s0[sec].copy(), seed)
            if r.any():
                C.syndrome(r, s1[sec])
                kind = "unsat" if s1[sec].any() else ("wrong" if C.wrong_class(r) else None)
                if kind:
                    st[kind] += 1
                    st[f"fail_{sec}"] += 1
                    bad = True
        st["shots"] += 1
        st["fail"] += bad
        st["secs"] = secs0 + time.time() - t0
        if time.time() - last > 60:
            save()
            last = time.time()
    save(final=True)
    print(json.dumps(st))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--p", type=float, required=True)
    ap.add_argument("--dec", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--maxshots", type=int, default=10 ** 8)
    ap.add_argument("--maxfail", type=int, default=25)
    ap.add_argument("--maxsecs", type=float, default=3300)
    ap.add_argument("--out", default="out")
    main(ap.parse_args())
