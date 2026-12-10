"""One shard of one (family, n, p) point of the ensemble study: i.i.d. Z errors of rate p on random hypergraph product
codes of one size, decoded by SSF and by BP decoders on the same errors, with the decode time of every shot.

Ensemble: the point uses the instances codes/ens/hgp<family>_n<n>_i<ii>.npz (scripts/make_ensemble.py).  Shard k
of a point with S shards per round (S divides 20) handles the instances i = k mod S and cycles through them shot by
shot, so the pooled counts of a point are an average over the 20 codes; per-instance counts are kept to test
whether the codes differ by more than binomial noise.  More rounds use shard ids k + 100 r.

Decoders: ssf (uli.ssf.SSF), and names of uli.decoder.variant; the study uses t50R2r<rho>: R = 2, synchronous, at
most 50 rounds with an early stop once the centre beliefs settle, fixed rho, no certificate.

Each decoder stops on its own when, over all shards of the point, it has --target failures (100: error bars of
about 10%), or --cap shots, or --capsecs core-seconds of decoding, or no failure after --zerofrac of --capsecs (so
the low-p points take a bounded share of the compute); a stopped decoder is not run on later errors.  A failure is a
stall, a shot given up at the budget, or a residual that is a logical operator.

Timing, per decoder and shot: wall time of the decode call (time.perf_counter, one core).  For the BP decoders the
time spent building and clearing the R-step regions (bookkeeping that does not depend on the syndrome; Decoder
timing=True) is recorded separately and NOT included in `secs`.  Kept per decoder: the sum and sum of squares of
the per-shot time, a histogram of log10(time) in 0.05-decade bins, the bookkeeping seconds, and for BP the number
of BP runs, rounds and message updates (a hardware-independent work count).  The CPU model and host of every
segment of the run are recorded, with the decode seconds and shots of every decoder in that segment (hosts[i].secs,
hosts[i].shots), so that the time can be split by CPU model.  Resumable: the state of the error stream is written
every --ckpt seconds.

Fixed code instead of an ensemble: --code codes/hgp56_n120.npz (every shard uses that code), optionally with
--regions <dir> of uli.regions for it: the BP decoders then read the precomputed region of each check and build
nothing while decoding (the bookkeeping time is 0).

python -m scripts.ens_shard --family 56 --n 120 --p 0.03 --shard 0 --nshard 4 --decs ssf,t50R2r21 --out <dir>
python -m scripts.ens_shard --code codes/hgp56_n120.npz --regions <dir> --p 0.03 --shard 0 --decs ssf,t50R2r21 --out <dir>
(files: <out>/hgp<family>_n<n>_p<p>/s<shard>.json, with --code <out>/<code name>_p<p>/s<shard>.json)

Decoder blbp: the BP decoder of Breuckmann and Londe (uli.flood, their stopping rule).  --paired: one stopping rule
for all decoders, so that they see the same shots throughout: stop when every decoder has --target failures, or any
decoder has used --capsecs or --cap shots, or none has failed after --zerofrac of --capsecs.

A decoder whose name ends in u (nonimproving="stuck") makes the moves of the decoder without the u until that one
stalls, so the outcome of the latter is known exactly from the same run: it is recorded under the name without the
u (failures and shots only, no time), unless that decoder is run itself.  joint[pattern]: shots by which decoders
failed (pattern: one 0/1 per name of joint_order), counted on the shots that every decoder was run on.
"""
import argparse
import glob
import json
import os
import platform
import re
import socket
import time

import numpy as np

from uli import SSF, Decoder, load_code, variant
from uli.flood import FloodBP
from uli.regions import Regions

FAIL = ("stall", "wrong", "budget")
KEYS = ("shots", "stall", "wrong", "budget", "secs", "secs2", "book", "runs", "rounds", "updates", "flips")
HBINS = (-6.0, 4.0, 200)                                       # log10 seconds: from, to, bins


def cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def aggregate(pdir):
    """Counts of every decoder summed over the shard files of a point."""
    agg = {}
    for f in glob.glob(os.path.join(pdir, "s*.json")):
        try:
            d = json.load(open(f))
        except (json.JSONDecodeError, OSError):
            continue
        for k, x in d["dec"].items():
            a = agg.setdefault(k, dict.fromkeys(KEYS, 0))
            for key in KEYS:
                a[key] += x[key]
    return agg


def new_dec():
    return dict(dict.fromkeys(KEYS, 0), hist=[0] * HBINS[2], inst={}, stopped=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="", help="56 or 510 (taken from the file name with --code)")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--code", default="", help="one fixed code instead of the ensemble")
    ap.add_argument("--regions", default="", help="precomputed regions of --code (uli.regions)")
    ap.add_argument("--p", type=float, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1, help="shards per round of this point (divides --count)")
    ap.add_argument("--count", type=int, default=20, help="instances in the ensemble")
    ap.add_argument("--decs", default="ssf,bp")
    ap.add_argument("--target", type=int, default=100)
    ap.add_argument("--cap", type=int, default=10 ** 9)
    ap.add_argument("--capsecs", type=float, default=36000.0, help="core-seconds per decoder and point")
    ap.add_argument("--zerofrac", type=float, default=0.3, help="no failure after this fraction of --capsecs: stop")
    ap.add_argument("--maxtime", type=float, default=1e9)
    ap.add_argument("--ckpt", type=float, default=60.0)
    ap.add_argument("--paired", action="store_true", help="one stopping rule for all decoders (same shots throughout)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--codes", default="codes/ens")
    ap.add_argument("--warm", action="store_true", help="compile on one shot and exit")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t_start = time.time()
    assert a.count % a.nshard == 0
    decs = a.decs.split(",")
    if a.code:
        stem = os.path.splitext(os.path.basename(a.code))[0]
        mm = re.fullmatch(r"[a-z]+(\d+)_n(\d+).*", stem)        # hgp56_n120, hyp5335_n9792
        a.family, a.n = a.family or mm.group(1), a.n or int(mm.group(2))
        mine, files, name = [0], [a.code], f"{stem}_p{a.p:g}"
    else:
        mine = [i for i in range(a.count) if i % a.nshard == a.shard % a.nshard]
        if a.warm:
            mine = mine[:1]
        files = [os.path.join(a.codes, f"hgp{a.family}_n{a.n}_i{i:02d}.npz") for i in mine]
        name = f"hgp{a.family}_n{a.n}_p{a.p:g}"
    codes = [load_code(f, ssf="ssf" in decs) for f in files]
    reg = None
    if a.regions:
        assert a.code, "--regions needs --code"
        t0 = time.time()
        reg = Regions.load(a.regions, codes[0])
        print(f"regions {a.regions}: {reg.meta['bytes'] / 1e9:.2f} GB loaded in {time.time() - t0:.0f} s", flush=True)
    C0 = codes[0]
    assert all(C.N == C0.N and C.m == C0.m for C in codes)
    W = [{k: (FloodBP(C, a.p) if k == "blbp" else Decoder(C, **variant(k, a.p), timing=reg is None, regions=reg))
          for k in decs if k != "ssf"} for C in codes]
    S = [SSF(C) for C in codes] if "ssf" in decs else None
    pdir = os.path.join(a.out, name)
    path = os.path.join(pdir, f"s{a.shard}.json")
    rng = np.random.default_rng([a.seed, int(round(a.p * 1e6)), int(a.family), a.n, a.shard, 2026])
    st = dict(family=a.family, n=a.n, N=int(C0.N), K=int(C0.K), p=a.p, shard=a.shard, nshard=a.nshard,
              code=os.path.basename(a.code) if a.code else "", regions=bool(reg),
              instances=mine, nshot=0, dec={k: new_dec() for k in decs}, fail_shots=[], hosts=[], done=False)
    if not a.warm:
        os.makedirs(pdir, exist_ok=True)
        if os.path.exists(path):
            st = json.load(open(path))
            rng.bit_generator.state = st["rng_state"]
            for k in decs:
                st["dec"].setdefault(k, new_dec())
        st["hosts"].append(dict(host=socket.gethostname(), cpu=cpu_model(), from_shot=st["nshot"],
                                start=time.strftime("%Y-%m-%d %H:%M:%S"), secs={}, shots={}))
    seg = st["hosts"][-1] if st["hosts"] else dict(secs={}, shots={})   # this run's segment: time on this CPU

    def save():
        st["rng_state"] = rng.bit_generator.state
        json.dump(st, open(path + ".tmp", "w"))
        os.replace(path + ".tmp", path)

    s0 = np.zeros(C0.m, np.uint8)
    lo, hi, nb = HBINS
    while time.time() - t_start < a.maxtime:
        if not a.warm:
            agg = aggregate(pdir)
            for k in decs:
                x = agg.get(k, dict.fromkeys(KEYS, 0))
                fails = sum(x[f] for f in FAIL)
                used = x["secs"] + x["book"]
                st["dec"][k]["stopped"] = bool(fails >= a.target or x["shots"] >= a.cap or used >= a.capsecs
                                               or (fails == 0 and used >= a.zerofrac * a.capsecs))
            if a.paired:                                       # every decoder on every shot until all are done
                X = [agg.get(k, dict.fromkeys(KEYS, 0)) for k in decs]
                F = [sum(x[f] for f in FAIL) for x in X]
                U = [x["secs"] + x["book"] for x in X]
                stop = bool(min(F) >= a.target or any(x["shots"] >= a.cap for x in X) or max(U) >= a.capsecs
                            or (max(F) == 0 and max(U) >= a.zerofrac * a.capsecs))
                for k in decs:
                    st["dec"][k]["stopped"] = stop
        live = [k for k in decs if not st["dec"][k]["stopped"]]
        if not live:
            st["done"] = True
            break
        st["done"] = False
        t_ck = time.time()
        while time.time() - t_ck < a.ckpt:
            kinds = {}
            j = st["nshot"] % len(codes)                      # round robin over this shard's instances
            C, inst = codes[j], mine[j]
            e = (rng.random(C.N) < a.p).astype(np.uint8)
            C.syndrome(e, s0)
            dseed = int(rng.integers(1 << 62))
            for k in live:
                x = st["dec"][k]
                if k == "ssf":
                    t0 = time.perf_counter()
                    ok, corr = S[j].decode(s0)
                    dt = time.perf_counter() - t0
                    res, book = (1 if ok else 0), 0.0
                elif k == "blbp":
                    t0 = time.perf_counter()
                    res, corr = W[j][k].decode(s0)
                    dt = time.perf_counter() - t0
                    book = 0.0
                    x["rounds"] += W[j][k].rounds
                else:
                    D = W[j][k]
                    D.stats[:] = 0
                    D.tstat[:] = 0
                    t0 = time.perf_counter()
                    res, corr = D.decode(s0, dseed)
                    book = float(D.tstat[0])
                    dt = time.perf_counter() - t0 - book
                    for key, val in zip(("runs", "rounds", "flips", "updates"), (D.stats[0], D.stats[1], D.stats[2],
                                                                                D.stats[6])):
                        x[key] += int(val)
                x["shots"] += 1
                x["secs"] += dt
                seg["secs"][k] = seg["secs"].get(k, 0.0) + dt
                seg["shots"][k] = seg["shots"].get(k, 0) + 1
                x["secs2"] += dt * dt
                x["book"] += book
                b = int((np.log10(max(dt, 1e-12)) - lo) / (hi - lo) * nb)
                x["hist"][min(max(b, 0), nb - 1)] += 1
                kind = "stall" if res == 0 else ("budget" if res == 2 else ("wrong" if C.wrong_class(e ^ corr) else ""))
                kinds[k] = kind
                if k != "ssf" and D.nonimp == 1 and k[:-1] not in decs:     # the decoder without u, exactly
                    xb = st["dec"].setdefault(k[:-1], new_dec())
                    kb = "stall" if D.stats[8] > 0 else kind
                    kinds[k[:-1]] = kb
                    xb["shots"] += 1
                    if kb:
                        xb[kb] += 1
                xi = x["inst"].setdefault(str(inst), dict(shots=0, fails=0, secs=0.0))
                xi["shots"] += 1
                xi["secs"] += dt
                if kind:
                    x[kind] += 1
                    xi["fails"] += 1
                    if len(st["fail_shots"]) < 300:           # position in the error stream, to redo the shot later
                        st["fail_shots"].append([st["nshot"], inst, k, kind])
            if len(kinds) > 1 and all(k in kinds for k in decs):
                order = st.setdefault("joint_order", sorted(kinds))
                pat = "".join("1" if kinds[k] else "0" for k in order)
                st.setdefault("joint", {})[pat] = st.get("joint", {}).get(pat, 0) + 1
            st["nshot"] += 1
            if a.warm:
                return
        save()
    save()


if __name__ == "__main__":
    main()
