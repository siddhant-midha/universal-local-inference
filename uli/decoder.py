"""The decoder: local single-qubit moves chosen by belief propagation (BP) around one check at a time.

    repeat
      pick a random unsatisfied check c that is not declined;
      no qubit of c has a positive syndrome gain                   -> decline c;
      BP for the tilted LocalInf measure with c as a hard check (every other check soft with weight
      rho^{q sigma}, sigma = +1 unsatisfied / -1 satisfied, every qubit weight 1/rho when flipped), messages passed
      only on the checks within R steps of c, the checks further out entering as fixed prior-only fields;
      v = the qubit of c with the largest marginal;
      marginal > 1/2 and gain(v) > 0 (and, with the certificate, BP settled)   -> flip v;
      otherwise                                                    -> decline c;
    after a flip of v the declined checks sharing a qubit with a check of v are looked at again at once, the other
    declined checks only when no other check is left; the decoder stops when the syndrome is cleared (success),
    when every unsatisfied check is declined since the last flip (stall), or after a + b |s0| BP runs (given up).

DEFAULT (Decoder(code)):  R = 2, synchronous updates (every inside check from the messages of the previous round),
damping 1/2, at most 100 rounds (stopping early once the log-odds of the qubits of c move by < 0.01 in a round),
a fixed rho = RHO (21) and q = 7, and no certificate: the proposal is used whether or not BP settled.  Messages start
afresh at every check; nothing is kept between decisions.

VARIANTS, only when asked for (keyword arguments of Decoder, or a name for variant()):
    rho=None, p=p        rho = (1 - p) / p
    certificate=True     a check whose BP has not settled is declined; its proposal is used only as a fallback,
                         when no other move is left anywhere (fallback=False: stall instead)
    schedule="serial"    serial sweeps from the outermost checks to the centre, stop on beliefs moving < 1e-3, at
                         most 50 sweeps ("serial-centre": the centre first)
    R=1, rounds=T, damp, tol, min_rounds
    lightcone=True       synchronous BP on the whole graph for exactly `rounds` steps from uniform messages: the
                         strict light cone of radius `rounds`, no region and no fields
    nonimproving="stuck" when the decoder would stall, every unsatisfied check is looked at once more with the gain
                         rule switched off: no check is declined for want of a positive-gain qubit, and the BP choice
                         (marginal > 1/2) is flipped even if its gain is 0 or negative; after that flip the usual
                         rule applies again.  Until the first stall the decoder is the default one, move for move
    nonimproving="always" the gain rule is never used: every check gets BP and its choice is flipped if its
                         marginal is > 1/2
                         In both, a qubit can be flipped by a move of gain <= 0 at most once per syndrome (so the
                         decoder ends: the other moves lower the syndrome weight); stats[7] counts these moves, stats[8]
                         the times "stuck" switched the rule off (> 0 exactly when the default decoder stalls).
Names used in the sweeps: see variant().

Kernel: log-odds messages stored as odds ratios r = exp(log-odds), so a message needs no transcendental function:
    qubit -> check   1 - 2 P = (r - B) / (r + B),   B = odds of the qubit from everything, r = the check's own message;
    check -> qubit   r_new = (1 + t delta) / (1 - t delta),  delta = product of the (1 - 2 P) of the other qubits,
                     t = 1 for the centre and tanh(+- q ln(rho) / 2) for a soft check;
    damping 1/2 in log-odds = geometric mean, r <- sqrt(r_new r)   (any other damping: a power).
Ratios are clipped to exp(+-60).  The decoder loop is compiled too; gains are kept incrementally
(gain = 2 u(v) - deg v, u = number of unsatisfied checks on v), as are the eligible and declined check lists.
"""
import re
import time

import numpy as np
from numba import njit, objmode

RHO = 21.0                                                     # default fixed rho (p = 4.5% in (1 - p) / p)
BIG, SMALL = np.exp(60.0), np.exp(-60.0)


def leaf_fields(q, lnrho, maxw):
    """phi[sigma01, w]: log-odds field a check of weight w sends to one of its qubits when the other w - 1 carry
    only their prior; sigma01 = 1 for an unsatisfied check."""
    phi = np.zeros((2, maxw + 1))
    d = np.tanh(0.5 * lnrho)                                   # 1 - 2 P(flip) under the prior
    for w in range(1, maxw + 1):
        delta = d ** (w - 1)
        pe, po = 0.5 * (1 + delta), 0.5 * (1 - delta)
        for s01, sg in ((0, -1.0), (1, 1.0)):
            lw = sg * q * lnrho
            phi[s01, w] = np.logaddexp(np.log(pe) + lw, np.log(max(po, 1e-300))) - \
                np.logaddexp(np.log(pe), np.log(max(po, 1e-300)) + lw)
    return phi


@njit(cache=True)
def _check_update(t, tt, damp, half, flood, eptr, evar, L, tot, dbuf, pre, Lnew):
    """Messages of local check t to its qubits.  flood: written to Lnew, nothing else changes."""
    e0 = eptr[t]
    d = eptr[t + 1] - e0
    pre[0] = 1.0
    for k in range(d):
        T_ = tot[evar[e0 + k]]
        r_ = L[e0 + k]
        x_ = (r_ - T_) / (r_ + T_)                             # 1 - 2 P(flip) from everything but this check
        dbuf[k] = x_
        pre[k + 1] = pre[k] * x_
    suf = tt
    for k in range(d - 1, -1, -1):
        delta = pre[k] * suf
        suf *= dbuf[k]
        num = 1.0 + delta
        den = 1.0 - delta
        if den <= 0.0:
            new = BIG
        elif num <= 0.0:
            new = SMALL
        else:
            new = num / den
        e = e0 + k
        r_ = L[e]
        if half:
            new = np.sqrt(new * r_)
        elif damp > 0.0:
            new = new ** (1.0 - damp) * r_ ** damp
        if new > BIG:
            new = BIG
        elif new < SMALL:
            new = SMALL
        if flood:
            Lnew[e] = new
        else:
            tot[evar[e]] *= new / r_
            L[e] = new


@njit(cache=True)
def region_build(c, R, chk_ptr, chk_q, q_ptr, q_chk, cpos, qpos, clist, qlist, eptr, evar, lay):
    """Bookkeeping of one BP run: the checks within R steps of c, by distance (clist; lay[r] = number of checks
    within r steps), their qubits (qlist; the qubits of c first) and the edges (eptr, evar: local qubit of each
    check slot).  cpos and qpos (global -> local, -1 elsewhere) are left set; region_reset clears them.
    Returns (number of checks, number of qubits)."""
    lay[0] = 1
    nc = 1
    clist[0] = c
    cpos[c] = 0
    start = 0
    for r in range(R):
        end = nc
        for t in range(start, end):
            a = clist[t]
            for x in range(chk_ptr[a], chk_ptr[a + 1]):
                v = chk_q[x]
                for y in range(q_ptr[v], q_ptr[v + 1]):
                    b = q_chk[y]
                    if cpos[b] < 0:
                        cpos[b] = nc
                        clist[nc] = b
                        nc += 1
        start = end
        lay[r + 1] = nc
    nq = 0
    ne = 0
    for t in range(nc):
        a = clist[t]
        eptr[t] = ne
        for x in range(chk_ptr[a], chk_ptr[a + 1]):
            v = chk_q[x]
            i = qpos[v]
            if i < 0:
                i = nq
                qpos[v] = nq
                qlist[nq] = v
                nq += 1
            evar[ne] = i
            ne += 1
    eptr[nc] = ne
    return nc, nq


@njit(cache=True)
def region_reset(nc, nq, cpos, qpos, clist, qlist):
    for t in range(nc):
        cpos[clist[t]] = -1
    for i in range(nq):
        qpos[qlist[i]] = -1


@njit(cache=True)
def bp_centre(c, s, tq, R, par, ftab, ief, usat, chk_ptr, chk_q, q_ptr, q_chk,
              cpos, qpos, clist, qlist, eptr, evar, L, tot, dbuf, pre, prev, tot0, Lnew):
    """One BP run for the centre check c: region_build, bp_run, region_reset.  Returns (settled, sweeps)."""
    lay = np.empty(R + 2, dtype=np.int64)
    nc, nq = region_build(c, R, chk_ptr, chk_q, q_ptr, q_chk, cpos, qpos, clist, qlist, eptr, evar, lay)
    settled, it = bp_run(s, tq, R, par, ftab, ief, usat, q_ptr, nc, nq, lay, clist, qlist, eptr, evar, L, tot, dbuf,
                         pre, prev, Lnew)
    region_reset(nc, nq, cpos, qpos, clist, qlist)
    return settled, it


@njit(cache=True)
def bp_run(s, tq, R, par, ftab, ief, usat, q_ptr, nc, nq, lay, clist, qlist, eptr, evar, L, tot, dbuf, pre, prev,
           Lnew):
    """BP on a region built by region_build.  Returns (settled, sweeps); prev[:k] holds P(flip) of the qubits of
    the centre check in chk_q order.
    par = [tol, max_sweeps, damping, min_sweeps, schedule, criterion, cap, fixed]:
      schedule   0 serial, outermost checks first and the centre last; 1 serial, centre first; 2 synchronous (all
                 checks from the messages of the previous sweep);
      criterion  0 settled when the beliefs of the qubits of c move by < tol in a sweep; 1 when their log-odds,
                 clipped to +-cap, move by < tol;
      fixed      1: synchronous BP on the whole graph for exactly T = max_sweeps steps from uniform messages, and
                 the result is used as it is (always "settled").  After T steps the beliefs of the qubits of c
                 depend only on the checks within T steps of c, so only those are built (the caller passes
                 R = T), no field is put on the boundary, and step t updates only the checks within T - t + 1
                 steps (the others can no longer reach c).
                 2: the usual region (checks within R steps, fixed fields outside), at most T = max_sweeps
                 sweeps, and the result is used whether or not the beliefs have stopped moving (always
                 "settled"); the sweeps stop early once they have (tol = 0: never, exactly T sweeps)."""
    tol, max_sweeps, damp, min_sweeps = par[0], int(par[1]), par[2], int(par[3])
    sched, crit, cap, fixed = int(par[4]), int(par[5]), par[6], int(par[7])
    # A qubit starts from its prior times the fixed fields of the checks outside: ftab = prior times the fields of
    # all its checks (a function of its degree and of its number of unsatisfied checks, all checks having the same
    # weight), with the fields of the checks inside divided out (in the order of clist).  Messages start at 0.
    for i in range(nq):
        v = qlist[i]
        tot[i] = ftab[0, 0] if fixed == 1 else ftab[q_ptr[v + 1] - q_ptr[v], usat[v]]
    for t in range(nc):
        fa = ief[s[clist[t]]]
        for e in range(eptr[t], eptr[t + 1]):
            if fixed != 1:
                tot[evar[e]] *= fa
            L[e] = 1.0
    ne = eptr[nc]
    k0 = eptr[1]
    flood = sched == 2 or fixed == 1
    for i in range(k0):
        prev[i] = 1e18                                         # no settling on the first sweep
    half = damp == 0.5
    settled = False
    it = 0
    while it < max_sweeps:
        it += 1
        if flood:
            na = nc
            if fixed == 1:
                na = lay[min(max(max_sweeps - it + 1, 0), R)]
            for t in range(na):
                tt = 1.0 if t == 0 else (tq if s[clist[t]] else -tq)
                _check_update(t, tt, damp, half, True, eptr, evar, L, tot, dbuf, pre, Lnew)
            for e in range(eptr[na]):
                tot[evar[e]] *= Lnew[e] / L[e]
                L[e] = Lnew[e]
        elif sched == 0:
            for t in range(nc - 1, -1, -1):                    # outermost checks first, the centre last
                tt = 1.0 if t == 0 else (tq if s[clist[t]] else -tq)
                _check_update(t, tt, damp, half, False, eptr, evar, L, tot, dbuf, pre, Lnew)
        else:
            for t in range(nc):                                # the centre first
                tt = 1.0 if t == 0 else (tq if s[clist[t]] else -tq)
                _check_update(t, tt, damp, half, False, eptr, evar, L, tot, dbuf, pre, Lnew)
        res = 0.0
        for i in range(k0):
            if crit == 0:
                b_ = tot[i] / (1.0 + tot[i])
            else:
                b_ = np.log(tot[i])
                if b_ > cap:
                    b_ = cap
                elif b_ < -cap:
                    b_ = -cap
            r_ = abs(b_ - prev[i])
            if r_ > res:
                res = r_
            prev[i] = b_
        if fixed != 1 and it >= min_sweeps and res < tol:
            settled = True
            break
    if fixed:
        settled = True
    for i in range(k0):
        prev[i] = tot[i] / (1.0 + tot[i])
    return settled, it


@njit(cache=True)
def _push(lst, pos, n, j):
    lst[n] = j
    pos[j] = n
    return n + 1


@njit(cache=True)
def _drop(lst, pos, n, j):
    i = pos[j]
    last = lst[n - 1]
    lst[i] = last
    pos[last] = i
    pos[j] = -1
    return n - 1


@njit(cache=True)
def decode(s, ehat, seed, R, par, q, lnrho, ftab, ief, fallback, ba, bb,
           chk_ptr, chk_q, q_ptr, q_chk, usat, act, apos, dec, dpos, stamp, fbv,
           cpos, qpos, clist, qlist, eptr, evar, L, tot, dbuf, pre, prev, tot0, Lnew, stats, lay, timing, tstat,
           use_regions, coff, qoff, eoff, Call, Qall, Eall, eptr_w, nonimp, tabu):
    """Decode syndrome s (changed in place); the correction is written to ehat.
    Returns 1 = syndrome cleared, 0 = stalled, 2 = given up (budget).
    stats += [BP runs, BP sweeps, flips, fallback flips, declined (no gain), declined (BP), message updates,
              flips of gain <= 0, times stuck (nonimp = 1)].
    nonimp: 0 = only positive-gain flips; 1 = flips of gain <= 0 once the decoder is stuck; 2 = always (tabu[v] = 1
    once v has had such a flip: it cannot have another).
    timing: tstat[0] += seconds spent building and clearing the regions (region_build, region_reset).
    use_regions: the region of check c is read from precomputed arrays (uli/regions.py): its checks
    Call[coff[c]:coff[c + 1]], qubits Qall[qoff[c]:qoff[c + 1]] and edges Eall[eoff[c]:eoff[c + 1]] (eptr_w[t] = t w);
    nothing is built during decoding."""
    np.random.seed(seed)
    m = len(chk_ptr) - 1
    N = len(q_ptr) - 1
    tq = np.tanh(0.5 * q * lnrho)
    ehat[:] = 0
    usat[:] = 0
    nact = 0
    ndec = 0
    for j in range(m):
        apos[j] = -1
        dpos[j] = -1
        stamp[j] = 0
        if s[j]:
            nact = _push(act, apos, nact, j)
            for x in range(chk_ptr[j], chk_ptr[j + 1]):
                usat[chk_q[x]] += 1
    nuns = nact
    maxev = ba + bb * nuns
    epoch = 1
    nev = 0
    free = nonimp == 2                                         # the gain rule is off
    if nonimp:
        tabu[:] = 0
    while True:
        if nuns == 0:
            return 1
        v = -1
        if nact == 0:
            rel = 0
            i = 0
            while i < ndec:                                    # declined before the last flip: look again
                c = dec[i]
                if stamp[c] != epoch:
                    ndec = _drop(dec, dpos, ndec, c)
                    nact = _push(act, apos, nact, c)
                    rel += 1
                else:
                    i += 1
            if rel > 0:
                continue
            if fallback:
                bg = 0                                         # the uncertified proposal with the largest gain
                nb = 0
                for i in range(ndec):
                    u = fbv[dec[i]]
                    if u >= 0:
                        g = 2 * usat[u] - (q_ptr[u + 1] - q_ptr[u])
                        if g > bg:
                            bg = g
                            nb = 1
                            v = u
                        elif g == bg and g > 0:
                            nb += 1
                            if np.random.randint(nb) == 0:
                                v = u
            if v < 0:
                if nonimp == 1 and not free:                   # stuck: every unsatisfied check once more, gain
                    free = True                                # rule off
                    stats[8] += 1
                    while ndec > 0:
                        c = dec[ndec - 1]
                        ndec = _drop(dec, dpos, ndec, c)
                        nact = _push(act, apos, nact, c)
                    continue
                return 0
            stats[3] += 1
        else:
            c = act[np.random.randint(nact)]
            stamp[c] = epoch
            if nev > maxev:
                return 2
            gm = -1
            for x in range(chk_ptr[c], chk_ptr[c + 1]):
                u = chk_q[x]
                g = 2 * usat[u] - (q_ptr[u + 1] - q_ptr[u])
                if g > gm:
                    gm = g
            if gm <= 0 and not free:
                nact = _drop(act, apos, nact, c)
                ndec = _push(dec, dpos, ndec, c)
                fbv[c] = -1
                stats[4] += 1
                continue
            if use_regions:
                nc = coff[c + 1] - coff[c]
                nq = qoff[c + 1] - qoff[c]
                settled, its = bp_run(s, tq, R, par, ftab, ief, usat, q_ptr, nc, nq, lay, Call[coff[c]:coff[c + 1]],
                                      Qall[qoff[c]:qoff[c + 1]], eptr_w, Eall[eoff[c]:eoff[c + 1]], L, tot, dbuf, pre,
                                      prev, Lnew)
                ne_ = eptr_w[nc]
            else:
                t0 = t1 = 0.0
                if timing:
                    with objmode(t0="float64"):
                        t0 = time.perf_counter()
                nc, nq = region_build(c, R, chk_ptr, chk_q, q_ptr, q_chk, cpos, qpos, clist, qlist, eptr, evar, lay)
                if timing:
                    with objmode(t1="float64"):
                        t1 = time.perf_counter()
                    tstat[0] += t1 - t0
                settled, its = bp_run(s, tq, R, par, ftab, ief, usat, q_ptr, nc, nq, lay, clist, qlist, eptr, evar, L,
                                      tot, dbuf, pre, prev, Lnew)
                ne_ = eptr[nc]
                if timing:
                    with objmode(t0="float64"):
                        t0 = time.perf_counter()
                region_reset(nc, nq, cpos, qpos, clist, qlist)
                if timing:
                    with objmode(t1="float64"):
                        t1 = time.perf_counter()
                    tstat[0] += t1 - t0
            nev += 1
            stats[0] += 1
            stats[1] += its
            stats[6] += its * ne_
            k = chk_ptr[c + 1] - chk_ptr[c]
            bt = 0
            for t in range(1, k):
                if prev[t] > prev[bt]:
                    bt = t
            u = chk_q[chk_ptr[c] + bt]
            g = 2 * usat[u] - (q_ptr[u + 1] - q_ptr[u])
            if settled and prev[bt] > 0.5 and (g > 0 or (free and tabu[u] == 0)):
                v = u
                if g <= 0:
                    tabu[u] = 1
                    stats[7] += 1
            else:
                nact = _drop(act, apos, nact, c)
                ndec = _push(dec, dpos, ndec, c)
                fbv[c] = u if (prev[bt] > 0.5 and not settled) else -1
                stats[5] += 1
                continue
        # flip v
        ehat[v] ^= 1
        stats[2] += 1
        epoch += 1
        if nonimp == 1:
            free = False
        for y in range(q_ptr[v], q_ptr[v + 1]):
            j = q_chk[y]
            if s[j]:
                s[j] = 0
                nuns -= 1
                for x in range(chk_ptr[j], chk_ptr[j + 1]):
                    usat[chk_q[x]] -= 1
                if apos[j] >= 0:
                    nact = _drop(act, apos, nact, j)
                if dpos[j] >= 0:
                    ndec = _drop(dec, dpos, ndec, j)
            else:
                s[j] = 1
                nuns += 1
                for x in range(chk_ptr[j], chk_ptr[j + 1]):
                    usat[chk_q[x]] += 1
                nact = _push(act, apos, nact, j)
        for y in range(q_ptr[v], q_ptr[v + 1]):                # declined checks next to the flip: look again now
            j = q_chk[y]
            for x in range(chk_ptr[j], chk_ptr[j + 1]):
                u = chk_q[x]
                for y2 in range(q_ptr[u], q_ptr[u + 1]):
                    j2 = q_chk[y2]
                    if dpos[j2] >= 0:
                        ndec = _drop(dec, dpos, ndec, j2)
                        nact = _push(act, apos, nact, j2)


SCHED = {"serial": 0, "serial-centre": 1, "sync": 2}


class Decoder:
    """Scratch arrays for one code and one set of options; decode(s0, seed) -> (status, correction).
    status: 1 = syndrome cleared, 0 = stalled, 2 = given up (budget).  See the module docstring for the options.
    timing=True: self.tstat[0] accumulates the seconds spent building and clearing the R-step regions (bookkeeping
    that does not depend on the syndrome), so that the time of the inference itself is the rest.
    regions: precomputed regions of every check (uli.regions.Regions for this code and R); then no region is built
    while decoding (and tstat stays 0)."""

    def __init__(self, code, rho=RHO, p=None, q=7.0, R=2, schedule="sync", rounds=None, certificate=False,
                 damp=0.5, tol=None, min_rounds=None, lightcone=False, fallback=True, budget=(5000.0, 2.0),
                 timing=False, regions=None, nonimproving=None):
        if rho is None:
            assert p is not None, "rho=None means rho = (1 - p) / p: give p"
            rho = (1 - p) / p
        serial = schedule != "sync" and not lightcone
        if rounds is None:
            rounds = 50 if serial else 100
        if tol is None:
            tol = 1e-3 if serial else 0.01
        if min_rounds is None:
            min_rounds = 2 if serial else 3
        self.C, self.q, self.lnrho, self.rho = code, q, float(np.log(rho)), rho
        self.R = rounds if lightcone else R
        self.fallback, self.budget = fallback, budget
        self.nonimp = {None: 0, "stuck": 1, "always": 2}[nonimproving]
        fixed = 1 if lightcone else (0 if certificate else 2)
        sched = 2 if lightcone else SCHED[schedule]
        crit = 0 if serial else 1                              # stop on beliefs (serial) or clipped log-odds
        self.par = np.array([tol, rounds, damp, min_rounds, sched, crit, 30.0, fixed], dtype=np.float64)
        C = code
        w = np.diff(C.chk_ptr)
        maxw, maxd = int(w.max()), int(np.max(np.diff(C.q_ptr)))
        assert (w == maxw).all(), "the kernel assumes that all checks have the same weight"
        ephi = np.exp(leaf_fields(q, self.lnrho, maxw)[:, maxw])           # prior-only field of a check: sat, unsat
        self.ief = 1.0 / ephi
        self.ftab = np.array([[np.exp(-self.lnrho) * ephi[1] ** u * ephi[0] ** max(d - u, 0) for u in range(maxd + 1)]
                              for d in range(maxd + 1)])                   # ftab[0, 0] = the prior alone
        E = len(C.chk_q)
        i32 = np.int32
        self.usat = np.zeros(C.N, i32)
        self.act, self.apos, self.dec, self.dpos = (np.zeros(C.m, i32) for _ in range(4))
        self.stamp, self.fbv = np.zeros(C.m, np.int64), np.zeros(C.m, i32)
        self.cpos, self.qpos = -np.ones(C.m, i32), -np.ones(C.N, i32)
        self.clist, self.qlist = np.zeros(C.m, i32), np.zeros(C.N, i32)
        self.eptr, self.evar, self.L = np.zeros(C.m + 1, np.int64), np.zeros(E, i32), np.zeros(E)
        self.tot, self.tot0, self.Lnew = np.zeros(C.N), np.zeros(C.N), np.zeros(E)
        self.dbuf, self.pre, self.prev = np.zeros(maxw), np.zeros(maxw + 1), np.zeros(maxw)
        self.s, self.ehat = np.zeros(C.m, np.uint8), np.zeros(C.N, np.uint8)
        self.stats = np.zeros(9, np.int64)      # BP runs, rounds, flips, fallback flips, declined (no gain), (BP),
                                                # message updates (edges of the region x rounds, summed over runs),
                                                # flips of gain <= 0, times stuck (nonimproving)
        self.tabu = np.zeros(C.N, np.int8)
        self.timing, self.tstat = timing, np.zeros(1)          # tstat[0]: seconds in region bookkeeping (timing=True)
        self.lay = np.zeros(self.R + 2, np.int64)
        if regions is not None:                                # precomputed regions (uli/regions.py)
            assert not lightcone and regions.R == self.R and regions.w == maxw and regions.m == C.m, \
                "the regions were made for another code or another R"
            self.use_regions = True
            self.reg = (regions.coff, regions.qoff, regions.eoff, regions.C, regions.Q, regions.E,
                        np.arange(regions.maxnc + 1, dtype=np.int64) * maxw)
        else:
            self.use_regions = False
            self.reg = (np.zeros(2, np.int64), np.zeros(2, np.int64), np.zeros(2, np.int64), np.zeros(1, np.int32),
                        np.zeros(1, np.int32), np.zeros(1, np.int32), np.zeros(1, np.int64))

    def decode(self, s0, seed):
        C = self.C
        self.s[:] = s0
        st = decode(self.s, self.ehat, seed % (1 << 32), self.R, self.par, self.q, self.lnrho,
                    self.ftab, self.ief, self.fallback, self.budget[0], self.budget[1], C.chk_ptr, C.chk_q, C.q_ptr,
                    C.q_chk, self.usat, self.act, self.apos, self.dec, self.dpos, self.stamp, self.fbv, self.cpos,
                    self.qpos, self.clist, self.qlist, self.eptr, self.evar, self.L, self.tot, self.dbuf, self.pre,
                    self.prev, self.tot0, self.Lnew, self.stats, self.lay, self.timing, self.tstat,
                    self.use_regions, *self.reg, self.nonimp, self.tabu)
        return int(st), self.ehat


def variant(name, p=None):
    """Keyword arguments of Decoder for a decoder name (p is needed where rho = (1 - p) / p):
      bp                                the default: R = 2, synchronous, <= 100 rounds, rho = RHO, no certificate;
      r<R> (or base<R>)                 serial schedule, rho = (1 - p) / p, certificate and fallback: the decoder
                                        of the first whole-graph sweeps;
      fl<R>[r<rho>]                     synchronous to convergence, certificate and fallback ("fl2");
      t<T>R<R>[d<damping %>][x][r<rho>] synchronous for at most T rounds, no certificate; the rounds stop early once
                                        the beliefs have stopped moving (x: never, exactly T rounds);
      s<T>[d<damping %>][r<rho>]        whole graph, exactly T synchronous steps (light cone of radius T), damping 0
                                        unless given.
    Without r<rho> the named variants use rho = (1 - p) / p.  A final u (bp, fl and t names) adds
    nonimproving="stuck" (flips of gain <= 0 once stuck), a final a nonimproving="always"."""
    m = re.fullmatch(r"(bp|fl\d.*|t\d.*)([ua])", name)
    if m:
        return dict(variant(m.group(1), p), nonimproving={"u": "stuck", "a": "always"}[m.group(2)])
    rho = lambda g: dict(rho=float(g)) if g else dict(rho=None, p=p)
    if name == "bp":
        return dict()
    m = re.fullmatch(r"(?:r|base)(\d)", name)
    if m:
        return dict(R=int(m.group(1)), schedule="serial", certificate=True, rho=None, p=p)
    m = re.fullmatch(r"fl(\d)(?:r([\d.]+))?", name)
    if m:
        return dict(R=int(m.group(1)), certificate=True, **rho(m.group(2)))
    m = re.fullmatch(r"s(\d)(?:d(\d+))?(?:r([\d.]+))?", name)
    if m:
        return dict(lightcone=True, rounds=int(m.group(1)), damp=int(m.group(2) or 0) / 100, **rho(m.group(3)))
    m = re.fullmatch(r"t(\d+)R(\d)(?:d(\d+))?(x?)(?:r([\d.]+))?", name)
    if m:
        return dict(R=int(m.group(2)), rounds=int(m.group(1)), tol=0.0 if m.group(4) else 0.01,
                    damp=int(m.group(3)) / 100 if m.group(3) else 0.5, **rho(m.group(5)))
    raise KeyError(name)
