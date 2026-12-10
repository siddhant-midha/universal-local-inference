"""The BP decoder of Breuckmann and Londe, arXiv:2001.03568, Sec. IV-B ("Monte Carlo (perfect measurements)"), as a
baseline on the same shots ("blbp" in scripts/ens_shard.py):

  - sum-product in log-likelihood ratios, prior log((1 - p) / p) (their Eqs. 42 and 44):
        qubit -> check   lp = log((1 - p) / p) + sum of the messages of the other checks of the qubit
        check -> qubit   lq = (-1)^y 2 artanh( prod over the other qubits of the check of tanh(lp / 2) )
  - parallel (flooding) schedule: a round is every qubit sending to all its checks, then every check to all its
    qubits (the first round sends the prior alone);
  - after round r, w_r = weight of the syndrome left when every qubit whose belief to be in error is > 1/2 (total
    log-likelihood ratio < 0) is flipped; stop as soon as w_r = 0 or w_r >= w_{r-1}, with w_0 = |s| (the beliefs
    before any round are the prior < 1/2: nothing is flipped).  Success: w_r = 0 and the residual is not a logical.
    w falls in every round that does not stop, so the decoder ends after at most |s| rounds.
Only the tanh product is guarded numerically (|t| <= 1 - 1e-15, so that artanh stays finite).

    status, correction = FloodBP(code, p).decode(syndrome)        # status 1 = w reached 0, 0 = stopped
"""
import numpy as np
from numba import njit

TMAX = 1.0 - 1e-15


@njit(cache=True)
def _flood(s, chk_ptr, chk_q, q_ptr, q_edge, llr0, mqc, mcq, ehat):
    m = len(chk_ptr) - 1
    th = np.empty(np.max(chk_ptr[1:] - chk_ptr[:-1]))
    N = len(q_ptr) - 1
    for e in range(len(chk_q)):                                # round 1: the qubits send the prior
        mqc[e] = llr0
    wprev = 0
    for c in range(m):
        wprev += s[c]
    r = 0
    while True:
        r += 1
        for c in range(m):                                     # check -> qubit (leave-one-out tanh product)
            a, b = chk_ptr[c], chk_ptr[c + 1]
            sign = -1.0 if s[c] else 1.0
            for e in range(a, b):
                th[e - a] = np.tanh(0.5 * mqc[e])
            for e in range(a, b):
                t = 1.0
                for f in range(a, b):
                    if f != e:
                        t *= th[f - a]
                t = min(max(t, -TMAX), TMAX)
                mcq[e] = sign * 2.0 * np.arctanh(t)
        for v in range(N):                                     # beliefs, hard decision, qubit -> check
            L = llr0
            for y in range(q_ptr[v], q_ptr[v + 1]):
                L += mcq[q_edge[y]]
            for y in range(q_ptr[v], q_ptr[v + 1]):
                e = q_edge[y]
                mqc[e] = L - mcq[e]
            ehat[v] = 1 if L < 0 else 0
        w = 0
        for c in range(m):
            x = s[c]
            for e in range(chk_ptr[c], chk_ptr[c + 1]):
                x ^= ehat[chk_q[e]]
            w += x
        if w == 0:
            return 1, r
        if w >= wprev:
            return 0, r
        wprev = w


class FloodBP:
    def __init__(self, code, p):
        C = code
        self.C, self.llr0 = C, float(np.log((1 - p) / p))
        self.q_edge = np.argsort(C.chk_q, kind="stable").astype(np.int64)    # check-side edge ids, by qubit
        assert (np.diff(C.q_ptr) == np.bincount(C.chk_q, minlength=C.N)).all()
        E = len(C.chk_q)
        self.mqc, self.mcq, self.ehat = np.zeros(E), np.zeros(E), np.zeros(C.N, np.uint8)
        self.rounds = 0

    def decode(self, s0):
        C = self.C
        st, self.rounds = _flood(s0, C.chk_ptr, C.chk_q, C.q_ptr, self.q_edge, self.llr0, self.mqc, self.mcq,
                                 self.ehat)
        return int(st), self.ehat
