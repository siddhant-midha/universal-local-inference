# Bivariate bicycle codes

The bivariate bicycle codes of Bravyi et al., Nature 627, 778 (2024): the gross code [[144, 12, 12]] (l = 12, m = 6,
A = x^3 + y + y^2, B = y^3 + x + x^2) and [[288, 12, 18]] (l = m = 12, A = x^3 + y^2 + y^7, B = y^3 + x + x^2), with
H_X = [A | B], H_Z = [B^T | A^T]; every check has weight 6. Code files: `codes/bb/bb_n{144,288}.npz` (H_X, H_Z).

**Noise and failures.** As for the Mitten codes: independent X and Z errors of rate p, each sector decoded on its own,
the shot fails if either sector fails.

**Previous decoders** (ldpc), on the same shots: BP min-sum (scaling 0.625) and product-sum, 100 iterations each, and
BP-OSD (the min-sum BP, then OSD-CS of order 9). Product-sum BP inside BP-OSD was worse on both codes.

**Localinf.** `t100R9r9a`: BP on the whole Tanner graph (R = 9 covers it), at most 100 rounds per decision, fixed
rho = 9. With rho = (1 - p) / p it stalls at low p (on n = 288 its failure rate is flat at 2-3e-3 from p = 2% to 4%),
and rho = 21 is better on the gross code at p <= 2% but 10x worse on n = 288.

**Results.** On the gross code Localinf is better than BP-OSD by 1.2-2.3x from p = 0.75% to 3% (at 1%: 1.2e-4 against
2.1e-4) and level at 0.5% and from 4% up; BP-OSD's failures there are low-weight errors (weight 3-6 at p = 1%) that BP
did not settle and OSD completed into a weight-12 logical. On [[288, 12, 18]] BP-OSD is better by 1.5-5x from p = 1.5%
up (at 2%: 1.2e-6 against 3.5e-6); at 1.25% Localinf has 5 failures in 1.2 x 10^8 shots (4.1e-8, not drawn) against
8.3e-8 for BP-OSD, and at 1% both have fewer than 10 failures (in 1.6 x 10^8 and 6.5 x 10^8 shots). Both plain BPs
are far behind. About 3 x 10^9 shots in all.

![Bivariate bicycle codes: Localinf, BP min-sum, BP product-sum and BP-OSD, one panel per code](../../results/bb/fig_pub.png)

**Data and figure.** `results/bb/sweep_points.json`; runner `scripts/xz_shard.py`, Della job `della/bb/` (merges the
first runs, job dir `bb-li`).
```
python -m plot_scripts.xz_pub bb results/bb/sweep_points.json results/bb/fig_pub
```
