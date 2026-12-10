# Mitten codes

Lifted-product codes over the group algebras of non-abelian groups G, found by computer search in Bhardwaj et al.,
"High-rate qLDPC processors", arXiv:2607.28795 (n = 5|G|, k = n/5, every check of weight 9); the matrices are those
of github.com/a7b/yarn (processor_codes/mitten).
The three largest: [[630, 126, <=20]], [[780, 156, <=22]] and [[975, 195, <=24]] (distances as listed there). Code
files: `codes/mitten/mitten_n{630,780,975}.npz` (H_X, H_Z), redistributed under the MIT License of a7b/yarn
(`codes/mitten/LICENSE`).

**Noise and failures.** Every shot draws independent X **and** Z errors of rate p; each sector is decoded on its own
(Z errors with H_X, X errors with H_Z), and the shot fails if either sector leaves a syndrome or a logical error.

**Previous decoders** (ldpc), on the same shots: BP min-sum (scaling 0.625) and product-sum, 100 iterations each, and
BP-OSD (the min-sum BP, then OSD-CS of order 9).

**Localinf.** `t50R2a`: the R = 2 region, at most 50 rounds, rho = (1 - p) / p. On these codes the R = 2 region holds
67-100% of the checks, and 50 rounds match 100 within noise, while 20-30 rounds give up to 1.5x more failures at
p = 4%.

**Results.** One panel per code, all four decoders in each. Below p = 2-2.5% the three BP decoders level off while
Localinf keeps falling: at p = 1% on n = 630 Localinf fails at 2.9e-6, BP-OSD at 1.1e-4 and BP at 3-4e-4; on n = 780
and 975 Localinf has 2 failures in 1.0e7 and 1 in 7.2e6 shots at p = 1% (not drawn). Above p = 3% BP-OSD is the best.
Every BP and Localinf failure is a stall (a syndrome is left); every BP-OSD failure is a wrong class, where OSD has
turned a BP failure into a heavy correction (on n = 975 at p = 2%: weight 55-103 for true errors of weight 15-31;
OSD-CS of order 30 or 60 rescues 1 and 4 of 15 such shots). In the same sweep, on the smaller codes of the list,
BP-OSD is the best at every p for n = 150, 200, 300; n = 500 looks like the three shown, and on n = 540 Localinf and
BP-OSD are level at p = 1%.

![Mitten codes: Localinf, BP min-sum, BP product-sum and BP-OSD, one panel per code](../../results/mitten/fig_pub.png)

**Data and figure.** `results/mitten/sweep_points.json`; runner `scripts/xz_shard.py`, Della job `della/mitten/`.
```
python -m plot_scripts.xz_pub mitten results/mitten/sweep_points.json results/mitten/fig_pub
```
