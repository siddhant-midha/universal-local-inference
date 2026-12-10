# Generalized bicycle codes

Two-block codes H_X = [A | B], H_Z = [B^T | A^T] with A = a(P), B = b(P) for P the l x l cyclic shift, a(x) and
b(x) of weight 4 (every check has weight 8, every qubit is in 4 X and 4 Z checks):

- [[900, 50, 15]], the code of Panteleev and Kalachev, Quantum 5, 585 (2021), appendix A: l = 450,
  a = 1 + x^97 + x^372 + x^425, b = 1 + x^50 + x^265 + x^390.
- [[1800, 50]], the same construction at twice the size: l = 900, a = 1 + x^300 + x^423 + x^448,
  b = 1 + x^209 + x^384 + x^400. In both codes a and b are multiples of x^25 + 1 (two pairs of exponents congruent
  mod 25), so k = 2 deg gcd(a, b, x^l + 1) = 50; this one has no 4-cycles and is the first of three random draws,
  chosen by a short BP-OSD comparison. Its distance is not known (the construction gives d <= l / 25 = 36).

Code files: `codes/gb/gb_n{900,1800}.npz` (H_X, H_Z), rebuilt by `python -m scripts.gb_codes`.

**Noise and failures.** As for the Mitten and BB codes: independent X and Z errors of rate p, each sector decoded on
its own, the shot fails if either sector fails.

**Previous decoders** (ldpc), on the same shots: BP min-sum (scaling 0.625) and product-sum, 100 iterations each, and
BP-OSD (the min-sum BP, then OSD-CS of order 9).

**Localinf.** `t100R9r9a`: BP on the whole Tanner graph (whole TN), at most 100 rounds per decision, fixed rho = 9
(rho = 9 was better than 21 on both codes). The R = 2 version falls behind on these codes as n grows: its region
holds 40% of the checks at n = 900 and 25% at n = 1800.

**Results.** On [[900, 50, 15]] Localinf is better than BP-OSD below p = 3.5% (2%: 6.1e-6 against 5.1e-5; 2.5%:
3.6e-5 against 1.3e-4), level at 3.5-4% and slightly behind above. On [[1800, 50]] it is better at every p: 1.3e-5
against 3.7e-4 at 3.5%, 4.1e-5 against 5.5e-4 at 4%, 8.5e-4 against 1.6e-3 at 5%, and below 3.5% it has fewer than
10 failures (none in 2-5 x 10^6 shots per point from 1% to 2.5%), where BP-OSD fails at 1.4e-6 to 1.1e-4. Every
BP-OSD failure is a wrong logical class. Both plain BPs are far behind. Points with fewer than 10 failures are not
drawn; about 3.9 x 10^8 shots in all.

![Generalized bicycle codes: Localinf, BP min-sum, BP product-sum and BP-OSD, one panel per code](../../results/gb/fig_pub.png)

**Data and figure.** `results/gb/sweep_points.json`; runner `scripts/xz_shard.py`, Della job `della/gb/`.
```
python -m plot_scripts.xz_pub gb results/gb/sweep_points.json results/gb/fig_pub
```
