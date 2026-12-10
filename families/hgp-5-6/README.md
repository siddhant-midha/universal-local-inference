# (5,6) random quantum expander codes

Hypergraph products HGP(H, H) of random (5,6)-biregular classical codes H (n bits, 5n/6 checks), the family of Fig. 1
of Grospellier, Grouès, Krishna and Leverrier, Quantum 5, 432 (2021): [[6100, 100, 18]], [[24400, 400, 34]], [[38125,
625, 42]], [[54900, 900, 50]], [[97600, 1600, 64]], [[152500, 2500, <=78]], [[219600, 3600, <=96]] (distances exact up
to n = 97600, upper bounds from a randomized search above). Code files: `codes/hgp56_n{60,90,120,150,180,240,300,360}.npz`,
the classical seed codes (n bits, so N = n^2 + (5n/6)^2 qubits), read by `uli.HGPCode`.

**Noise and failures.** Code capacity: independent Z errors of rate p, perfect syndrome. A shot fails if the decoder
does not clear the syndrome (or gives up), or it leaves a logical error on any of the k logical qubits.

**Previous decoder.** Small-set-flip (SSF, Leverrier, Tillich and Zémor), `uli/ssf.py`.

**Localinf** (`uli/decoder.py`, variant `t50R2r21a`): repeatedly pick an unsatisfied check c, run synchronous BP
(damping 1/2, at most 50 rounds) for the tilted local measure on the checks within R = 2 steps of c, with fixed
rho = 21 and q = 7, and flip the qubit of c with the largest marginal if that marginal is above 1/2, whether or not
the flip lowers the syndrome weight (a qubit can take one non-improving flip per shot). Each decision uses a region
of bounded size, so the work per decision does not grow with the code.

**Figure.** First two panels: failure rate against p for SSF and for Localinf, one curve per code; third panel: both
decoders against the distance at p = 3%. Bars: 68% Clopper-Pearson; points with at least 10 failures; the dashed
lines are threshold estimates (the largest p at which the failure rate still falls with the size). The p panels start
at p = 1%, as the manuscript figure does; the lower-p points (`della/fixlow`: the three smallest codes followed down
to failure rates near 10^-6) are drawn with `--allp`.

![(5,6) codes: SSF, Localinf, and both at p = 3%](../../results/fixa/fig_row_56.png)

**Data and figure.** `results/fix/points.json` (SSF), `results/fixa/points.json` (Localinf); Della jobs `della/fix/`,
`della/fixa/`, `della/fixlow/`.
```
python -m plot_scripts.paper_fig results/fix/points.json results/fixa/points.json results/fixa/fig_row_56 --bp a --fams 56
```
