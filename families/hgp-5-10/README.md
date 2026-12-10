# (5,10) random quantum expander codes

Hypergraph products of random (5,10)-biregular classical codes (n bits, n/2 checks), at the sizes studied by
Grospellier and Krishna, arXiv:1810.03681: [[3125, 625, 6]], [[12500, 2500, <=10]], [[28125, 5625, <=16]],
[[50000, 10000, <=20]], [[78125, 15625, <=24]], [[112500, 22500, <=32]]
(distance exact for the smallest; upper bounds from a randomized search, which reproduced every distance known
exactly). Code files: `codes/hgp510_n{50,...,300}.npz`, the classical seed codes (N = n^2 + (n/2)^2 qubits).

**Noise and failures.** Code capacity: independent Z errors of rate p, perfect syndrome. A shot fails if the decoder
does not clear the syndrome (or gives up), or it leaves a logical error on any of the k logical qubits.

**Previous decoder.** Small-set-flip (SSF, Leverrier, Tillich and Zémor), `uli/ssf.py`.

**Localinf** (`uli/decoder.py`, variant `t50R2r32a`): as on the (5,6) codes (R = 2 region, synchronous BP with damping
1/2 for at most 50 rounds, q = 7, the always rule), with fixed rho = 32.

**Figure.** First two panels: failure rate against p for SSF and for Localinf, one curve per code; third panel: both
decoders against the distance at p = 1.5%. Bars: 68% Clopper-Pearson; points with at least 10 failures; dashed lines:
threshold estimates. The p panels start at p = 0.5%, as the manuscript figure does; the lower-p points
(`della/fixlow`) are drawn with `--allp`.

![(5,10) codes: SSF, Localinf, and both at p = 1.5%](../../results/fixa/fig_row_510.png)

**Data and figure.** `results/fix/points.json` (SSF), `results/fixa/points.json` (Localinf); Della jobs `della/fix/`,
`della/fixa/`, `della/fixlow/`.
```
python -m plot_scripts.paper_fig results/fix/points.json results/fixa/points.json results/fixa/fig_row_510 --bp a --fams 510 --pfix 510=0.015
```
