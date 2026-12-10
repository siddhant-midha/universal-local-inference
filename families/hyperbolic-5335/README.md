# {5,3,3,5} 4D hyperbolic codes

The codes of Breuckmann and Londe, arXiv:2001.03568: qubits on the pentagons of a tessellation of a closed
hyperbolic 4-manifold, X checks on its edges and Z checks on its dodecahedra (12 qubits each; every qubit is in 5
checks of each kind). Rebuilt here from the reflection representation of the Coxeter group [5,3,3,5] over Z[phi]
reduced modulo an ideal (`uli/hyperbolic.py`; n, k and the Euler characteristic as in their Table I):
[[9792, 2220, <=6]] (ideal 2), [[19584, 4324, <=12]] (its orientable double cover) and [[90000, 18024, <=12]]
(ideal sqrt 5). The distances are upper bounds, the lightest logical operators found from the decoders' logical
errors (`scripts/hyp_logicals.py`). Code files: `codes/hyp5335_n{9792,19584,90000}.npz`.

**Noise and failures.** Code capacity: independent Z errors of rate p, perfect syndrome; a shot fails if the decoder
does not clear the syndrome or leaves a logical error.

**Previous decoder.** Their BP: flooding sum-product with the prior p, stopping as soon as the syndrome weight of the
hard decision stops falling (`uli/flood.py`, which reproduces their Fig. 6a on n = 9792), run on the same errors as
Localinf.

**Localinf.** `t50R2r21a`, as on the (5,6) expander codes.

**Figure.** One panel per code, both decoders in each (BP red, Localinf blue, shared axes). n = 90000 has the distance
bound of n = 19584 and is not better than it for either decoder, so this family shows no threshold crossing.

![{5,3,3,5} hyperbolic codes: BP of Breuckmann-Londe and Localinf, one panel per code](../../results/hyp/fig_pub.png)

**Data and figure.** `results/hyp/sweep_points.json`; Della job `della/hyp/`.
```
python -m plot_scripts.hyp_pub results/hyp/sweep_points.json results/hyp/fig_pub
```
