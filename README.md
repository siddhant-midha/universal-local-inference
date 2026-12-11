# universal-local-inference

Local-inference decoders (Localinf) of [M] ([arXiv:2612.17305](https://arxiv.org/abs/2612.17305)) on quantum LDPC code families from the literature, compared with the
decoders used for those codes before.

## Results

Code capacity with a perfect syndrome; a shot fails if the decoder leaves a syndrome or a logical error. Bars: 68%
Clopper-Pearson; points with at least 10 failures. Localinf (`uli/decoder.py`, see [The decoder](#the-decoder-ulidecoderpy))
decides one unsatisfied check at a time by BP on the tilted measure around it. Each family's folder in
[`families/`](families) describes the codes, settings, data and the command that draws its figure.

**Practical decoding operations.** In practice we do not perform certification, for numerical speed, and consider two
versions of `infer`. In the first one (called **R = 2** below), one picks out a local chunk of the decoding tensor
network representing the tilted Gibbs measure, the checks within two steps of the active check, and performs O(1)
rounds of message passing in it. In the second one (called **whole TN**), one runs O(1) rounds of message passing on
the whole tensor network of the tilted measure. There are many tradeoffs in choosing between the two, and we
demonstrate some cases below.

### (5,6) random quantum expander codes

We implemented the (5,6) hypergraph-product codes of Ref. [1] (n = 6,100 to 219,600) and compare Localinf (R = 2)
with small-set-flip [2]. Details: [`families/hgp-5-6`](families/hgp-5-6/README.md).

![(5,6) codes: SSF, Localinf, and both at p = 3%](results/fixa/fig_row_56.png)

### (5,10) random quantum expander codes

The same for the (5,10) hypergraph-product codes at the sizes of Ref. [8] (n = 3,125 to 112,500) [2]. Details:
[`families/hgp-5-10`](families/hgp-5-10/README.md).

![(5,10) codes: SSF, Localinf, and both at p = 1.5%](results/fixa/fig_row_510.png)

### {5,3,3,5} 4D hyperbolic codes

We implemented the 4D hyperbolic codes of Ref. [3] (n = 9,792, 19,584, 90,000) and compare Localinf (R = 2) with
their BP decoder. Details: [`families/hyperbolic-5335`](families/hyperbolic-5335/README.md).

![{5,3,3,5} hyperbolic codes: BP of Breuckmann-Londe and Localinf, one panel per code](results/hyp/fig_pub.png)

### Mitten codes

We took the three largest Mitten lifted-product codes of Ref. [4] (n = 630, 780, 975) and compare Localinf (R = 2,
which here already holds 67-100% of the checks) with BP and BP-OSD [5, 6], with X and Z errors. Details: [`families/mitten`](families/mitten/README.md).

![Mitten codes: Localinf, BP min-sum, BP product-sum and BP-OSD, one panel per code](results/mitten/fig_pub.png)

### Bivariate bicycle codes

We implemented the bivariate bicycle codes [[144, 12, 12]] and [[288, 12, 18]] of Ref. [7] and compare Localinf
(whole TN) with BP and BP-OSD [5, 6], with X and Z errors. Details: [`families/bb`](families/bb/README.md).

![Bivariate bicycle codes: Localinf, BP min-sum, BP product-sum and BP-OSD, one panel per code](results/bb/fig_pub.png)

### Generalized bicycle codes

We took the [[900, 50, 15]] generalized bicycle code of Ref. [5] and a [[1800, 50]] code of the same construction,
and compare Localinf (whole TN) with BP and BP-OSD [5, 6], with X and Z errors. Details:
[`families/gb`](families/gb/README.md).

![Generalized bicycle codes: Localinf, BP min-sum, BP product-sum and BP-OSD, one panel per code](results/gb/fig_pub.png)

## References

- [M] S. Midha, S. Gopalakrishnan, D. A. Abanin, "Universal local decoders for confined quantum LDPC codes",
  arXiv:2612.17305 (2026).
- [1] A. Grospellier, L. Grouès, A. Krishna, A. Leverrier, "Combining hard and soft decoders for hypergraph product
  codes", Quantum 5, 432 (2021).
- [2] A. Leverrier, J.-P. Tillich, G. Zémor, "Quantum expander codes", FOCS 2015, arXiv:1504.00822.
- [3] N. P. Breuckmann, V. Londe, "Single-shot decoding of linear rate LDPC quantum codes with high performance",
  IEEE Trans. Inf. Theory 68, 272 (2022), arXiv:2001.03568.
- [4] A. Bhardwaj, M. Ma, N. Meister, R. King, D. Bluvstein, J. Preskill, M. Cain, Q. Xu, H.-Y. Huang, "High-rate
  qLDPC processors", arXiv:2607.28795 (2026); matrices from github.com/a7b/yarn.
- [5] P. Panteleev, G. Kalachev, "Degenerate quantum LDPC codes with good finite length performance", Quantum 5, 585
  (2021).
- [6] J. Roffe, D. R. White, S. Burton, E. Campbell, "Decoding across the quantum low-density parity-check code
  landscape", Phys. Rev. Research 2, 043423 (2020); the `ldpc` package.
- [7] S. Bravyi, A. W. Cross, J. M. Gambetta, D. Maslov, P. Rall, T. J. Yoder, "High-threshold and low-overhead
  fault-tolerant quantum memory", Nature 627, 778 (2024).
- [8] A. Grospellier, A. Krishna, "Numerical study of hypergraph product codes", arXiv:1810.03681 (2019).

## Layout

| path | what |
|---|---|
| `families/` | one folder per code family: the codes, decoder settings, results, data and figure command |
| `uli/` | the code: `codes.py` (random seeds, GF(2), distance), `hgp.py` (`HGPCode`), `css.py` (`CSSCode`, any CSS code), `hyperbolic.py` (the {5,3,3,5} codes), `gf2.py` (bit-packed GF(2)), `decoder.py` (`Decoder`, `variant`), `ssf.py` (`SSF`), `flood.py` (the BP of Breuckmann-Londe) |
| `scripts/` | run scripts (`python -m scripts.<name>`): sweep shards (`ens_shard`, `xz_shard`), code construction (`make_code`, `gb_codes`), distances (`distance`, `hyp_logicals`), aggregation (`xz_points`) |
| `plot_scripts/` | figure scripts (`python -m plot_scripts.<name>`) |
| `della/` | the Slurm jobs behind the results, one folder per study (`della/README.md`): `fix/` (SSF), `fixa/` and `fixlow/` (Localinf), `hyp/` (hyperbolic), `mitten/`, `bb/`, `gb/` |
| `codes/` | the codes: (5,6) `hgp56_n{60,90,120,150,180,240,300,360}` and (5,10) `hgp510_n{50,...,300}` (classical seeds), hyperbolic `hyp5335_n{9792,19584,90000}`, Mitten `mitten/mitten_n{630,780,975}`, BB `bb/bb_n{144,288}`, GB `gb/gb_n{900,1800}` (H_X, H_Z) |
| `results/` | the data and figures shown above, one folder per family |

Run everything from the repository root (Python 3 with numba, numpy, scipy, matplotlib, and ldpc for the BP decoders).
The Della scripts read three settings: `ULI_SCRATCH` (the job directories on the cluster), `ULI_LOCAL` (where
the shard files are copied, default `~/uli-runs`) and `ULI_PY` (the Python on the cluster); submit with your own
`--account`.

## The decoder (`uli/decoder.py`)

Single-qubit moves chosen by BP around one unsatisfied check c at a time: c is a hard check, every other check
is soft with weight rho^{q sigma}, messages are passed on the checks within R steps of c (further out: fixed
prior-only fields), and the qubit of c with the largest marginal is flipped if that marginal is > 1/2 and the flip
lowers the syndrome weight; otherwise c is declined until the syndrome near it changes. **Default:** R = 2,
synchronous updates (all inside checks from the previous round's messages), damping 1/2, at most 100 rounds
(stopping early when the centre log-odds move by < 0.01), fixed rho = 21, q = 7, **no certificate** (the proposal is
used whether or not BP settled). The results above use `nonimproving="always"` (variant names ending in `a`): the
flip is made even when it does not lower the syndrome weight. Other variants only when asked for: `rho=None, p=p` (rho = (1 - p) / p),
`certificate=True` (decline unsettled checks, fallback when stuck), `schedule="serial"`, `R=1`, `lightcone=True`,
or a name of `variant()` (`r2`, `fl2`, `t100R2`, `fl2r21`, ...).

```python
from uli import HGPCode, Decoder, SSF
C = HGPCode("codes/hgp56_n120.npz")
e = (np.random.default_rng(1).random(C.N) < 0.03).astype(np.uint8)
s = np.zeros(C.m, np.uint8); C.syndrome(e, s)
status, corr = Decoder(C).decode(s, seed=1)        # 1 cleared, 0 stalled, 2 given up
failed = status != 1 or C.wrong_class(e ^ corr)
```

## License

The code in this repository is released under the [MIT License](LICENSE). The Mitten code matrices in
`codes/mitten/` are taken from github.com/a7b/yarn (MIT License, Copyright (c) 2026 Aditya Bhardwaj; see
[`codes/mitten/LICENSE`](codes/mitten/LICENSE)); please also cite Ref. [4] when using them.

## Citation

If you use the results in this repo, please cite the original work (also in [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{midha2026universal,
  title   = {Universal local decoders for confined quantum {LDPC} codes},
  author  = {Midha, Siddhant and Gopalakrishnan, Sarang and Abanin, Dmitry A.},
  journal = {arXiv preprint arXiv:2612.17305},
  year    = {2026},
  eprint  = {2612.17305},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  doi     = {10.48550/arXiv.2612.17305}
}
```

together with the papers that introduced the codes and decoders you use (see [References](#references)).
