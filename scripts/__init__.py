"""Run scripts.  From the repository root:  python -m scripts.<name> <arguments>  (each docstring has an example).
  fig1_shard    one shard of a sweep point (SSF and BP decoders on the same errors), resumable; run by della/fig1
  make_code     a random (dv,dc)-biregular seed for a hypergraph product code
  ssf_check     fast SSF against full enumeration
  var_test      named decoder variants on the same random errors
  iso_test      named decoder variants on isolated half-generator errors
  halfgen_test  serial R = 1, 2 and SSF on isolated subsets of one generator
  rho_scan      half-generator failures of the serial decoder against its rho and q
  replay_fail   redo failed shots of a sweep from their recorded position and describe them
"""
